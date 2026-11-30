"""Full-grid and rank-local Zarr input with shared sample ordering."""

# Standard library
import json
from copy import copy
from pathlib import Path

# Third-party
import numpy as np
import torch
import xarray as xr
from torch.utils.data import DataLoader

# Local
from .geographic import geographic_rcb_owners
from .partition import graph_fingerprint, model_graph, validate_owners
from .workload import make_dataset


def ownership(model, world_size, owner_file=None):
    counts, _ = model_graph(model)
    if owner_file:
        saved = torch.load(owner_file, weights_only=True, map_location="cpu")
        if (
            saved["graph_sha256"] != graph_fingerprint(model)
            or saved["world_size"] != world_size
        ):
            raise ValueError(
                "Ownership belongs to a different graph or GPU count"
            )
        owners = saved["owners"]
    else:
        store = model._datastore
        coordinates = {
            "grid": torch.as_tensor(
                store.get_xy("state", stacked=True)[model.surface_mask]
            )
        }
        raw = torch.load(
            Path(store.root_path)
            / "graphs"
            / model.args.graph
            / "mesh_features.pt",
            weights_only=True,
        )
        for i, features in enumerate(raw):
            slon, clon, slat, clat = features[:, :4].unbind(1)
            coordinates[f"mesh_{i}"] = torch.rad2deg(
                torch.stack(
                    (torch.atan2(slon, clon), torch.atan2(slat, clat)), 1
                )
            )
        owners = {
            name: geographic_rcb_owners(x, world_size, longitude_seam=120.0)
            for name, x in coordinates.items()
        }
    if set(owners) != set(counts):
        raise ValueError("Ownership node sets differ from the original graph")
    for name, count in counts.items():
        validate_owners(owners[name], count, world_size, name)
    return owners


def _open_shard(datastore, path, ocean_ids, cartesian_ids):
    # Reuse the original MDP configuration for this Zarr store.
    source = datastore._ds
    shard = xr.open_zarr(path, consolidated=True)
    if not (
        np.array_equal(shard.global_surface_index.values, ocean_ids)
        and np.array_equal(shard.global_grid_index.values, cartesian_ids)
    ):
        raise ValueError(f"Shard grid differs from graph ownership: {path}")
    if not (
        shard.time.equals(source.time) and shard.splits.equals(source.splits)
    ):
        raise ValueError(f"Shard time or splits differ from source: {path}")
    store = copy(datastore)
    store._ds = shard
    return store


def rank_dataset(args, config, model, owners, rank, world_size):
    """Open this rank's two stores and reuse the original global statistics."""
    if model._datastore_boundary is not None:
        raise ValueError("Rank-local Zarr input requires a global ocean model")
    root = args.shard_root / f"geographic_rcb_ws{world_size}"
    manifest = json.loads((root / "manifest.json").read_text())
    if (
        manifest["format"] != "neural_lam_surface_partition"
        or manifest["format_version"] != 1
        or manifest["world_size"] != world_size
        or manifest["global_surface_grid_size"] != len(owners["grid"])
    ):
        raise ValueError(f"Zarr shard manifest differs from graph: {root}")
    ocean_ids = torch.where(owners["grid"] == rank)[0].cpu().numpy()
    cartesian_ids = np.flatnonzero(model.surface_mask)[ocean_ids]
    path = root / f"rank_{rank}"
    ocean = _open_shard(
        model._datastore, path / "ocean.zarr", ocean_ids, cartesian_ids
    )
    atmosphere = _open_shard(
        model._datastore_atmosphere,
        path / "atmosphere.zarr",
        ocean_ids,
        cartesian_ids,
    )
    return make_dataset(
        args,
        model.args,
        config,
        ocean,
        None,
        atmosphere,
        statistics_datastore=model._statistics_datastore,
        statistics_datastore_atmosphere=model._statistics_datastore_atmosphere,
    )


def data_loader(dataset, batch_size, workers, seed):
    """All spatial ranks must see the same batch IDs.

    No DistributedSampler: ranks split space, not examples. Prefetch is the
    DataLoader default (2 with workers), as in original WeatherDataModule.
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        persistent_workers=workers > 0,
        multiprocessing_context="spawn" if workers else None,
        generator=torch.Generator().manual_seed(seed),
    )


def local_batch(batch, grid_ids):
    """Select owned ocean nodes after the original WeatherDataset processing."""
    return tuple(
        t.index_select(-2, grid_ids.cpu()) if i in (0, 1, 2, 4) else t
        for i, t in enumerate(batch)
    )
