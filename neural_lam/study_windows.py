"""Select complete daily WeatherDataset samples from a Njord download manifest."""

import json
from datetime import date
from pathlib import Path

import numpy as np
import torch


def read_windows(path, config_path):
    with Path(path).open() as stream:
        manifest = json.load(stream)
    # A missing Zarr chunk can silently read as fill values. Check the copied
    # payload before allocating the model or starting the first training case.
    if "file_count" in manifest or "bytes" in manifest:
        files = [
            p for p in Path(config_path).parent.rglob("*")
            if p.is_file() and p.name != ".DS_Store" and not p.name.startswith("._")
        ]
        count_mismatch = "file_count" in manifest and len(files) != manifest["file_count"]
        size_mismatch = "bytes" in manifest and sum(
            p.stat().st_size for p in files
        ) != manifest["bytes"]
        if count_mismatch or size_mismatch:
            raise ValueError(
                "Incomplete dataset: file count or bytes differ from windows.json"
            )
    blocks = {split: [] for split in ("train", "val", "test")}
    all_blocks = []
    for window in manifest["windows"]:
        split = window["split"]
        start, end = (date.fromisoformat(window[key]) for key in ("start", "end"))
        if split not in blocks or end < start:
            raise ValueError(f"Invalid split or date range: {window}")
        if any(start <= last and first <= end for first, last in all_blocks):
            raise ValueError(f"Overlapping windows: {window}")
        all_blocks.append((start, end))
        blocks[split].append((start, end))
    if not all(blocks.values()):
        raise ValueError("Expected at least one block each for train, val and test")
    return blocks


def window_indices(dataset, blocks):
    """Include every legal start for which all actual loader reads fit one block."""
    dates = dataset.da_state.time.values.astype("datetime64[D]")
    if dataset.datastore.is_forecast or not np.all(np.diff(dates) == np.timedelta64(1, "D")):
        raise ValueError("The window study requires daily analysis data")
    # _slice_state_time and _slice_forcing_time use offsets relative to
    # the split-local index. Include the entire past and future context.
    history = max(dataset.input_steps, dataset.num_past_forcing_steps)
    end_offset = history + dataset.ar_steps - 1
    for array, past, future in (
        (dataset.da_forcing, dataset.num_past_forcing_steps, dataset.num_future_forcing_steps),
        (dataset.da_atmosphere_forcing, dataset.num_past_atmosphere_steps, dataset.num_future_atmosphere_steps),
        (dataset.da_boundary_forcing, dataset.num_past_boundary_steps, dataset.num_future_boundary_steps),
    ):
        if array is not None:
            if not np.array_equal(array.time.values, dataset.da_state.time.values):
                raise ValueError(f"{dataset.split}: forcing and ocean dates differ")
            end_offset = max(end_offset, max(dataset.input_steps, past) + dataset.ar_steps - 1 + future)
    starts = []
    for start, end in sorted(blocks):
        first, last = dates.searchsorted(np.array([start, end], dtype="datetime64[D]"))
        if last >= len(dates) or dates[first] != start or dates[last] != end:
            raise ValueError(f"{dataset.split}: {start}..{end} is outside the datastore split")
        stop = min(len(dataset), last - end_offset + 1)
        if stop <= first:
            raise ValueError(f"{dataset.split}: block {start}..{end} is too short")
        starts.extend(range(first, stop))
    return starts


def study_loaders(data, args, blocks, limit=None):
    data.setup(None)
    loaders = {}
    for split, ranges in blocks.items():
        dataset = getattr(data, split + "_dataset")
        starts = window_indices(dataset, ranges)
        subset = torch.utils.data.Subset(dataset, starts[:limit])
        loaders[split] = torch.utils.data.DataLoader(
            subset, batch_size=args.batch_size, num_workers=args.num_workers,
            shuffle=split == "train", drop_last=False,
            generator=torch.Generator().manual_seed(args.seed),
            multiprocessing_context=data.multiprocessing_context if args.num_workers else None,
        )
    return loaders
