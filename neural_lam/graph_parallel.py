"""
Graph-parallel GraphEFM (Njord) using PhysicsNeMo's DistributedGraph.

Every rank owns a subset of the grid nodes and of each mesh level, plus all
edges into its nodes. Before each GNN layer, PhysicsNeMo fetches the remote
sender ("halo") features. All MLPs, the loss and the KL act on owned nodes
and edges only; the per-rank losses are summed with one all-reduce. Random
noise is drawn for all nodes, as on one GPU, and each rank keeps its rows. See
the README section "Graph-parallel training and inference (PhysicsNeMo)".
"""

# Standard library
import contextlib
import io

# Third-party
import torch
import torch.distributed as dist
from physicsnemo.distributed.utils import all_gather_v_wrapper
from physicsnemo.nn.module.gnn_layers.distributed_graph import (
    DistributedGraph,
    edge_index_to_csc,
    partition_graph_with_id_mapping,
)

# Local
from . import utils
from .interaction_net import FlexibleNet, InteractionNet
from .models.constant_latent_encoder import ConstantLatentEncoder


class _Gather(torch.autograd.Function):
    """
    All-gather owned nodes (dim -2) into global order. Everything computed
    from the result is replicated on all ranks, so the backward only keeps
    the gradient of the owned rows.
    """

    @staticmethod
    def forward(ctx, x, nodes):
        ctx.nodes = nodes
        gathered = all_gather_v_wrapper(
            x.contiguous(), nodes.sizes, dim=x.dim() - 2, group=nodes.group
        )
        return gathered.index_select(-2, nodes.order)

    @staticmethod
    def backward(ctx, grad):
        return grad.index_select(-2, ctx.nodes.own), None


class _Nodes:
    """Ownership of one node set (grid or one mesh level)."""

    def __init__(self, owner, group, device):
        self.owner, self.group = torch.as_tensor(owner).long().cpu(), group
        self.n = len(self.owner)
        rank, size = dist.get_rank(group), dist.get_world_size(group)
        self.own = torch.nonzero(self.owner == rank).view(-1).to(device)
        self.sizes = torch.bincount(self.owner, minlength=size).tolist()
        # Gathered rows are ordered by rank, then by global id
        self.order = torch.argsort(torch.argsort(self.owner, stable=True)).to(
            device
        )

    def slice(self, x):
        """Keep owned rows of a global (..., n, d) tensor, pass others."""
        if torch.is_tensor(x) and x.dim() > 1 and x.shape[-2] == self.n:
            return x.index_select(-2, self.own.to(x.device))
        return x

    def gather(self, x):
        return None if x is None else _Gather.apply(x, self)


class _OwnedNormal(torch.distributions.Normal):
    """Normal on owned nodes that draws the same noise as on one GPU."""

    def rsample(self, sample_shape=torch.Size()):
        shape = (*sample_shape, *self.loc.shape[:-2], self.nodes.n)
        eps = torch.empty(
            (*shape, self.loc.shape[-1]),
            dtype=self.loc.dtype,
            device=self.loc.device,
        ).normal_()
        return self.loc + eps.index_select(-2, self.nodes.own) * self.scale


def _owned_normal(nodes, loc, scale):
    normal = _OwnedNormal(loc, scale)
    normal.nodes = nodes
    return normal


def _levels(x):
    return list(x) if isinstance(x, (list, utils.BufferList)) else [x]


def _set_level(model, name, level, value):
    holder = getattr(model, name)
    if isinstance(holder, utils.BufferList):
        setattr(holder, f"b{level}", value)
    else:
        setattr(model, name, value)


def _halo_hook(graph):
    def hook(_, args):
        send = graph.get_src_node_features_in_local_graph(
            args[0].movedim(-2, 0)
        ).movedim(0, -2)
        return (send, *args[1:])

    return hook


def distribute(model, owners, group=None):
    """
    Turn a GraphEFM model into its graph-parallel version, in place.

    model: GraphEFM, identical (same weights) on all ranks
    owners: list of rank-id arrays [grid (N_grid,), mesh level 0, level 1, ...]
        e.g. from neural_lam.graph_viewer.partition.partition_layers
    group: process group to distribute over (default: world)

    Call torch.cuda.set_device first (if on GPU). Returns the model, moved to
    this rank's device. training_step takes the global batch and returns the
    global loss; unroll_prediction returns owned grid nodes (see gather_grid).
    Parameter names are unchanged, so checkpoints stay compatible.
    """
    group = group or dist.group.WORLD
    rank, size = dist.get_rank(group), dist.get_world_size(group)
    if torch.cuda.is_available():
        device = torch.device("cuda", torch.cuda.current_device())
    else:
        device = torch.device("cpu")
    if model.boundary_forced or model.use_atmosphere_g2m:
        raise NotImplementedError("Boundary/atmosphere g2m nodes")
    if isinstance(model.prior_model, ConstantLatentEncoder):
        raise NotImplementedError("Use --learn_prior 1")
    if model.crps_weight > 0:  # mean over the grid, not a sum
        raise NotImplementedError("Use --crps_weight 0")

    grid, *mesh = [_Nodes(owner, group, device) for owner in owners]
    assert grid.n == model.grid_static_features.shape[0]
    assert [m.n for m in mesh] == [
        x.shape[0] for x in _levels(model.mesh_static_features)
    ], "owners must be [grid, mesh level 0, mesh level 1, ...]"

    # (edge_index, senders, receivers, edge feature buffer, level)
    relations = [
        (model.g2m_edge_index, grid, mesh[0], "g2m_features", 0),
        (model.m2g_edge_index, mesh[0], grid, "m2g_features", 0),
    ]
    for name, src, dst in (
        ("m2m", 0, 0),
        ("mesh_up", 0, 1),
        ("mesh_down", 1, 0),
    ):
        for level, edge_index in enumerate(
            _levels(getattr(model, f"{name}_edge_index"))
        ):
            relations.append(
                (
                    edge_index,
                    mesh[level + src],
                    mesh[level + dst],
                    f"{name}_features",
                    level,
                )
            )

    graphs = []
    for edge_index, src, dst, feature_name, level in relations:
        edge_index = edge_index.cpu()
        offsets, indices, perm = edge_index_to_csc(edge_index, dst.n)
        partition = partition_graph_with_id_mapping(
            offsets, indices, src.owner, dst.owner, size, rank, device
        )
        with contextlib.redirect_stdout(io.StringIO()):
            graph = DistributedGraph(
                offsets,
                indices,
                size,
                graph_partition=partition,
                process_group=group,
            )
        graphs.append((edge_index, graph))
        # Edge features in the local (receiver-sorted) edge order
        local_edges = perm[partition.map_partitioned_edge_ids_to_global.cpu()]
        features = _levels(getattr(model, feature_name))[level]
        _set_level(
            model,
            feature_name,
            level,
            features[local_edges.to(features.device)],
        )

    # Each GNN layer: local edges, owned receivers, halo exchange of senders
    for layer in model.modules():
        if not isinstance(layer, (InteractionNet, FlexibleNet)):
            continue
        shift = 0 if isinstance(layer, FlexibleNet) else int(layer.num_rec)
        edge_index = layer.edge_index.cpu() - torch.tensor([[shift], [0]])
        graph = next(g for e, g in graphs if torch.equal(e, edge_index))
        partition = graph.graph_partition
        num_rec = partition.num_local_dst_nodes
        # Local graph in pyg format, as DistributedGraph.local_graph
        local = torch.stack(
            (
                partition.local_indices.long(),
                torch.repeat_interleave(partition.local_offsets.diff()),
            )
        ).to(device)
        if shift:  # InteractionNet indexes nodes as [receivers, senders]
            local = torch.stack((local[0] + num_rec, local[1]))
        layer.num_rec, layer.edge_index = num_rec, local
        layer.register_forward_pre_hook(_halo_hook(graph))

    # Grid-sized buffers and counts: owned nodes only
    for name in ("grid_static_features", "loss_mask", "interior_mask_bool"):
        setattr(model, name, grid.slice(getattr(model, name)))
    model.interior_mask = model.interior_mask[grid.own.cpu().numpy()]
    model.num_grid_nodes = model.num_total_grid_nodes = len(grid.own)
    for level, nodes in enumerate(mesh):
        features = _levels(model.mesh_static_features)[level]
        _set_level(model, "mesh_static_features", level, nodes.slice(features))

    # Random draws for all nodes, as on one GPU, keeping the owned rows
    latent = mesh[-1]
    for encoder in (model.encoder, model.prior_model):
        encoder.register_forward_hook(
            lambda _, __, out: _owned_normal(latent, out.loc, out.scale)
        )

    def sample_next_state(pred_mean, pred_std):
        if not model.sample_obs_noise:
            return pred_mean
        std = pred_std if model.output_std else model.per_var_std
        return _owned_normal(grid, pred_mean, std).rsample()

    # Global batches in, owned grid nodes out. The likelihood and KL are sums
    # over nodes, so the global loss is the sum of the per-rank losses.
    training_step, unroll_prediction = (
        model.training_step,
        model.unroll_prediction,
    )

    def global_training_step(batch):
        local = training_step([grid.slice(x) for x in batch])
        total = local.detach().clone()
        dist.all_reduce(total, group=group)
        return total + (local - local.detach())  # global value, local grad

    model.sample_next_state = sample_next_state
    model.training_step = global_training_step
    model.unroll_prediction = lambda *a: unroll_prediction(*map(grid.slice, a))
    model.graph_parallel_grid = grid
    return model.to(device)


def own_grid(model, x):
    """Owned grid rows of a global (..., N_grid, d) tensor (others: as is)."""
    return model.graph_parallel_grid.slice(x)


def gather_grid(model, x):
    """Global (..., N_grid, d) tensor from the owned rows on all ranks."""
    return model.graph_parallel_grid.gather(x)


def all_reduce_gradients(model, group=None):
    """
    Sum the gradients of all ranks after backward (each rank holds the share
    of its own nodes/edges, so no averaging).
    """
    params = [p for p in model.parameters() if p.requires_grad]
    grads = [
        p.grad if p.grad is not None else torch.zeros_like(p) for p in params
    ]
    flat = torch._utils._flatten_dense_tensors(grads)
    dist.all_reduce(flat, group=group)
    for p, g in zip(params, torch._utils._unflatten_dense_tensors(flat, grads)):
        p.grad = g
