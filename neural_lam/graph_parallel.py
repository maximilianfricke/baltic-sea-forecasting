"""
Graph-parallel GraphEFM (Njord) with selectable PhysicsNeMo or P2P halo exchange.

Every rank owns a subset of the grid nodes and of each mesh level, plus all
edges into its nodes. Before each GNN layer, the selected transport fetches the remote
sender ("halo") features. All MLPs, the loss and the KL act on owned nodes
and edges only; the per-rank losses are summed with one all-reduce. Random
noise is drawn for all nodes, as on one GPU, and each rank keeps its rows. See
the README section "Graph-parallel training and inference (PhysicsNeMo)".
"""

# Standard library
from functools import partial

# Third-party
import torch
import torch.distributed as dist

# Local
from . import utils
from .interaction_net import InteractionNet
from .models.constant_latent_encoder import ConstantLatentEncoder
from .parallel_backends import relation_builder


class _Gather(torch.autograd.Function):
    """
    All-gather owned nodes (dim -2) into global order. Everything computed
    from the result is replicated on all ranks, so the backward only keeps
    the gradient of the owned rows.
    """

    @staticmethod
    def forward(ctx, x, nodes):
        ctx.nodes = nodes
        # Gloo needs equal receive shapes. NCCL can gather unequal splits.
        if len(nodes.sizes) == 1:
            return x
        local = x.contiguous()
        sizes = nodes.sizes
        if dist.get_backend(nodes.group) == "gloo":
            padded = local.new_zeros((*x.shape[:-2], max(sizes), x.shape[-1]))
            padded[..., :x.size(-2), :] = local
            local = padded
            sizes = [max(sizes)] * len(sizes)
        pieces = [x.new_empty((*x.shape[:-2], n, x.shape[-1])) for n in sizes]
        dist.all_gather(pieces, local, group=nodes.group)
        gathered = torch.cat(
            [p[..., :n, :] for p, n in zip(pieces, nodes.sizes)], dim=-2
        )
        return gathered.index_select(-2, nodes.order)

    @staticmethod
    def backward(ctx, grad):
        return grad.index_select(-2, ctx.nodes.own), None


class _Nodes:
    """Ownership of one node set (grid or one mesh level)."""

    def __init__(self, owner, group, device):
        owner = torch.as_tensor(owner)
        if owner.ndim != 1 or owner.dtype not in (
            torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
            torch.uint16, torch.uint32, torch.uint64,
        ):
            raise ValueError("Node owners must be a one-dimensional integer array")
        self.owner, self.group = owner.long().cpu(), group
        self.n = len(self.owner)
        rank, size = dist.get_rank(group), dist.get_world_size(group)
        if not self.n or int(self.owner.min()) < 0 or int(self.owner.max()) >= size:
            raise ValueError("Owner rank is outside the process group")
        self.own = torch.nonzero(self.owner == rank).view(-1).to(device)
        self.sizes = torch.bincount(self.owner, minlength=size).tolist()
        if 0 in self.sizes:
            raise ValueError("Each rank needs at least one node of every level")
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


def _halo_hook(exchange, layer, args):
    return (exchange(args[0]), *args[1:])


def _graph_layers(model):
    """Identify relations by their role, including equal-looking edge lists."""
    for part in (model.encoder, model.prior_model, model.decoder):
        yield part.g2m_gnn, ("g2m", 0)
        if hasattr(part, "m2g_gnn"):
            yield part.m2g_gnn, ("m2g", 0)
        for direction in ("up", "down"):
            for i, layer in enumerate(getattr(part, f"mesh_{direction}_gnns", ())):
                yield layer, (f"mesh_{direction}", i)
        for name in ("intra_level_gnns", "intra_up_gnns", "intra_down_gnns"):
            for i, sequence in enumerate(getattr(part, name, ())):
                for layer in sequence.children():
                    yield layer, ("m2m", i)
        if hasattr(part, "processor"):
            for layer in part.processor.children():
                yield layer, ("m2m", 0)


def distribute(model, owners, group=None, *, halo_backend="physicsnemo"):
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

    build_relation = relation_builder(halo_backend)
    expected = [len(model.grid_static_features)] + [
        len(x) for x in _levels(model.mesh_static_features)
    ]
    if [len(owner) for owner in owners] != expected:
        raise ValueError(f"Expected node owner arrays of lengths {expected}")
    grid, *mesh = [_Nodes(owner, group, device) for owner in owners]

    relations = {("g2m", 0): (grid, mesh[0]), ("m2g", 0): (mesh[0], grid)}
    for i, level in enumerate(mesh):
        relations["m2m", i] = (level, level)
        if i + 1 < len(mesh):
            relations["mesh_up", i] = (level, mesh[i + 1])
            relations["mesh_down", i] = (mesh[i + 1], level)

    local = {}
    for (name, i), (src, dst) in relations.items():
        edges = _levels(getattr(model, f"{name}_edge_index"))[i].cpu()
        relation = build_relation(edges, src.owner, dst.owner, group, device)
        local[name, i] = relation
        feature_name = f"{name}_features"
        if hasattr(model, feature_name):
            features = _levels(getattr(model, feature_name))[i]
            ids = relation.edge_ids.to(features.device)
            _set_level(model, feature_name, i, features.index_select(0, ids))

    for layer, key in _graph_layers(model):
        relation = local[key]
        num_rec = len(relations[key][1].own)
        edges = relation.edge_index
        # InteractionNet concatenates receivers and senders internally.
        if isinstance(layer, InteractionNet):
            edges = torch.stack((edges[0] + num_rec, edges[1]))
        layer.edge_index = edges
        if hasattr(layer, "num_rec"):
            layer.num_rec = num_rec
        layer.register_forward_pre_hook(partial(_halo_hook, relation.exchange))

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
