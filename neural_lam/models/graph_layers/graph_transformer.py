"""Node-only attention for grid and mesh relations in GraphEFM."""

from math import prod

# Third-party
import torch
import torch_geometric as pyg
from torch import nn


class GraphAttention(nn.Module):
    """Batched PyG attention on a directed relation, including halo senders."""

    def __init__(self, edge_index, send_dim, rec_dim, out_dim, *, bias=False):
        super().__init__()
        heads = 4
        if out_dim % heads:
            raise ValueError(
                "Graph attention output width must be divisible by 4"
            )
        self.out_dim = out_dim
        self.register_buffer("edge_index", edge_index, persistent=False)
        self.attention = pyg.nn.TransformerConv(
            (send_dim, rec_dim),
            out_dim // heads,
            heads=heads,
            edge_dim=None,
            root_weight=True,
            bias=bias,
        )
        # A shared key bias shifts every logit for a receiver by the same
        # amount. Softmax cancels it; its FP32 gradient is only roundoff.
        self.attention.lin_key.bias = None
        if not bias:
            # In PyG 2.3.1 "bias" only configures the root projection.
            # Slide 4 also uses linear maps for queries and values.
            self.attention.lin_query.bias = None
            self.attention.lin_value.bias = None

    def forward(self, send_rep, rec_rep, edge_rep=None, emb=None):
        # PyG treats disconnected copies as one graph. On a partition, local
        # senders (including halos) and owned receivers may differ in count.
        batch_size = prod(rec_rep.shape[:-2])
        edges = self.edge_index
        if batch_size != 1:
            sample = torch.arange(batch_size, device=edges.device)
            offsets = torch.stack(
                (sample * send_rep.size(-2), sample * rec_rep.size(-2))
            )
            edges = (edges[:, None, :] + offsets[:, :, None]).flatten(1)
        nodes = (
            send_rep.reshape(-1, send_rep.size(-1)),
            rec_rep.reshape(-1, rec_rep.size(-1)),
        )
        updated = self.attention(nodes, edges)
        return updated.reshape(*rec_rep.shape[:-1], self.out_dim)


class MeshTransformer(GraphAttention):
    """Same-level processor with Njord's node-and-edge return convention."""

    def __init__(self, edge_index, hidden_dim, *, bias=True):
        super().__init__(
            edge_index, hidden_dim, hidden_dim, hidden_dim, bias=bias
        )

    def forward(self, send_rep, rec_rep, edge_rep, emb=None):
        return super().forward(send_rep, rec_rep, edge_rep), edge_rep


def make_grid_mesh_layer(
    *, edge_index, send_node_dim, rec_node_dim, propagation, **_,
):
    return GraphAttention(
        edge_index, send_node_dim, rec_node_dim,
        send_node_dim if propagation else rec_node_dim,
    )


def make_hierarchy_layer(edge_index, hidden_dim, hidden_layers, **_):
    return GraphAttention(edge_index, hidden_dim, hidden_dim, hidden_dim)


def make_mesh_layer(edge_index, hidden_dim, hidden_layers, *, bias=False):
    return MeshTransformer(edge_index, hidden_dim, bias=bias)
