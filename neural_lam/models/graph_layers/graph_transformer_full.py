"""Pre-norm graph transformer for same-level Njord mesh relations."""

from torch import nn

from .graph_transformer import GraphAttention


class FullMeshTransformer(GraphAttention):
    """Four-head local attention and a pointwise FFN, each with an identity path."""

    def __init__(self, edge_index, hidden_dim):
        super().__init__(edge_index, hidden_dim, hidden_dim, hidden_dim, bias=False)
        # PyG 2.3.1 always constructs lin_skip. Use that bias-free matrix as
        # W_out on the concatenated heads instead of projecting the receiver.
        self.attention.root_weight = False
        self.norm_attn = nn.LayerNorm(hidden_dim)
        self.norm_ffn = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 2 * hidden_dim),
            nn.GELU(),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )

    def forward(self, send_rep, rec_rep, edge_rep, emb=None):
        # Halo senders may include more rows than the owned receivers.
        queries = self.norm_attn(rec_rep)
        sources = queries if send_rep is rec_rep else self.norm_attn(send_rep)
        heads = super().forward(sources, queries)
        x = rec_rep + self.attention.lin_skip(heads)
        return x + self.ffn(self.norm_ffn(x)), edge_rep


def make_mesh_layer(edge_index, hidden_dim, hidden_layers):
    return FullMeshTransformer(edge_index, hidden_dim)
