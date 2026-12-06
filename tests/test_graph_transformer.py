import pytest
import torch

from neural_lam.interaction_net import FlexibleNet, InteractionNet
from neural_lam.models.graph_layers.graph_transformer import (
    GraphAttention, MeshTransformer,
)
from neural_lam.models.hi_graph_latent_decoder import HiGraphLatentDecoder
from neural_lam.models.hi_graph_latent_encoder import HiGraphLatentEncoder


def test_graph_attention_matches_slide_four_equation_and_gradients():
    # Receivers have one, zero, or several neighbors, in unsorted edge order.
    torch.manual_seed(42)
    edges = torch.tensor([[1, 2, 1, 0], [3, 0, 2, 0]])
    op = GraphAttention(edges, 5, 7, 8)
    conv = op.attention
    send = torch.randn(2, 3, 5, requires_grad=True)
    rec = torch.randn(2, 4, 7, requires_grad=True)
    q = conv.lin_query(rec).unflatten(-1, (4, 2))
    k = conv.lin_key(send).unflatten(-1, (4, 2))
    v = conv.lin_value(send).unflatten(-1, (4, 2))
    expected = []
    for i in range(rec.size(1)):
        neighbors = edges[0, edges[1] == i]
        logits = (q[:, i : i + 1] * k[:, neighbors]).sum(-1) / (2**0.5)
        weights = logits.softmax(dim=1)
        messages = (weights.unsqueeze(-1) * v[:, neighbors]).sum(dim=1)
        expected.append(conv.lin_skip(rec[:, i]) + messages.flatten(1))
    expected = torch.stack(expected, dim=1)
    actual = op(send, rec)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual[:, 1], conv.lin_skip(rec[:, 1]))
    torch.testing.assert_close(
        actual[:, 3], conv.lin_skip(rec[:, 3]) + conv.lin_value(send[:, 1])
    )
    probe = torch.randn_like(actual)
    inputs = (send, rec, *op.parameters())
    grad = torch.autograd.grad((actual * probe).sum(), inputs)
    ref = torch.autograd.grad((expected * probe).sum(), inputs)
    for observed, reference in zip(grad, ref):
        torch.testing.assert_close(observed, reference)


def test_empty_mesh_uses_root_projection():
    empty_edges = torch.empty(2, 0, dtype=torch.long)
    nodes = torch.randn(2, 3, 8)
    layer = MeshTransformer(empty_edges, hidden_dim=8)
    actual, _ = layer(nodes, nodes, None)
    torch.testing.assert_close(actual, layer.attention.lin_skip(nodes))


@pytest.mark.parametrize("variant", ["interaction", "graph_transformer"])
def test_graph_layers_cover_grid_and_hierarchy_in_both_directions(variant):
    edges = torch.tensor([[0, 1, 0], [1, 0, 0]])
    common = dict(
        g2m_edge_index=edges, m2m_edge_index=[edges, edges],
        mesh_up_edge_index=[edges], hidden_dim=8, hidden_dim_grid=8,
        hidden_dim_mesh_nodes=8, hidden_dim_edge=8, latent_dim=4,
        intra_level_layers=1, mesh_layer=variant,
    )
    encoder = HiGraphLatentEncoder(**common)
    decoder = HiGraphLatentDecoder(
        **common, m2g_edge_index=edges, mesh_down_edge_index=[edges], output_dim=2
    )
    grid = [encoder.g2m_gnn, decoder.g2m_gnn, decoder.m2g_gnn]
    hierarchy = [*encoder.mesh_up_gnns, *decoder.mesh_up_gnns, *decoder.mesh_down_gnns]
    processors = [*encoder.intra_level_gnns, *decoder.intra_up_gnns, *decoder.intra_down_gnns]
    grid_type = GraphAttention if variant == "graph_transformer" else FlexibleNet
    assert all(isinstance(m, grid_type) for m in grid)
    mesh_type = GraphAttention if variant == "graph_transformer" else InteractionNet
    assert all(isinstance(m, mesh_type) for m in hierarchy)
    for seq in processors:
        (layer,) = seq.children()
        assert isinstance(layer, mesh_type)
