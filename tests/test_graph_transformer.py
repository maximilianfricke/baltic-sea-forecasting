import pytest
import torch

from neural_lam.interaction_net import FlexibleNet, InteractionNet
from neural_lam.models.graph_latent_decoder import GraphLatentDecoder
from neural_lam.models.graph_layers.graph_transformer import (
    GraphAttention, MeshTransformer,
)
from neural_lam.models.graph_layers.graph_transformer_full import FullMeshTransformer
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


@pytest.mark.parametrize("variant", [
    "interaction", "graph_transformer", "graph_transformer_full", "graph_transformer_full_legacy",
])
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
    grid_type = FlexibleNet if variant == "interaction" else GraphAttention
    assert all(isinstance(m, grid_type) for m in grid)
    mesh_type = InteractionNet if variant == "interaction" else GraphAttention
    assert all(isinstance(m, mesh_type) for m in hierarchy)
    for seq in processors:
        (layer,) = seq.children()
        assert isinstance(layer, mesh_type)
        assert isinstance(layer, FullMeshTransformer) == variant.startswith("graph_transformer_full")
    assert not any(isinstance(layer, FullMeshTransformer) for layer in grid + hierarchy)
    assert isinstance(decoder.post_mesh_proj[0], torch.nn.LayerNorm) == (
        variant == "graph_transformer_full"
    )


@pytest.mark.parametrize("hierarchical", [False, True])
def test_final_mesh_norm_is_node_local_and_added_once(hierarchical):
    edges = torch.tensor([[0, 1], [1, 0]])

    def decoder(variant):
        torch.manual_seed(42)
        common = dict(g2m_edge_index=edges, m2g_edge_index=edges, mesh_layer=variant,
                      hidden_dim=64, hidden_dim_mesh_nodes=32, latent_dim=4)
        if hierarchical:
            return HiGraphLatentDecoder(
                **common, m2m_edge_index=[edges, edges], mesh_up_edge_index=[edges],
                mesh_down_edge_index=[edges], hidden_dim_grid=32, hidden_dim_edge=8,
                output_dim=2, intra_level_layers=1,
            )
        return GraphLatentDecoder(
            **common, m2m_edge_index=edges, decode_dim=32, grid_state_dim=2, processor_layers=1,
        )

    def count(model):
        return sum(p.numel() for p in model.parameters())

    baseline = decoder("graph_transformer_full_legacy")
    normalized = decoder("graph_transformer_full")
    assert count(normalized) - count(baseline) == 128
    assert list(baseline.post_mesh_proj.state_dict()) == ["1.weight", "1.bias"]
    x = (torch.randn(2, 5, 64) * 1e4).requires_grad_()
    actual = normalized.post_mesh_proj(x)
    expected = baseline.post_mesh_proj(torch.nn.functional.layer_norm(x, (64,)))
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual[:, :1], normalized.post_mesh_proj(x[:, :1]))
    actual.square().mean().backward()
    for tensor in (x, *normalized.post_mesh_proj.parameters()):
        assert tensor.grad is not None and torch.isfinite(tensor.grad).all()


def test_full_mesh_attention_matches_direct_equations_and_gradients():
    torch.manual_seed(42)
    edges = torch.tensor([[1, 2, 1, 0], [2, 0, 2, 0]])
    layer = FullMeshTransformer(edges, 8).double()
    src = torch.randn(2, 4, 8, dtype=torch.float64, requires_grad=True)
    dst = torch.randn(2, 3, 8, dtype=torch.float64, requires_grad=True)
    conv = layer.attention
    s, r = layer.norm_attn(src), layer.norm_attn(dst)
    q = conv.lin_query(r).unflatten(-1, (4, 2))
    k = conv.lin_key(s).unflatten(-1, (4, 2))
    v = conv.lin_value(s).unflatten(-1, (4, 2))
    parts = []
    for i in range(dst.size(1)):
        ids = edges[0, edges[1] == i]
        dots = (q[:, i:i+1] * k[:, ids]).sum(-1) / (2 ** 0.5)
        parts.append((dots.softmax(1).unsqueeze(-1) * v[:, ids]).sum(1).flatten(1))
    x = dst + conv.lin_skip(torch.stack(parts, dim=1))
    expected = x + layer.ffn(layer.norm_ffn(x))
    actual, edge_features = layer(src, dst, None)
    assert edge_features is None
    torch.testing.assert_close(actual, expected)
    inputs = (src, dst, *layer.parameters())
    probe = torch.randn_like(actual)
    observed = torch.autograd.grad((actual * probe).sum(), inputs)
    reference = torch.autograd.grad((expected * probe).sum(), inputs)
    for a, b in zip(observed, reference):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b)


def test_full_mesh_parameter_count_and_identity():
    op = FullMeshTransformer(torch.tensor([[0, 1], [1, 0]]), 64)
    assert sum(p.numel() for p in op.parameters()) == 4 * 64**2 + 16832
    with torch.no_grad():
        op.attention.lin_skip.weight.zero_()
        op.ffn[-1].weight.zero_()
        op.ffn[-1].bias.zero_()
        x = torch.randn(1, 2, 64)
        torch.testing.assert_close(op(x, x, None)[0], x, rtol=0, atol=0)
