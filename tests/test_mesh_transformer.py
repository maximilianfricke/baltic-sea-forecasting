"""Decoder-only attention, including the local indexing used by Package E."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from dphpc.pnemo.distributed_graph_efm import LocalLayer
from neural_lam.interaction_net import InteractionNet, MeshTransformer
from neural_lam.utils import make_gnn_seq


@pytest.mark.parametrize("batch_size", [1, 2])
def test_partitioned_attention_matches_independent_graphs(batch_size):
    # Custom source ordering includes halos; the last receiver has no edges.
    ids = torch.tensor([3, 1, 4, 0])
    dst = torch.tensor([1, 3, 4])
    local_edges = torch.tensor([[0, 1, 2, 3], [0, 0, 1, 1]])
    global_edges = torch.stack((ids[local_edges[0]], dst[local_edges[1]]))
    torch.manual_seed(42)
    layer = MeshTransformer(global_edges, hidden_dim=8)
    graph = SimpleNamespace(
        local_graph=SimpleNamespace(edge_index=local_edges),
        get_src_node_features_in_local_graph=lambda x: x.index_select(0, ids),
    )
    local = LocalLayer(
        layer, SimpleNamespace(graph=graph, destination_ids=dst)
    )
    nodes = torch.randn(batch_size, 5, 8, requires_grad=True)
    edges = torch.randn(batch_size, local_edges.size(1), 8)
    expected = torch.stack(
        [layer.attention(x, global_edges)[dst] for x in nodes]
    )
    actual, edge_out = local(nodes, nodes[:, dst], edges)
    assert edge_out is edges
    torch.testing.assert_close(actual, expected)
    weights = torch.randn_like(actual)
    ref_grad = torch.autograd.grad(
        (expected * weights).sum(), (nodes, *layer.parameters())
    )
    grad = torch.autograd.grad(
        (actual * weights).sum(), (nodes, *local.parameters())
    )
    for observed, reference in zip(grad, ref_grad):
        torch.testing.assert_close(observed, reference)


def test_key_bias_cancels_in_attention_softmax():
    edges = torch.tensor([[0, 1, 2], [1, 1, 0]])
    nodes = torch.randn(3, 8)
    layer = MeshTransformer(edges, hidden_dim=8)
    biased = deepcopy(layer.attention)
    biased.lin_key.bias = torch.nn.Parameter(torch.randn(8))
    expected = biased(nodes, edges)
    actual, _ = layer(nodes, nodes, None)
    torch.testing.assert_close(actual, expected)


def test_empty_mesh_uses_root_projection():
    empty_edges = torch.empty(2, 0, dtype=torch.long)
    nodes = torch.randn(2, 3, 8)
    layer = MeshTransformer(empty_edges, hidden_dim=8)
    actual, _ = layer(nodes, nodes, None)
    torch.testing.assert_close(actual, layer.attention.lin_skip(nodes))


def test_decoder_layer_choice_and_legacy_state_dict():
    edges = torch.tensor([[0, 1, 2], [1, 2, 0]])
    torch.manual_seed(42)
    default = make_gnn_seq(edges, 2, 1, 8)
    assert all(isinstance(m, InteractionNet) for m in default.children())
    baseline = make_gnn_seq(edges, 2, 1, 8, mesh_layer="interaction")
    baseline.load_state_dict(default.state_dict(), strict=True)
    seq = make_gnn_seq(edges, 2, 1, 8, mesh_layer="transformer")
    assert all(isinstance(m, MeshTransformer) for m in seq.children())
    nodes = torch.randn(2, 3, 8)
    edge_features = torch.randn(2, 3, 8)
    out, returned = seq(nodes, edge_features)
    assert out.shape == nodes.shape and returned is edge_features
    with pytest.raises(ValueError, match="divisible by 4"):
        make_gnn_seq(edges, 2, 1, 7, mesh_layer="transformer")
