"""Mesh attention variants and their local indexing in the Njord benchmark."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from dphpc.pnemo.distributed_graph_efm import LocalLayer
from dphpc.pnemo.workload import load_workload
from neural_lam.interaction_net import (
    FlexibleNet,
    GraphAttention,
    InteractionNet,
    MeshTransformer,
    SingleSourceTransfer,
)
from neural_lam.models.graph_latent_encoder import GraphLatentEncoder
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


def test_bipartite_attention_with_partitioned_edge_features():
    torch.manual_seed(42)
    src = torch.tensor([4, 1, 3])
    dst = torch.tensor([2, 0, 3])
    local_edges = torch.tensor([[1, 2, 1, 0], [1, 0, 0, 1]])
    global_edges = torch.stack((src[local_edges[0]], dst[local_edges[1]]))
    op = GraphAttention(global_edges, 6, 7, 8, 3)
    graph = SimpleNamespace(
        local_graph=SimpleNamespace(edge_index=local_edges),
        get_src_node_features_in_local_graph=lambda x: x.index_select(0, src),
    )
    local = LocalLayer(op, SimpleNamespace(graph=graph, destination_ids=dst))
    send = torch.randn(2, 5, 6, requires_grad=True)
    receive = torch.randn(2, 4, 7, requires_grad=True)
    features = torch.randn(2, 4, 3, requires_grad=True)
    expected = torch.stack(
        [
            op.attention((s, r), global_edges, e)[dst]
            for s, r, e in zip(send, receive, features)
        ]
    )
    actual = local(send, receive[:, dst], features)
    torch.testing.assert_close(actual, expected)
    probe = torch.randn_like(actual)
    inputs = (send, receive, features)
    grads = torch.autograd.grad((actual * probe).sum(), inputs)
    refs = torch.autograd.grad((expected * probe).sum(), inputs)
    for observed, reference in zip(grads, refs):
        torch.testing.assert_close(observed, reference)
    assert grads[-1].abs().sum() > 0


def test_single_source_transfer_matches_pyg_outputs_and_gradients():
    # Receiver IDs are unsorted and one receiver has no incoming edge.
    torch.manual_seed(42)
    edges = torch.tensor([[1, 2, 1], [3, 0, 2]])
    fast = SingleSourceTransfer(edges, 5, 7, 8, 3)
    pyg = GraphAttention(edges, 5, 7, 8, 3).attention
    for projection, reference in (
        (fast.value, pyg.lin_value),
        (fast.root, pyg.lin_skip),
        (fast.edge, pyg.lin_edge),
    ):
        reference.load_state_dict(projection.state_dict())
    send = torch.randn(2, 3, 5, requires_grad=True)
    rec = torch.randn(2, 4, 7, requires_grad=True)
    features = torch.randn(2, 3, 3, requires_grad=True)
    actual = fast(send, rec, features)
    expected = torch.stack(
        [pyg((s, r), edges, e) for s, r, e in zip(send, rec, features)]
    )
    torch.testing.assert_close(actual, expected)
    probe = torch.randn_like(expected)
    inputs = (send, rec, features)
    refs = (
        *pyg.lin_value.parameters(),
        *pyg.lin_edge.parameters(),
        *pyg.lin_skip.parameters(),
    )
    grad = torch.autograd.grad(
        (actual * probe).sum(), (*inputs, *fast.parameters())
    )
    ref = torch.autograd.grad((expected * probe).sum(), (*inputs, *refs))
    for observed, reference in zip(grad, ref):
        torch.testing.assert_close(observed, reference)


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


@pytest.mark.parametrize("dist", ["diagonal", "isotropic"])
def test_single_level_mesh_encoder_and_prior_gradients(dist):
    # Every receiver has two neighbors, so attention weights affect the loss.
    torch.manual_seed(42)
    edges = torch.tensor([[0, 1, 1, 2, 2, 0], [0, 0, 1, 1, 2, 2]])
    encoder = GraphLatentEncoder(
        latent_dim=4,
        g2m_edge_index=edges,
        m2m_edge_index=edges,
        hidden_dim=8,
        processor_layers=1,
        output_dist=dist,
        mesh_layer="transformer",
    )
    graph_emb = dict(
        mesh=torch.randn(2, 3, 8), g2m=torch.randn(2, 6, 8), m2m=None
    )
    params = encoder.compute_dist_params(torch.randn(2, 3, 8), graph_emb)
    assert params.shape == (2, 3, encoder.output_dim)
    params.square().mean().backward()
    (layer,) = encoder.processor.children()
    for p in layer.attention.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
    assert layer.attention.lin_query.weight.grad.abs().sum() > 0


@pytest.mark.parametrize(
    ("variant", "expected"),
    [
        ("interaction", (0, 0, 0)),
        ("transformer", (0, 0, 6)),
        ("transformer_all_mesh", (2, 2, 6)),
        ("graph_transformer", (4, 4, 10)),
    ],
)
def test_benchmark_mesh_variant_reaches_all_components(variant, expected):
    config = Path(__file__).resolve().parents[1] / "data/global_ocean_1.yaml"
    if not config.is_file():
        pytest.skip("The optional Njord 1-degree sample dataset is absent")
    args = SimpleNamespace(
        config_path=config,
        graph="global_hierarchical_graph",
        seed=42,
        hidden_dim=8,
        processor_layers=2,
        batch_size=2,
        ar_steps=4,
        lr=0.001,
        decoder_mesh_layer=variant,
    )
    _, model, _ = load_workload(args, include_global_dataset=False)
    counts = tuple(
        sum(
            isinstance(layer, (GraphAttention, SingleSourceTransfer))
            for layer in part.modules()
        )
        for part in (model.encoder, model.prior_model, model.decoder)
    )
    assert counts == expected
    assert hasattr(model, "m2m_embedders") == (
        variant != "transformer_all_mesh"
    )
    if variant == "graph_transformer":
        assert isinstance(model.decoder.mesh_down_gnns[0], SingleSourceTransfer)
        assert all(
            not isinstance(layer, (InteractionNet, FlexibleNet))
            for layer in model.modules()
        )
        assert all(
            layer.attention.lin_edge is not None
            for layer in model.modules() if isinstance(layer, GraphAttention)
        )
