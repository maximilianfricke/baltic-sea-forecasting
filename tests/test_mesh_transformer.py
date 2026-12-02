"""Mesh attention variants and their local indexing in the Njord benchmark."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from dphpc.pnemo.distributed_graph_efm import LocalLayer
from dphpc.pnemo.workload import load_workload
from dphpc.pnemo import bench
from neural_lam.interaction_net import (
    FlexibleNet,
    GraphAttention,
    InteractionNet,
    MeshTransformer,
)
from neural_lam.models.graph_latent_encoder import GraphLatentEncoder
from neural_lam.utils import make_gnn_seq


def test_scaling_reference_uses_own_run_and_source(tmp_path, monkeypatch):
    run = tmp_path / "experiment"
    reference = run / "one-gpu"
    reference.mkdir(parents=True)
    monkeypatch.setenv("NJORD_RUN_DIR", str(run))
    monkeypatch.setattr(bench, "RUN_DIR", run)
    args = SimpleNamespace(
        K=2, output=run / "two-gpu", reference_dir=reference,
        k2_reference_dir=None, source_config=tmp_path / "data/config.yaml",
        commit="abc", decoder_mesh_layer="graph_transformer",
    )
    metadata = dict(
        K=1, git_commit=args.commit, decoder_mesh_layer=args.decoder_mesh_layer,
        source_config=str(args.source_config),
    )
    path = reference / "metadata.json"
    path.write_text(json.dumps(metadata))
    bench.validate_references(args)

    path.write_text(json.dumps(dict(metadata, source_config="/other/config.yaml")))
    with pytest.raises(ValueError, match="Incompatible K=1 reference"):
        bench.validate_references(args)

    args.reference_dir = tmp_path / "another-experiment"
    with pytest.raises(ValueError, match="must be inside"):
        bench.validate_references(args)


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


def test_bipartite_partition_uses_only_nodes_and_adjacency():
    torch.manual_seed(42)
    src = torch.tensor([4, 1, 3])
    dst = torch.tensor([2, 0, 3])
    local_edges = torch.tensor([[1, 2, 1, 0], [1, 0, 0, 1]])
    global_edges = torch.stack((src[local_edges[0]], dst[local_edges[1]]))
    op = GraphAttention(global_edges, 6, 7, 8)
    graph = SimpleNamespace(
        local_graph=SimpleNamespace(edge_index=local_edges),
        get_src_node_features_in_local_graph=lambda x: x.index_select(0, src),
    )
    local = LocalLayer(op, SimpleNamespace(graph=graph, destination_ids=dst))
    send = torch.randn(2, 5, 6, requires_grad=True)
    receive = torch.randn(2, 4, 7, requires_grad=True)
    expected = torch.stack(
        [op.attention((s, r), global_edges)[dst] for s, r in zip(send, receive)]
    )
    actual = local(send, receive[:, dst], None)
    unused = torch.full((2, 4, 3), float("nan"))
    torch.testing.assert_close(local(send, receive[:, dst], unused), actual)
    torch.testing.assert_close(actual, expected)
    probe = torch.randn_like(actual)
    grads = torch.autograd.grad((actual * probe).sum(), (send, receive))
    refs = torch.autograd.grad((expected * probe).sum(), (send, receive))
    for observed, reference in zip(grads, refs):
        torch.testing.assert_close(observed, reference)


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
        sum(isinstance(layer, GraphAttention) for layer in part.modules())
        for part in (model.encoder, model.prior_model, model.decoder)
    )
    assert counts == expected
    assert hasattr(model, "m2m_embedders") == (
        variant in ("interaction", "transformer")
    )
    if variant == "graph_transformer":
        assert all(
            not isinstance(layer, (InteractionNet, FlexibleNet))
            for layer in model.modules()
        )
        for attr in ("g2m", "m2g", "m2m", "mesh_up", "mesh_down"):
            assert not hasattr(model, f"{attr}_features")
            assert not hasattr(model, f"{attr}_embedder")
            assert not hasattr(model, f"{attr}_embedders")
        for layer in model.modules():
            if isinstance(layer, GraphAttention):
                assert layer.attention.lin_edge is None
                for name in ("lin_key", "lin_query", "lin_value", "lin_skip"):
                    assert getattr(layer.attention, name).bias is None
