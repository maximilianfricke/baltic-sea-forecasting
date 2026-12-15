"""GraphEFM operators for grid transfers, mesh-level transfers and mesh processing."""

from dataclasses import dataclass
from typing import Callable

import torch_geometric as pyg

from ...utils import IdentityModule
from . import graph_transformer, graph_transformer_full, interaction_network


@dataclass(frozen=True)
class GraphLayers:
    grid_mesh: Callable
    hierarchy: Callable
    mesh: Callable

    def mesh_sequence(
        self, edge_index, num_gnn_layers, hidden_layers, hidden_dim
    ):
        if num_gnn_layers == 0:
            return IdentityModule()
        return pyg.nn.Sequential(
            "mesh_rep, edge_rep",
            [
                (
                    self.mesh(edge_index, hidden_dim, hidden_layers),
                    "mesh_rep, mesh_rep, edge_rep -> mesh_rep, edge_rep",
                )
                for _ in range(num_gnn_layers)
            ],
        )


_LAYER_SETS = {
    "interaction": GraphLayers(
        interaction_network.make_grid_mesh_layer,
        interaction_network.make_hierarchy_layer,
        interaction_network.make_mesh_layer,
    ),
    "graph_transformer": GraphLayers(
        graph_transformer.make_grid_mesh_layer,
        graph_transformer.make_hierarchy_layer,
        graph_transformer.make_mesh_layer,
    ),
    "graph_transformer_full": GraphLayers(
        graph_transformer.make_grid_mesh_layer,
        graph_transformer.make_hierarchy_layer,
        graph_transformer_full.make_mesh_layer,
    ),
}


def get_graph_layers(variant):
    try:
        return _LAYER_SETS[variant]
    except KeyError as error:
        raise ValueError(f"Unknown mesh layer: {variant}") from error
