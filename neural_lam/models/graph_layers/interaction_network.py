"""GraphEFM layer constructors for the original Interaction Network."""

from ...interaction_net import FlexibleNet, InteractionNet, PropagationNet


def make_grid_mesh_layer(
    *, edge_index, send_node_dim, rec_node_dim, edge_dim,
    hidden_layers, num_rec, propagation, aggr,
):
    return FlexibleNet(
        edge_index, send_node_dim, rec_node_dim, edge_dim,
        hidden_layers=hidden_layers, num_rec=num_rec,
        propagation=propagation, aggr=aggr,
    )


def make_hierarchy_layer(
    edge_index, hidden_dim, hidden_layers, *, propagation=False,
):
    layer = PropagationNet if propagation else InteractionNet
    return layer(
        edge_index, hidden_dim, hidden_layers=hidden_layers, update_edges=False
    )


def make_mesh_layer(edge_index, hidden_dim, hidden_layers):
    return InteractionNet(edge_index, hidden_dim, hidden_layers=hidden_layers)
