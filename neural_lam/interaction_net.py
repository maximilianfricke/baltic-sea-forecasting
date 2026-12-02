from math import prod

# Third-party
import torch
import torch_geometric as pyg
from torch import nn

# Local
from . import utils


class GraphAttention(nn.Module):
    """Batched PyG attention on a directed relation, including halo senders."""

    def __init__(self, edge_index, send_dim, rec_dim, out_dim, edge_dim):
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
            edge_dim=edge_dim,
            root_weight=True,
        )
        # A shared key bias shifts every logit for a receiver by the same
        # amount. Softmax cancels it; its FP32 gradient is only roundoff.
        self.attention.lin_key.bias = None

    def forward(self, send_rep, rec_rep, edge_rep, emb=None):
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
        edge_attr = None
        if self.attention.edge_dim is not None:
            edge_attr = edge_rep.expand(
                *rec_rep.shape[:-2], -1, -1
            ).reshape(-1, self.attention.edge_dim)
        updated = self.attention(nodes, edges, edge_attr)
        return updated.reshape(*rec_rep.shape[:-1], self.out_dim)


class MeshTransformer(GraphAttention):
    """Same-level processor with Njord's node-and-edge return convention."""

    def __init__(self, edge_index, hidden_dim, edge_dim=None):
        super().__init__(
            edge_index, hidden_dim, hidden_dim, hidden_dim, edge_dim
        )

    def forward(self, send_rep, rec_rep, edge_rep, emb=None):
        return super().forward(send_rep, rec_rep, edge_rep), edge_rep


class SingleSourceTransfer(nn.Module):
    """Edge-aware attention when each receiver has at most one incoming edge."""

    def __init__(self, edge_index, send_dim, rec_dim, out_dim, edge_dim):
        super().__init__()
        self.register_buffer("edge_index", edge_index, persistent=False)
        self.value = nn.Linear(send_dim, out_dim)
        self.edge = nn.Linear(edge_dim, out_dim, bias=False)
        self.root = nn.Linear(rec_dim, out_dim)

    def forward(self, send_rep, rec_rep, edge_rep, emb=None):
        src, dst = self.edge_index
        values = self.value(send_rep).index_select(-2, src)
        values = values + self.edge(edge_rep)
        root = self.root(rec_rep)
        # Receivers without a sender get just their root projection.
        return root.index_add(-2, dst, values)


class InteractionNet(pyg.nn.MessagePassing):
    """
    Implementation of a generic Interaction Network,
    from Battaglia et al. (2016)
    """

    # pylint: disable=arguments-differ
    # Disable to override args/kwargs from superclass

    def __init__(
        self,
        edge_index,
        input_dim,
        update_edges=True,
        hidden_layers=1,
        hidden_dim=None,
        edge_chunk_sizes=None,
        aggr_chunk_sizes=None,
        num_rec=None,
        aggr="sum",
        cond_dim=None,
    ):
        """
        Create a new InteractionNet

        edge_index: (2,M), Edges in pyg format, with both sender and receiver
            node indices starting at 0
        input_dim: Dimensionality of input representations,
            for both nodes and edges
        update_edges: If new edge representations should be computed
            and returned
        hidden_layers: Number of hidden layers in MLPs
        hidden_dim: Dimensionality of hidden layers, if None then same
            as input_dim
        edge_chunk_sizes: List of chunks sizes to split edge representation
            into and use separate MLPs for (None = no chunking, same MLP)
        aggr_chunk_sizes: List of chunks sizes to split aggregated node
            representation into and use separate MLPs for
            (None = no chunking, same MLP)
        num_rec: Number of receiver nodes. If None, derive from edge_index under
            assumption that all receiver nodes have at least one incoming edge.
        aggr: Message aggregation method (sum/mean)
        cond_dim: Dimensionality of conditioning embedding. If not None, MLPs
            use conditional layer norm modulated by an embedding of this
            dimensionality, passed as the emb argument to forward.
        """
        assert aggr in ("sum", "mean"), f"Unknown aggregation method: {aggr}"
        super().__init__(aggr=aggr)

        if hidden_dim is None:
            # Default to input dim if not explicitly given
            hidden_dim = input_dim

        # Store number of receiver nodes according to edge_index
        if num_rec is None:
            # Derive from edge_index
            self.num_rec = edge_index[1].max() + 1
        else:
            self.num_rec = num_rec

        # any edge_index used here must start sender and rec. nodes at index 0
        edge_index = torch.stack(
            (edge_index[0] + self.num_rec, edge_index[1]), dim=0
        )  # Make sender indices after rec

        self.register_buffer("edge_index", edge_index, persistent=False)

        # Create MLPs
        edge_mlp_recipe = [3 * input_dim] + [hidden_dim] * (hidden_layers + 1)
        aggr_mlp_recipe = [2 * input_dim] + [hidden_dim] * (hidden_layers + 1)

        if edge_chunk_sizes is None:
            self.edge_mlp = utils.make_mlp(edge_mlp_recipe, cond_dim=cond_dim)
        else:
            self.edge_mlp = SplitMLPs(
                [
                    utils.make_mlp(edge_mlp_recipe, cond_dim=cond_dim)
                    for _ in edge_chunk_sizes
                ],
                edge_chunk_sizes,
            )

        if aggr_chunk_sizes is None:
            self.aggr_mlp = utils.make_mlp(aggr_mlp_recipe, cond_dim=cond_dim)
        else:
            self.aggr_mlp = SplitMLPs(
                [
                    utils.make_mlp(aggr_mlp_recipe, cond_dim=cond_dim)
                    for _ in aggr_chunk_sizes
                ],
                aggr_chunk_sizes,
            )

        self.update_edges = update_edges

    def forward(self, send_rep, rec_rep, edge_rep, emb=None):
        """
        Apply interaction network to update the representations of receiver
        nodes, and optionally the edge representations.

        send_rep: (N_send, d_h), vector representations of sender nodes
        rec_rep: (N_rec, d_h), vector representations of receiver nodes
        edge_rep: (M, d_h), vector representations of edges used
        emb: (..., cond_dim) conditioning embedding, only used if the net was
            created with a cond_dim

        Returns:
        rec_rep: (N_rec, d_h), updated vector representations of receiver nodes
        (optionally) edge_rep: (M, d_h), updated vector representations
            of edges
        """
        # Always concatenate to [rec_nodes, send_nodes] for propagation,
        # but only aggregate to rec_nodes
        node_reps = torch.cat((rec_rep, send_rep), dim=-2)
        edge_rep_aggr, edge_diff = self.propagate(
            self.edge_index, x=node_reps, edge_attr=edge_rep, emb=emb
        )
        rec_diff = self.aggr_mlp(
            torch.cat((rec_rep, edge_rep_aggr), dim=-1), emb
        )

        # Residual connections
        rec_rep = rec_rep + rec_diff

        if self.update_edges:
            edge_rep = edge_rep + edge_diff
            return rec_rep, edge_rep

        return rec_rep

    def message(self, x_j, x_i, edge_attr, emb=None):
        """
        Compute messages from node j to node i.
        """
        return self.edge_mlp(torch.cat((edge_attr, x_j, x_i), dim=-1), emb)

    # pylint: disable-next=signature-differs
    def aggregate(self, inputs, index, ptr, dim_size):
        """
        Overridden aggregation function to:
        * return both aggregated and original messages,
        * only aggregate to number of receiver nodes.
        """
        aggr = super().aggregate(inputs, index, ptr, self.num_rec)
        return aggr, inputs


class PropagationNet(InteractionNet):
    """
    Alternative version of InteractionNet that incentivices the propagation of
    information from sender nodes to receivers.
    """

    def __init__(
        self,
        edge_index,
        input_dim,
        update_edges=True,
        hidden_layers=1,
        hidden_dim=None,
        edge_chunk_sizes=None,
        aggr_chunk_sizes=None,
        aggr="sum",
        num_rec=None,
        cond_dim=None,
    ):
        # Use mean aggregation in propagation version to avoid instability
        super().__init__(
            edge_index,
            input_dim,
            update_edges=update_edges,
            hidden_layers=hidden_layers,
            hidden_dim=hidden_dim,
            edge_chunk_sizes=edge_chunk_sizes,
            aggr_chunk_sizes=aggr_chunk_sizes,
            aggr="mean",
            num_rec=num_rec,
            cond_dim=cond_dim,
        )

    def forward(self, send_rep, rec_rep, edge_rep, emb=None):
        """
        Apply propagation network to update the representations of receiver
        nodes, and optionally the edge representations.

        send_rep: (N_send, d_h), vector representations of sender nodes
        rec_rep: (N_rec, d_h), vector representations of receiver nodes
        edge_rep: (M, d_h), vector representations of edges used

        Returns:
        rec_rep: (N_rec, d_h), updated vector representations of receiver nodes
        (optionally) edge_rep: (M, d_h), updated vector representations
            of edges
        """
        # Always concatenate to [rec_nodes, send_nodes] for propagation,
        # but only aggregate to rec_nodes
        node_reps = torch.cat((rec_rep, send_rep), dim=-2)
        edge_rep_aggr, edge_diff = self.propagate(
            self.edge_index, x=node_reps, edge_attr=edge_rep, emb=emb
        )
        rec_diff = self.aggr_mlp(
            torch.cat((rec_rep, edge_rep_aggr), dim=-1), emb
        )

        # Residual connections
        rec_rep = edge_rep_aggr + rec_diff  # residual is to aggregation

        if self.update_edges:
            edge_rep = edge_rep + edge_diff
            return rec_rep, edge_rep

        return rec_rep

    def message(self, x_j, x_i, edge_attr, emb=None):
        """
        Compute messages from node j to node i.
        """
        # Residual connection is to sender node, propagating information to edge
        return x_j + self.edge_mlp(
            torch.cat((edge_attr, x_j, x_i), dim=-1), emb
        )


class FlexibleNet(pyg.nn.MessagePassing):
    """
    Flexible version of Interaction/Propagation Networks, allows for
    separate sender, receiver and edge dimensions.
    """

    def __init__(
        self,
        edge_index,
        send_node_dim,
        rec_node_dim,
        edge_dim,
        hidden_layers=1,
        num_rec=None,
        propagation=True,
        aggr="mean",
        cond_dim=None,
    ):
        super().__init__(aggr=aggr)
        self.propagation = propagation

        # The output dimensionality has to be the same as receiver
        # or sender nodes, depending on formulation
        hidden_dim = send_node_dim if propagation else rec_node_dim

        # Store number of receiver nodes according to edge_index
        if num_rec is None:
            # Derive from edge_index
            self.num_rec = edge_index[1].max() + 1
        else:
            self.num_rec = num_rec

        # any edge_index used here must start sender and rec. nodes at index 0
        self.register_buffer("edge_index", edge_index, persistent=False)

        # Create MLPs
        edge_mlp_recipe = [send_node_dim + rec_node_dim + edge_dim] + [
            hidden_dim
        ] * (hidden_layers + 1)
        aggr_mlp_recipe = [hidden_dim + rec_node_dim] + [hidden_dim] * (
            hidden_layers + 1
        )

        self.edge_mlp = utils.make_mlp(edge_mlp_recipe, cond_dim=cond_dim)
        self.aggr_mlp = utils.make_mlp(aggr_mlp_recipe, cond_dim=cond_dim)

    def forward(self, send_rep, rec_rep, edge_rep, emb=None):
        """
        Apply propagation network to update the representations of receiver
        nodes, and optionally the edge representations.
        send_rep: (N_send, d_h), vector representations of sender nodes
        rec_rep: (N_rec, d_h), vector representations of receiver nodes
        edge_rep: (M, d_h), vector representations of edges used
        emb: (..., cond_dim) conditioning embedding, only used if the net was
            created with a cond_dim
        Returns:
        rec_rep: (N_rec, d_h), updated vector representations of receiver nodes
        """
        edge_rep_aggr = self.propagate(
            self.edge_index,
            send_rep=send_rep,
            rec_rep=rec_rep,
            edge_attr=edge_rep,
            dim_size=self.num_rec,
            emb=emb,
        )
        rec_diff = self.aggr_mlp(
            torch.cat((rec_rep, edge_rep_aggr), dim=-1), emb
        )

        # Residual connections
        if self.propagation:
            rec_rep = edge_rep_aggr + rec_diff  # residual is to aggregation
        else:
            rec_rep = (
                rec_rep + rec_diff
            )  # residual is to previous rec representation

        return rec_rep

    def message(self, send_rep_j, rec_rep_i, edge_attr, emb=None):
        """
        Compute messages from node j to node i.
        send_rep_j contains sender representations for each edge
        rec_rep_i contains receiver representations for each edge
        """
        mlp_output = self.edge_mlp(
            torch.cat((edge_attr, send_rep_j, rec_rep_i), dim=-1), emb
        )
        if self.propagation:
            # Residual connection is to sender node,
            # propagating information to edge
            return send_rep_j + mlp_output
        else:
            return mlp_output


class SplitMLPs(nn.Module):
    """
    Module that feeds chunks of input through different MLPs.
    Split up input along dim -2 using given chunk sizes and feeds
    each chunk through separate MLPs.
    """

    def __init__(self, mlps, chunk_sizes):
        super().__init__()
        assert len(mlps) == len(
            chunk_sizes
        ), "Number of MLPs must match the number of chunks"

        self.mlps = nn.ModuleList(mlps)
        self.chunk_sizes = chunk_sizes

    def forward(self, x, emb=None):
        """
        Chunk up input and feed through MLPs

        x: (..., N, d), where N = sum(chunk_sizes)
        emb: (..., cond_dim) conditioning embedding, passed on to the MLPs

        Returns:
        joined_output: (..., N, d), concatenated results from the MLPs
        """
        chunks = torch.split(x, self.chunk_sizes, dim=-2)
        chunk_outputs = [
            mlp(chunk_input, emb) for mlp, chunk_input in zip(self.mlps, chunks)
        ]
        return torch.cat(chunk_outputs, dim=-2)
