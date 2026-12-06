"""PhysicsNeMo's receiver-owned partition and sender-feature ordering."""

import contextlib
import io

import torch
import torch.distributed as dist
from physicsnemo.nn.module.gnn_layers.distributed_graph import (
    DistributedGraph,
    edge_index_to_csc,
    partition_graph_with_id_mapping,
)
from torch.distributed.nn.functional import all_to_all_single

from . import LocalRelation


def _gloo_exchange(partition, group, rank):
    """Use PhysicsNeMo's ordering with Gloo's uneven single-tensor collective."""
    indices = torch.cat(partition.scatter_indices).long()
    send_sizes = partition.sizes[rank]
    recv_sizes = [sizes[rank] for sizes in partition.sizes]
    recv_count = sum(recv_sizes)

    def exchange(features):
        nodes = features.movedim(-2, 0)
        # Like PhysicsNeMo, accumulate repeated sender gradients in FP32
        # for FP16/BF16 features. The wire dtype is the original dtype.
        if nodes.dtype in (torch.float16, torch.bfloat16):
            nodes = nodes.float()
        send = nodes.index_select(0, indices).to(features.dtype).contiguous()
        out = send.new_empty((recv_count, *send.shape[1:]))
        received = all_to_all_single(
            out, send, output_split_sizes=recv_sizes,
            input_split_sizes=send_sizes, group=group,
        )
        return received.movedim(0, -2)

    return exchange


def build_relation(edges, src, dst, group, device):
    size, rank = dist.get_world_size(group), dist.get_rank(group)
    offsets, indices, permutation = edge_index_to_csc(edges, len(dst))
    partition = partition_graph_with_id_mapping(
        offsets, indices, src, dst, size, rank, device
    )
    with contextlib.redirect_stdout(io.StringIO()):
        graph = DistributedGraph(
            offsets, indices, size, graph_partition=partition, process_group=group
        )
    local = torch.stack((
        partition.local_indices.long(),
        torch.repeat_interleave(partition.local_offsets.diff()),
    )).to(device)
    edge_ids = permutation[partition.map_partitioned_edge_ids_to_global.cpu()]

    if dist.get_backend(group) == "gloo":
        return LocalRelation(
            local, edge_ids, _gloo_exchange(partition, group, rank)
        )

    def exchange(features):
        return graph.get_src_node_features_in_local_graph(
            features.movedim(-2, 0)
        ).movedim(0, -2)

    return LocalRelation(local, edge_ids, exchange)
