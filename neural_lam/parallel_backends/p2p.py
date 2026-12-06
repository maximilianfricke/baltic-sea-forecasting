"""Receiver-owned P2P halos and reverse-gradient accumulation."""

from dataclasses import dataclass
from functools import partial

import torch
import torch.distributed as dist

from . import LocalRelation


@dataclass(frozen=True)
class HaloPlan:
    group: dist.ProcessGroup
    peers: tuple
    send_indices: tuple
    receive_counts: tuple


def build_relation(edges, src, dst, group, device):
    """Place owned senders first, followed by sorted halos from each peer."""
    rank, size = dist.get_rank(group), dist.get_world_size(group)
    own_src = torch.where(src == rank)[0]
    own_dst = torch.where(dst == rank)[0]
    senders, receivers = edges
    source_ranks, dest_ranks = src[senders], dst[receivers]
    edge_ids = torch.where(dest_ranks == rank)[0]
    outgoing = (source_ranks == rank) & (dest_ranks != rank)
    incoming = (dest_ranks == rank) & (source_ranks != rank)

    src_map = torch.full((len(src),), -1, dtype=torch.long)
    src_map[own_src] = torch.arange(len(own_src))
    dst_map = torch.full((len(dst),), -1, dtype=torch.long)
    dst_map[own_dst] = torch.arange(len(own_dst))
    send_indices, receive_counts = [], []
    offset = len(own_src)
    for peer in range(size):
        send = senders[outgoing & (dest_ranks == peer)].unique(sorted=True)
        halo = senders[incoming & (source_ranks == peer)].unique(sorted=True)
        send_indices.append(src_map[send].to(device))
        receive_counts.append(len(halo))
        src_map[halo] = torch.arange(offset, offset + len(halo))
        offset += len(halo)
    plan = HaloPlan(
        group, tuple(dist.get_global_rank(group, i) for i in range(size)),
        tuple(send_indices), tuple(receive_counts),
    )
    local = torch.stack((src_map[senders[edge_ids]], dst_map[receivers[edge_ids]]))
    return LocalRelation(
        local.to(device), edge_ids, partial(exchange_halo, plan=plan)
    )


def _wait(operations):
    if operations:
        for request in dist.batch_isend_irecv(operations):
            request.wait()


class _P2PHalo(torch.autograd.Function):
    @staticmethod
    def forward(ctx, features, plan):
        ctx.plan, ctx.shape = plan, features.shape
        sends, receives, operations = [], [], []
        for peer, global_peer in enumerate(plan.peers):
            if plan.send_indices[peer].numel():
                sends.append(
                    features.index_select(
                        -2, plan.send_indices[peer]
                    ).contiguous()
                )
                operations.append(
                    dist.P2POp(dist.isend, sends[-1], global_peer, plan.group)
                )
            if plan.receive_counts[peer]:
                value = features.new_empty(
                    (
                        *features.shape[:-2],
                        plan.receive_counts[peer],
                        features.shape[-1],
                    )
                )
                receives.append(value)
                operations.append(
                    dist.P2POp(dist.irecv, value, global_peer, plan.group)
                )
        _wait(operations)
        return (
            torch.cat(receives, -2)
            if receives
            else features.new_empty(
                (*features.shape[:-2], 0, features.shape[-1])
            )
        )

    @staticmethod
    def backward(ctx, gradient):
        plan = ctx.plan
        result = gradient.new_zeros(ctx.shape)
        sends, receives, operations = [], [], []
        offset = 0
        for peer, global_peer in enumerate(plan.peers):
            count = plan.receive_counts[peer]
            if count:
                sends.append(
                    gradient[..., offset : offset + count, :].contiguous()
                )
                offset += count
                operations.append(
                    dist.P2POp(dist.isend, sends[-1], global_peer, plan.group)
                )
            if plan.send_indices[peer].numel():
                value = gradient.new_empty(
                    (
                        *ctx.shape[:-2],
                        len(plan.send_indices[peer]),
                        ctx.shape[-1],
                    )
                )
                receives.append((peer, value))
                operations.append(
                    dist.P2POp(dist.irecv, value, global_peer, plan.group)
                )
        _wait(operations)
        for peer, value in receives:
            result.index_add_(-2, plan.send_indices[peer], value)
        return result, None


def exchange_halo(features, plan):
    """Return owned sender features followed by the required remote halos."""
    if len(plan.peers) == 1:
        return features
    return torch.cat((features, _P2PHalo.apply(features, plan)), dim=-2)
