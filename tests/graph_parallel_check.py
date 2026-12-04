"""
Check that graph-parallel GraphEFM gives the same results as the original.

Every rank builds the original model exactly like neural_lam.train_model and
a graph-parallel copy, then compares training loss, all parameter gradients
and an inference rollout (float64: exact up to round-off, float32: close).
Run with any train_model arguments, e.g.:

torchrun --standalone --nproc_per_node 4 tests/graph_parallel_check.py \
    --config_path <data>/global_ocean_1.yaml \
    --graph global_hierarchical_graph --grad_checkpointing
"""

# Standard library
import os
import sys

# Third-party
import torch
import torch.distributed as dist

# First-party
from neural_lam import graph_parallel
from neural_lam.graph_parallel_run import build, get_owners

TOLERANCE = {torch.float64: 1e-9, torch.float32: 1e-3}


def run(model, batch, seed, parallel):
    """Loss, gradients and an inference rollout from the same RNG seed."""
    model.zero_grad()
    torch.manual_seed(seed)
    loss = model.training_step(batch)
    loss.backward()
    if parallel:
        graph_parallel.all_reduce_gradients(model)
    grads = [
        torch.zeros_like(p) if p.grad is None else p.grad
        for p in model.parameters()
    ]
    torch.manual_seed(seed)
    with torch.no_grad():
        forecast = model.unroll_prediction(*batch[:1], *batch[2:5])[0]
        if parallel:
            forecast = graph_parallel.gather_grid(model, forecast)
    return [loss.detach(), forecast] + grads


def _gloo_uneven_collectives():
    """Gloo lacks uneven all_to_all/all_gather (NCCL has them): emulate them
    with point-to-point messages, for checking on CPU only."""

    def all_to_all(outputs, inputs, group=None, async_op=False):
        rank, ops = dist.get_rank(), []
        for peer, (out, inp) in enumerate(zip(outputs, inputs)):
            if peer == rank:
                out.copy_(inp)
                continue
            if inp.numel():
                ops.append(dist.P2POp(dist.isend, inp.contiguous(), peer))
            if out.numel():
                ops.append(dist.P2POp(dist.irecv, out, peer))
        for work in dist.batch_isend_irecv(ops) if ops else []:
            work.wait()

    def all_gather(outputs, tensor, group=None, async_op=False):
        all_to_all(outputs, [tensor] * len(outputs))

    dist.all_to_all, dist.all_gather = all_to_all, all_gather


def main():
    device = torch.device("cpu")
    if torch.cuda.is_available():
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", device_id=device)
    else:
        dist.init_process_group("gloo")
        _gloo_uneven_collectives()
    rank, size = dist.get_rank(), dist.get_world_size()

    # Two fresh models instead of deep copies: the clamping functions of the
    # model are lambdas bound to the instance they were created for
    reference, data, args = build(sys.argv[1:])
    parallel = graph_parallel.distribute(
        build(sys.argv[1:])[0], get_owners("rcb", args, size)
    )
    torch.set_float32_matmul_precision("highest")
    data.setup("fit")
    batch = torch.utils.data.default_collate(
        [data.train_dataset[i] for i in range(args.batch_size)]
    )

    failed = False
    for dtype in (torch.float64, torch.float32):
        cast = [
            x.to(device, dtype) if x.is_floating_point() else x.to(device)
            for x in batch
        ]
        reference.to(device, dtype)
        parallel.to(dtype)
        expected = run(reference, cast, args.seed, parallel=False)
        actual = run(parallel, cast, args.seed, parallel=True)
        names = ["loss", "forecast"]
        names += [n for n, _ in reference.named_parameters()]

        # Max. error relative to the largest value, worst over all ranks
        errors = torch.stack(
            [
                (a - e).abs().max() / e.abs().max().clamp_min(1e-30)
                for a, e in zip(actual, expected)
            ]
        ).double()
        dist.all_reduce(errors, op=dist.ReduceOp.MAX)
        worst = int(errors[2:].argmax()) + 2
        ok = bool((errors <= TOLERANCE[dtype]).all())
        failed |= not ok
        if rank == 0:
            print(
                f"{size} ranks ({device.type}), {dtype}: "
                f"loss {expected[0].item():.10g}, "
                f"rel. error loss {errors[0]:.1e}, forecast {errors[1]:.1e}, "
                f"gradients max {errors[worst]:.1e} ({names[worst]}) "
                f"-> {'OK' if ok else 'FAILED'}",
                flush=True,
            )
    dist.destroy_process_group()
    sys.exit(int(failed))


if __name__ == "__main__":
    main()
