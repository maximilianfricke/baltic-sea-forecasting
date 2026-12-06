"""Keep a graph-parallel rank on the CPU pool granted to its Slurm step."""

import os
import sys
from dataclasses import dataclass
from typing import FrozenSet


@dataclass(frozen=True)
class SharedCPUs:
    ids: FrozenSet[int]

    @classmethod
    def capture(cls, expected):
        """Capture before CUDA/NCCL setup, while the full step mask is visible."""
        if not hasattr(os, "sched_getaffinity"):
            raise RuntimeError("Shared Slurm CPU affinity requires Linux")
        ids = frozenset(os.sched_getaffinity(0))
        if expected < 1 or len(ids) != expected:
            raise RuntimeError(
                f"Expected {expected} allocated CPUs, inherited {sorted(ids)}"
            )
        return cls(ids)

    @classmethod
    def from_argument(cls, cpu_ids):
        if cpu_ids is None:
            return None
        return cls(frozenset(map(int, cpu_ids.split(","))))

    def restore(self, phase, rank):
        before = os.sched_getaffinity(0)
        os.sched_setaffinity(0, self.ids)
        actual = os.sched_getaffinity(0)
        if actual != self.ids:
            raise RuntimeError(
                f"Rank {rank} expected {sorted(self.ids)}, got {sorted(actual)}"
            )
        print(
            f"CPU_MASK rank={rank} phase={phase} before={sorted(before)} "
            f"actual={sorted(actual)}",
            flush=True,
        )


def launch(expected, module, args):
    """Run inside one srun task and pass its verified CPU IDs to every child."""
    pool = SharedCPUs.capture(expected)
    cpu_ids = ",".join(map(str, sorted(pool.ids)))
    os.execv(sys.executable, [
        sys.executable, "-m", "torch.distributed.run", "--standalone",
        "--nproc-per-node=gpu", "-m", module, *args, "--shared-cpus", cpu_ids,
    ])


if __name__ == "__main__":
    launch(int(sys.argv[1]), sys.argv[2], sys.argv[3:])
