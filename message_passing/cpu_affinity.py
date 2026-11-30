"""Optional per-rank CPU placement inside a verified Slurm step."""

# Standard library
import os
from pathlib import Path


def _thread_masks():
    masks = {}
    for entry in Path("/proc/self/task").iterdir():
        thread = int(entry.name)
        try:
            masks[thread] = os.sched_getaffinity(thread)
        except ProcessLookupError:
            pass  # A helper thread may have exited during enumeration.
    return masks


def check_rank_cpus(cpus):
    assigned = set(cpus)
    main = os.sched_getaffinity(0)
    escaped = {
        thread: sorted(mask)
        for thread, mask in _thread_masks().items()
        if not mask <= assigned
    }
    if main != assigned or escaped:
        raise RuntimeError(
            f"CPU placement changed: expected {sorted(assigned)}, "
            f"main={sorted(main)}, helper masks outside assignment={escaped}"
        )


def bind_rank_cpus(cpus):
    assigned = set(cpus)
    os.sched_setaffinity(0, assigned)
    for thread, mask in _thread_masks().items():
        if not mask <= assigned:
            try:
                os.sched_setaffinity(thread, assigned)
            except ProcessLookupError:
                pass
    check_rank_cpus(cpus)


def pin_slurm_rank(expected_cpus):
    """Pin a rank to its share of the CPUs exposed by one Slurm task."""
    if not (
        os.environ.get("SLURM_JOB_ID")
        and os.environ.get("SLURM_STEP_ID", "").isdigit()
    ):
        raise RuntimeError("CPU pinning requires an explicit Slurm job step")
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) != expected_cpus:
        raise RuntimeError(
            f"Slurm step exposes {cpus}, expected {expected_cpus} CPUs"
        )
    rank = int(os.environ["LOCAL_RANK"])
    ranks = int(os.environ["LOCAL_WORLD_SIZE"])
    if not 0 <= rank < ranks or len(cpus) < ranks or len(cpus) % ranks:
        raise RuntimeError(f"Cannot split {cpus} evenly across {ranks} ranks")
    width = len(cpus) // ranks
    assigned = cpus[rank * width : (rank + 1) * width]
    bind_rank_cpus(assigned)
    return {"job_cpu_ids": cpus, "rank_cpu_ids": assigned}
