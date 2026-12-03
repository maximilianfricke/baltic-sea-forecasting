"""Verify the shared Linux CPU pool on the actual rank and loader processes."""

import csv
import json
import os


def slurm_pool():
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) != 8:
        raise RuntimeError(f"Expected eight Slurm CPUs at startup, got {cpus}")
    return cpus


def restore_pool(cpus):
    before = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, cpus)
    return before


def snapshot(pid, cpus):
    observed = sorted(os.sched_getaffinity(pid))
    if observed != cpus:
        raise RuntimeError(f"PID {pid}: expected CPU mask {cpus}, observed {observed}")
    return {"pid": pid, "cpus": observed}


def init_shared_worker(worker_id, *, cpus, directory, rank):
    # This function runs inside the spawned PyTorch DataLoader worker.
    before = restore_pool(cpus)
    record = dict(snapshot(os.getpid(), cpus), before=before, worker_id=worker_id)
    path = directory / f"loader-rank{rank}-worker{worker_id}.json"
    path.write_text(json.dumps(record) + "\n")


class SharedRankCPUs:
    def __init__(self, directory, rank):
        self.directory = directory
        self.rank = rank
        ids = os.environ["NJORD_SHARED_CPU_IDS"].split(",")
        self.cpus = sorted({int(cpu) for cpu in ids})
        if len(self.cpus) != 8:
            raise ValueError(f"Invalid shared CPU pool: {self.cpus}")
        self.record = {"expected": self.cpus, "rank": rank, "samples": {}}

    def restore(self, phase):
        before = restore_pool(self.cpus)
        self.record["samples"][phase] = dict(snapshot(os.getpid(), self.cpus), before=before)
        self.save()

    def check(self, phase, *, worker_alive):
        sample = {"rank": snapshot(os.getpid(), self.cpus)}
        if worker_alive:
            # One worker per rank. Read its own reported PID, then check it from the parent.
            path = self.directory / f"loader-rank{self.rank}-worker0.json"
            sample["worker"] = snapshot(json.loads(path.read_text())["pid"], self.cpus)
        self.record["samples"][phase] = sample
        self.save()

    def save(self):
        path = self.directory / f"affinity-rank{self.rank}.json"
        path.write_text(json.dumps(self.record, indent=2) + "\n")


def write_affinity_table(output, launch_rows):
    fields = ("case_id", "rank", "phase", "role", "pid", "cpus")
    with (output / "affinity.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for launch in launch_rows:
            case = launch["case_id"]
            for rank in range(int(launch["K"])):
                path = output / "cases" / case / f"affinity-rank{rank}.json"
                samples = json.loads(path.read_text())["samples"]
                for phase in ("after_first_batches", "before_measurement", "after_measurement"):
                    for role, process in samples[phase].items():
                        writer.writerow(dict(
                            case_id=case, rank=rank, phase=phase, role=role,
                            pid=process["pid"], cpus=" ".join(map(str, process["cpus"])),
                        ))


if __name__ == "__main__":
    print(",".join(map(str, slurm_pool())))
