"""Training subprocess. Install limits before importing the numeric stack."""

import csv
import os
from pathlib import Path
import sys
import uuid

MEMORY = 2 * 1024**3
CPU_SECONDS = 60


def set_worker_limits():
    if os.name == "nt":
        import win32api
        import win32job

        job = win32job.CreateJobObject(None, "reviews-" + uuid.uuid4().hex)
        kind = win32job.JobObjectExtendedLimitInformation
        limits = win32job.QueryInformationJobObject(job, kind)
        basic = limits["BasicLimitInformation"]
        basic["LimitFlags"] |= (win32job.JOB_OBJECT_LIMIT_PROCESS_MEMORY
                                | win32job.JOB_OBJECT_LIMIT_PROCESS_TIME
                                | win32job.JOB_OBJECT_LIMIT_ACTIVE_PROCESS)
        basic["ActiveProcessLimit"] = 1
        basic["PerProcessUserTimeLimit"] = CPU_SECONDS * 10_000_000
        limits["ProcessMemoryLimit"] = MEMORY
        win32job.SetInformationJobObject(job, kind, limits)
        win32job.AssignProcessToJobObject(job, win32api.GetCurrentProcess())
        return job

    import resource

    for kind, maximum in ((resource.RLIMIT_CPU, CPU_SECONDS), (resource.RLIMIT_AS, MEMORY),
                          (resource.RLIMIT_FSIZE, 16 * 1024 * 1024)):
        resource.setrlimit(kind, (maximum, maximum))


if __name__ == "__main__":
    handle = set_worker_limits()
    from pipeline.orchestrator import _train

    try:
        _train(*(Path(arg) for arg in sys.argv[1:]))
    except (ValueError, csv.Error, OverflowError):
        sys.exit(2)
