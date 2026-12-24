"""
Run a command under a memory limit, and kill it before it can take the machine down.

The DGX Spark has one pool of memory (121 GB) shared by the CPU and the GPU, and vLLM
and other jobs live in it too. A training run that grows past what is free does not
fail on its own - the whole machine goes down. This watchdog stops the run first.

The command's memory is its RSS plus the CUDA memory nvidia-smi reports for it, summed
over the process and all its children. (On this machine CUDA allocations do not
show up in RSS, so both are needed.) The command is stopped (SIGTERM, then SIGKILL
after 15 s) when either
  - its memory goes over --limit-gb, or
  - the whole machine's MemAvailable falls under --floor-gb, whoever is using it.

Every sample is cheap (one /proc read per process, one nvidia-smi call), and the peak
is written to the log, so a run that finishes also tells you how close it came.

Usage
  python mem_watchdog.py --limit-gb 30 --log run_mem.txt -- python train_mixed.py ...
Exit code: the command's own, or 137 if the watchdog stopped it.
"""
import argparse
import os
import signal
import subprocess
import sys
import time


def tree(pid):
    """pid and all its descendants."""
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        out.append(p)
        try:
            with open(f"/proc/{p}/task/{p}/children") as f:
                todo.extend(int(c) for c in f.read().split())
        except OSError:
            pass
    return out


def rss_gb(pid):
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    return 0.0


def cuda_gb_by_pid():
    try:
        o = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                            "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    used = {}
    for line in o.splitlines():
        try:
            p, m = (x.strip() for x in line.split(","))
            used[int(p)] = int(m) / 1024
        except ValueError:
            pass   # "[N/A]" or similar
    return used


def mem_available_gb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 ** 2
    return float("inf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-gb", type=float, required=True,
                    help="stop the command if its RSS + CUDA memory goes over this")
    ap.add_argument("--floor-gb", type=float, default=6.0,
                    help="stop the command if the machine's MemAvailable falls under this")
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--log", default=None, help="append samples and the verdict here")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        raise SystemExit("no command given")

    log = open(a.log, "a") if a.log else None

    def say(msg):
        line = f"[watchdog {time.strftime('%H:%M:%S')}] {msg}"
        print(line, file=sys.stderr, flush=True)
        if log:
            log.write(line + "\n")
            log.flush()

    avail0 = mem_available_gb()
    if avail0 - a.limit_gb < a.floor_gb:
        say(f"refusing to start: {avail0:.1f} GB available, the run may use {a.limit_gb} GB, "
            f"which would leave less than the {a.floor_gb} GB floor")
        sys.exit(2)

    proc = subprocess.Popen(cmd, start_new_session=True)
    say(f"started pid {proc.pid} (limit {a.limit_gb} GB, floor {a.floor_gb} GB, "
        f"{avail0:.1f} GB available): {' '.join(cmd)}")
    peak, peak_at, last_log, reason = 0.0, 0.0, 0.0, None
    t0 = time.time()

    # The command runs in its own session, so a signal sent to the watchdog would not
    # reach it. Pass SIGTERM/SIGINT on, so stopping the watchdog stops the run cleanly
    # (needed for planned shutdowns); the loop below then waits for it to exit.
    def forward(signum, _frame):
        nonlocal reason
        reason = reason or f"watchdog received signal {signum}; passed it on"
        say(f"received signal {signum}: sending SIGTERM to the run")
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    signal.signal(signal.SIGTERM, forward)
    signal.signal(signal.SIGINT, forward)
    while proc.poll() is None:
        pids = tree(proc.pid)
        cuda = cuda_gb_by_pid()
        used = sum(rss_gb(p) + cuda.get(p, 0.0) for p in pids)
        avail = mem_available_gb()
        if used > peak:
            peak, peak_at = used, time.time() - t0
        over = None
        if used > a.limit_gb:
            over = f"run uses {used:.1f} GB, over the {a.limit_gb} GB limit"
        elif avail < a.floor_gb:
            over = f"machine has only {avail:.1f} GB available (floor {a.floor_gb} GB)"
        if over:
            reason = over
            say(f"STOPPING: {reason}")
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            break
        if time.time() - last_log > 60:
            say(f"run {used:.1f} GB (peak {peak:.1f}), machine available {avail:.1f} GB")
            last_log = time.time()
        time.sleep(a.interval)
    rc = proc.wait()
    say(f"finished rc={rc}; peak {peak:.1f} GB at {peak_at / 60:.1f} min"
        + (f"; stopped because {reason}" if reason else ""))
    sys.exit(137 if reason else rc)


if __name__ == "__main__":
    main()
