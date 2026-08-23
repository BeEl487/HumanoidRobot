"""Find and control a run's live training process by OS-level PID, not a QProcess handle this app
holds -- this dashboard never launches training itself (no "Start Training" button exists; every
run in the table was started from a terminal, exactly like every run in this project's history so
far), so the only way to act on one is to go find its process on the machine.

Matching strategy: every pipeline's launch_command (pipelines.py) puts the run's identifying name
literally in argv -- `--run-name <name>` for the MuJoCo pipelines, `--task <name>` for Isaac Lab
(where the task name IS the run name, see PipelineAdapter.supports_run_name=False's comment). Scan
every process's command line for that name as a substring. This also naturally catches wrapper
layers (isaaclab.bat's cmd.exe host, if any) alongside the actual python/kit.exe doing the work,
since batch files pass `%*` straight through -- acting on the union of matches plus their full
descendant trees covers the whole launch regardless of how many layers deep it is.

Pause/resume is OS-level process suspension (NtSuspendProcess/NtResumeProcess via psutil, supported
on Windows and POSIX alike) -- there's no cooperative pause signal built into any training script
here, and adding one would mean touching every pipeline's entrypoint. Suspension freezes the whole
process tree in place; nothing (SB3, PhysX, Isaac Sim) needs to know this happened, so it's the one
control that works identically regardless of which pipeline or engine a run is using.

Caveat: psutil.Process.status() does not reliably report a Windows process as "stopped" while
suspended (Windows has no direct POSIX-style SIGSTOP status to query), so "is this run currently
paused" is tracked in-app (see StatsView._paused_runs) rather than read back from the OS -- correct
for the life of this dashboard session, but forgotten if the dashboard restarts while a run is still
actually suspended on the OS side.
"""

from __future__ import annotations

from pathlib import Path

import psutil


def find_run_processes(run_name: str) -> list[psutil.Process]:
    """Every live process whose command line mentions run_name, plus their full descendant trees,
    deduplicated by pid. Empty if nothing matches (run isn't currently live, or was started under a
    name this couldn't see -- e.g. launched with a different --run-name than the run directory)."""
    matched: dict[int, psutil.Process] = {}
    for proc in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmdline = proc.info.get("cmdline") or []
            if any(run_name in arg for arg in cmdline):
                matched[proc.pid] = proc
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    all_procs: dict[int, psutil.Process] = dict(matched)
    for proc in matched.values():
        try:
            for child in proc.children(recursive=True):
                all_procs[child.pid] = child
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return list(all_procs.values())


def end_run(run_name: str) -> int:
    """Terminate every process found for this run. Hard kill (no graceful SB3/Isaac Lab shutdown
    hook exists to ask for one) -- whatever the pipeline's periodic checkpoint callback already
    saved survives; anything since is lost. Returns how many processes were signalled."""
    procs = find_run_processes(run_name)
    for proc in procs:
        try:
            proc.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    _, alive = psutil.wait_procs(procs, timeout=3)
    for proc in alive:
        try:
            proc.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return len(procs)


def pause_run(run_name: str) -> int:
    procs = find_run_processes(run_name)
    for proc in procs:
        try:
            proc.suspend()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return len(procs)


def resume_run(run_name: str) -> int:
    procs = find_run_processes(run_name)
    for proc in procs:
        try:
            proc.resume()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return len(procs)


def request_checkpoint(run_dir: Path) -> None:
    """Ask a live training process to checkpoint (save + evaluate + render + update the dashboard)
    right now, on top of its normal eval_freq/eval_interval_seconds cadence -- a file-based signal
    (PeriodicArtifactCallback/RGBDArtifactCallback poll for and consume this once per _on_step),
    matching this project's existing convention for dashboard<->training-process communication
    (live_status.json, STALL_DETECTED.flag) rather than a new IPC channel. No live-process check
    here (unlike pause/resume/end_run above) -- writing the flag is harmless even if nothing is
    currently running; it just sits there until a process reads and deletes it, or is cleaned up
    the next time a run actually starts."""
    (run_dir / "CHECKPOINT_REQUEST.flag").write_text("requested from dashboard\n", encoding="utf-8")
