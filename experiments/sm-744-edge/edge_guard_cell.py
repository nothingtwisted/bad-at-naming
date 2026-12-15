# ---- ours (team Bad at Naming, SM/LCO): hardened edge guard for the optional late stages ----
# The stages after the base ensemble (GLM, Kimi, GPT reader, ATLAS) have no time limit in this notebook, so a
# slow scored run ends with no file at all. This guard does nothing while there is time. At the edge
# (EDGE_RESERVE_MIN before the 9 h limit) it stops the running stage's worker processes; the stage then takes
# its own failure path, which keeps the last validated submission file. A stage is not started at all when
# less than its minimum useful time is left. No padding: a run that is fast enough is untouched.
import os as _eg_os
import signal as _eg_signal
import threading as _eg_threading
import time as _eg_time

EDGE_RESERVE_MIN = 20.0  # absorbs Kaggle's 5-15 min input-mount overhead before NB_T0; matches tie-break reserve
EDGE_NEED_MIN = {"glm": 80.0, "kimi": 50.0, "clm": 10.0, "atlas": 10.0}  # AK-reviewed thresholds (a1d3f0a)
EDGE_LIMIT_S = 9 * 3600
_EDGE = {"stop": None, "events": []}


def _edge_children_proc():
    """Walk /proc/<pid>/stat to find every descendant PID without psutil."""
    parent = {}
    self_pid = _eg_os.getpid()
    for name in _eg_os.listdir("/proc"):
        if name.isdigit():
            try:
                with open(f"/proc/{name}/stat") as fh:
                    parent[int(name)] = int(fh.read().rsplit(")", 1)[1].split()[1])
            except Exception:
                pass
    found, frontier = set(), {self_pid}
    while frontier:
        frontier = {
            pid
            for pid, par in parent.items()
            if par in frontier and pid not in found and pid != self_pid
        }
        found |= frontier
    return found


def _edge_children():
    """Process ids of every descendant of this kernel process."""
    try:
        import psutil

        return {p.pid for p in psutil.Process(_eg_os.getpid()).children(recursive=True)}
    except Exception:
        return _edge_children_proc()


def _edge_kill(pid):
    try:
        import psutil

        psutil.Process(pid).kill()
    except Exception:
        try:
            _eg_os.kill(pid, getattr(_eg_signal, "SIGKILL", _eg_signal.SIGTERM))
        except Exception:
            pass


def edge_deadline():
    return NB_T0 + EDGE_LIMIT_S - EDGE_RESERVE_MIN * 60


def edge_open(name):
    """True when the stage still has its minimum useful time before the edge."""
    now = _eg_time.time()
    elapsed_h = (now - NB_T0) / 3600
    left = (edge_deadline() - now) / 60
    left_9h = (NB_T0 + EDGE_LIMIT_S - now) / 60
    ok = left >= EDGE_NEED_MIN[name]
    _EDGE["events"].append((name, "start" if ok else "not started", round(left, 1)))
    print(
        f"EDGE GUARD {name}: elapsed {elapsed_h:.2f}h | {left:.1f} min remaining before edge ({left_9h:.1f} min before 9h) | needs {EDGE_NEED_MIN[name]:.0f} min -> {'start' if ok else 'NOT STARTED'}",
        flush=True,
    )
    return ok


def edge_end(stop=None):
    """Call when the stage has returned: its watchdog stops."""
    target = _EDGE["stop"] if stop is None else stop
    if target is not None:
        target.set()
    if stop is None or target is _EDGE["stop"]:
        _EDGE["stop"] = None


def edge_begin(name):
    """Watch the stage that starts now. At the edge, kill the processes it has started (not older ones)."""
    edge_end()
    stop, before, deadline = _eg_threading.Event(), _edge_children(), edge_deadline()

    def watch():
        while not stop.wait(min(5.0, max(0.2, deadline - _eg_time.time()))):
            now = _eg_time.time()
            if now >= deadline:
                elapsed_h = (now - NB_T0) / 3600
                left_9h = (NB_T0 + EDGE_LIMIT_S - now) / 60
                _EDGE["events"].append((name, "stopped at the edge", 0.0))
                print(
                    f"EDGE GUARD {name}: edge reached at elapsed {elapsed_h:.2f}h ({left_9h:.1f} min remaining before 9h), stopping worker processes",
                    flush=True,
                )
                give_up = _eg_time.time() + 180  # never outlive the stage by long: later cells start their own jobs
                while not stop.is_set() and _eg_time.time() < give_up:
                    for pid in sorted(_edge_children() - before, reverse=True):
                        _edge_kill(pid)
                    stop.wait(1.0)
                return

    _eg_threading.Thread(target=watch, daemon=True, name=f"edge-{name}").start()
    _EDGE["stop"] = stop
    return stop
