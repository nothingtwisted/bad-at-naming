# ---- ours (team Bad at Naming, GB): edge guard for the optional late stages ----
# The stages after the base ensemble (GLM, Kimi, GPT reader, ATLAS) have no time limit in this notebook, so a
# slow scored run ends with no file at all. This guard does nothing while there is time. At the edge
# (EDGE_RESERVE_MIN before the 9 h limit) it stops the running stage's worker processes; the stage then takes
# its own failure path, which keeps the last validated submission file. A stage is not started at all when
# less than its minimum useful time is left. No padding: a run that is fast enough is untouched.
import os as _eg_os
import signal as _eg_signal
import threading as _eg_threading
import time as _eg_time

EDGE_RESERVE_MIN = 15.0  # same reserve the tie-break cell keeps "for part 3 and the audit"
EDGE_NEED_MIN = {"glm": 40.0, "kimi": 15.0, "clm": 10.0, "atlas": 10.0}  # do not start a stage with less than this left
EDGE_LIMIT_S = 9 * 3600
_EDGE = {"stop": None, "events": []}


def _edge_children():
    """Process ids of every descendant of this kernel process."""
    try:
        import psutil

        return {p.pid for p in psutil.Process(_eg_os.getpid()).children(recursive=True)}
    except Exception:
        parent = {}
        for name in _eg_os.listdir("/proc"):
            if name.isdigit():
                try:
                    with open(f"/proc/{name}/stat") as fh:
                        parent[int(name)] = int(fh.read().rsplit(")", 1)[1].split()[1])
                except Exception:
                    pass
        found, frontier = set(), {_eg_os.getpid()}
        while frontier:
            frontier = {pid for pid, par in parent.items() if par in frontier and pid not in found}
            found |= frontier
        return found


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
    left = (edge_deadline() - _eg_time.time()) / 60
    ok = left >= EDGE_NEED_MIN[name]
    _EDGE["events"].append((name, "start" if ok else "not started", round(left, 1)))
    print(f"EDGE GUARD {name}: {left:.1f} min before the edge, needs {EDGE_NEED_MIN[name]:.0f} -> {'start' if ok else 'NOT STARTED'}", flush=True)
    return ok


def edge_end(stop=None):
    """Call when the stage has returned: its watchdog stops."""
    stop = stop or _EDGE["stop"]
    if stop is not None:
        stop.set()
    _EDGE["stop"] = None


def edge_begin(name):
    """Watch the stage that starts now. At the edge, kill the processes it has started (not older ones)."""
    edge_end()
    stop, before, deadline = _eg_threading.Event(), _edge_children(), edge_deadline()

    def watch():
        while not stop.wait(min(5.0, max(0.2, deadline - _eg_time.time()))):
            if _eg_time.time() >= deadline:
                _EDGE["events"].append((name, "stopped at the edge", 0.0))
                print(f"EDGE GUARD {name}: edge reached, stopping its worker processes", flush=True)
                give_up = _eg_time.time() + 180  # never outlive the stage by long: later cells start their own jobs
                while not stop.is_set() and _eg_time.time() < give_up:
                    for pid in sorted(_edge_children() - before, reverse=True):
                        _edge_kill(pid)
                    stop.wait(1.0)
                return

    _eg_threading.Thread(target=watch, daemon=True, name=f"edge-{name}").start()
    _EDGE["stop"] = stop
    return stop


# ---- 20-second check of the guard on Kaggle's Linux machine (no data, no GPU). Paste this whole cell into any notebook. ----
import subprocess, sys, time
NB_T0 = time.time() - (EDGE_LIMIT_S - EDGE_RESERVE_MIN * 60) + 5          # pretend the edge is 5 seconds away
NESTED = [sys.executable, "-c", "import subprocess,sys,time; subprocess.Popen(['sleep','300']); time.sleep(300)"]
older = subprocess.Popen(["sleep", "60"])                                 # started before the stage: must survive
t0 = time.time(); eg = edge_begin("glm")
try:
    subprocess.run(NESTED, check=True); print("FAIL: the stage was not stopped")
except subprocess.CalledProcessError as e:
    print(f"stage stopped after {time.time() - t0:.1f} s, return code {e.returncode} (expected about 5 s and -9)")
finally:
    edge_end(eg)
time.sleep(2)
survivors = _edge_children()
print("older process still running:", older.poll() is None, "| processes left:", len(survivors), "(expected 1)")
assert older.poll() is None and survivors == {older.pid}
older.kill(); older.wait()
print("EDGE GUARD WORKS ON THIS MACHINE")
