"""Local test of edge_guard_cell.py with real child processes and no data. Run: python -I smoke_test.py"""
import pathlib, subprocess, sys, time

src = (pathlib.Path(__file__).parent / "edge_guard_cell.py").read_text(encoding="utf-8")
G = {}
exec(compile(src, "edge_guard_cell.py", "exec"), G)
import psutil

SLEEP = [sys.executable, "-c", "import time; time.sleep(120)"]
# a parent that starts a grandchild, like v1_stage.py starting its reader binaries
NESTED = [sys.executable, "-c", "import subprocess,sys,time; subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)']); time.sleep(120)"]
alive = lambda: {p.pid for p in psutil.Process().children(recursive=True) if p.is_running() and p.status() != psutil.STATUS_ZOMBIE}

def set_left(minutes):
    """Pretend the notebook started so that `minutes` remain before the edge."""
    G["NB_T0"] = time.time() - (G["EDGE_LIMIT_S"] - G["EDGE_RESERVE_MIN"] * 60) + minutes * 60

# 1. edge_open thresholds
set_left(41); assert G["edge_open"]("glm")
set_left(39); assert not G["edge_open"]("glm")
set_left(11); assert G["edge_open"]("atlas") and not G["edge_open"]("kimi")

# 2. a stage that finishes in time is untouched, and its watchdog stops
set_left(30)
eg = G["edge_begin"]("kimi")
r = subprocess.run([sys.executable, "-c", "print('done')"], check=True, capture_output=True)
G["edge_end"](eg)
assert r.stdout.strip() == b"done" and eg.is_set() and G["_EDGE"]["stop"] is None

# 3. at the edge the stage's processes are killed, including grandchildren; an older process survives
old = subprocess.Popen(SLEEP)
time.sleep(0.5)
set_left(4 / 60)                      # 4 seconds before the edge
t0 = time.time()
eg = G["edge_begin"]("glm")
try:
    subprocess.run(NESTED, check=True)
    raise SystemExit("FAIL: the stage was not stopped")
except subprocess.CalledProcessError as e:
    took = time.time() - t0
    print(f"stage stopped after {took:.1f} s with return code {e.returncode}")
    assert 3 < took < 20
finally:
    G["edge_end"](eg)
time.sleep(2.5)
left = alive()
older = {old.pid} | {q.pid for q in psutil.Process(old.pid).children(recursive=True)}  # a venv launcher is two processes
assert left == older, f"expected only the older process to survive, got {left} (older is {older})"
assert old.poll() is None

# 4. past the edge, a new stage's workers die at once (the fast-skip path for GLM uses edge_open instead)
set_left(-1)
assert not G["edge_open"]("clm")
t0 = time.time()
eg = G["edge_begin"]("clm")
p = subprocess.Popen(SLEEP)
rc = p.wait()
G["edge_end"](eg)
assert time.time() - t0 < 10 and rc != 0 and old.poll() is None

# 5. a watchdog that is never ended does not kill later jobs (it is replaced by the next edge_begin)
set_left(30)
eg1 = G["edge_begin"]("kimi")
eg2 = G["edge_begin"]("atlas")
assert eg1.is_set() and not eg2.is_set()
G["edge_end"]()
assert eg2.is_set()

# 6. the /proc fallback is not testable on this machine; check the psutil path found the same children
assert G["_edge_children"]() == {q.pid for q in psutil.Process().children(recursive=True)}
old.kill(); old.wait()
print("events:", G["_EDGE"]["events"][-6:])
print("ALL EDGE GUARD TESTS PASSED")
