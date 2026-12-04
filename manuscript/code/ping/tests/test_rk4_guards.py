"""Outside-kernel guards of the RK4 driver on a tiny run in a temporary folder: a changed launch wrapper and a
sidecar filter initialization that differs from the initial PING rate or per-node r0 are refused; the untouched
run reloads. Exits nonzero on failure."""
import json, os, shutil, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import network82_rk4_run as rr


def main():
    d = tempfile.mkdtemp(prefix="rk4_guard_"); dirs = dict(out=os.path.join(d, "out"), cache=os.path.join(d, "cache"))
    me = os.path.abspath(__file__); res = {}
    launch = dict(rr.pins(), wrapper=dict(path=os.path.relpath(me, rr.HERE), sha256=rr.sha(me)))
    rr.integrate("coarse", launch, dirs, 0.002, 0.001)
    rr.load("coarse", dirs, 0.002, 0.001); res["untouched_reloads"] = True
    for name, wr in (("changed_wrapper_hash", dict(launch["wrapper"], sha256="0" * 64)),
                     ("missing_wrapper", dict(path="no_such_wrapper.py", sha256=launch["wrapper"]["sha256"]))):
        try:
            rr.check_pins(dict(launch, wrapper=wr)); res[name] = False
        except RuntimeError as e:
            res[name] = "wrapper" in str(e)
    side = rr.paths("coarse", dirs)[1]; good = json.load(open(side))
    for name, arm in (("filter_init_PING_refused", "PING"), ("filter_init_SL_refused", "SL")):
        bad = json.loads(json.dumps(good)); bad["filter_initialization"][arm][0] += 1e-12
        json.dump(bad, open(side, "w"))
        try:
            rr.load("coarse", dirs, 0.002, 0.001); res[name] = False
        except RuntimeError as e:
            res[name] = "filter initialization" in str(e)
    json.dump(good, open(side, "w")); rr.load("coarse", dirs, 0.002, 0.001); res["restored_reloads"] = True
    shutil.rmtree(d)
    print(json.dumps(res)); return all(res.values())


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
