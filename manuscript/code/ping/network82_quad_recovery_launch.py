"""One-time full saved-data quadratic recovery (overnight_release.md 4ee5e0b; protocol quadratic_recovery_protocol.md).
One worker, BLAS 1, caps 2 h / 16 GB new output / 40 GB RSS. Refuses a dirty ping tree or an existing output.
    ../.venv/bin/python network82_quad_recovery_launch.py "<authorization text>"
"""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
import json
import network82_quad_recovery as qr, network82_het as h, network82_auto as au, network82_rk4_run as rr, network82_rk4_refine as rf


def main():
    if len(sys.argv) != 2 or not sys.argv[1].strip():
        raise SystemExit(__doc__)
    lr = au.launch_record()
    if not lr["ping_tree_clean"]:
        raise SystemExit("ping tree not clean")
    R, Rs, net, _, _ = h.setup(au.GS[qr.GTAG], qr.ALPHA)
    saved = os.path.join(rf.DIRS["out"], f"analysis_rk4_refine_a{qr.ALPHA:g}_{qr.GTAG}_ic{qr.IC}.json")
    side = dict(us25=rr.paths("fine", rr.DIRS)[1], us12p5=rf.paths(rf.DIRS)[1])
    inputs = qr.reopen(qr.load_inputs())
    res = qr.run(inputs, R, Rs, net, saved, side, label=sys.argv[1])
    print(json.dumps({n: v["counts"] for n, v in res["variants"].items()}, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
