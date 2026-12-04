"""Analysis-only wrapper for the G-first calibration summary (Kaiti, 6d1bb43): network82_calib.summarize treats every
archive load exception as missing. Here only a genuinely absent or failed/unlaunched new record may be incomplete; any
hash, identity, pin, schema or state failure of a reused record or of a completed new record aborts with an integrity
failure, and no nomination is issued. Imports network82_calib unchanged (its pinned source is not edited while the
released batch runs).

    ../.venv/bin/python network82_calib_summary.py fixtures <record.json>   # ledger fixtures, no neural work
    ../.venv/bin/python network82_calib_summary.py final                     # ledger-reconciled final summary
    ../.venv/bin/python network82_calib_summary.py [out.json]                # strict preview (no ledger)
"""
import json, os, sys, time
import numpy as np
import network82_calib as c
from network82_calib import ov, ck, sha


class IntegrityFailure(RuntimeError):
    pass


def record_state(g, b, ic, dirs=c.DIRS):
    """'reused', 'complete', 'failed' (failed sidecar), or 'absent' (no sidecar, no archive)."""
    if g in c.GFACS_REUSED:
        return "reused"
    side = c.sidecar_path(g, b, ic, dirs); npz, js, _ = c.archive_paths(g, b, ic, dirs)
    if os.path.exists(npz) or os.path.exists(js):
        return "complete"
    if os.path.exists(side):
        return "failed" if json.load(open(side)).get("status") == "failed" else "complete_unarchived"
    return "absent"


def load_strict(g, b, ic, dirs=c.DIRS, expect=None):
    """expect: ledger state ('reused' or 'ok'); with expect='ok', missing or invalid files are an integrity failure."""
    st = record_state(g, b, ic, dirs)
    if expect == "ok" and st != "complete":
        raise IntegrityFailure(f"{ov.cond_tag(g, b)} IC {ic}: ledger says ok but files are {st}")
    try:
        if st == "reused":
            A, man = ov.load_archive(g, b, c.LEVEL, ic)
            if expect:
                return A, man, c.fc_from_archive_overnight(A, man["summaries"]), "reused overnight (W1+W2 normalization)"
            return st, A, man, c.fc_from_archive_overnight(A, man["summaries"]), "reused overnight (W1+W2 normalization)"
        if st == "complete":
            A, man = c.load_archive(g, b, ic, dirs)
            if expect:
                return A, man, c.fc_from_archive(A, man["summaries"]), "new (W1 normalization)"
            return st, A, man, c.fc_from_archive(A, man["summaries"]), "new (W1 normalization)"
    except Exception as e:
        raise IntegrityFailure(f"{ov.cond_tag(g, b)} IC {ic} ({st}): {e!r}") from e
    if st == "complete_unarchived":
        raise IntegrityFailure(f"{ov.cond_tag(g, b)} IC {ic}: complete sidecar without archive")
    return st, None, None, None, None


def summarize_strict(dirs=c.DIRS, out_path=os.path.join(c.NOTES, "calib_summary.json")):
    if os.path.exists(out_path):
        raise SystemExit("refusing to overwrite the summary")
    t0 = time.time(); z = c.load_target()
    _, _, net, _, _, _ = ov.setup(1.0, 0.0); scv = np.asarray(net["W"])[np.triu_indices(82, 1)]
    conds, table, states = {}, {}, {}
    for g in c.GFACS_REUSED + c.GFACS_NEW:
        for b in c.BFACS:
            per_ic, desc = {}, {}
            for ic in c.ICS:
                st, A, man, fcres, kind = load_strict(g, b, ic, dirs)
                states[f"{ov.cond_tag(g, b)}_ic{ic}"] = st
                if A is None:
                    per_ic[ic] = dict(edges=None, eligible=False); desc[ic] = dict(state=st); continue
                e, P, el = fcres
                per_ic[ic] = dict(edges=e, eligible=el["eligible"])
                d = c._desc(e, P, man["summaries"], scv, kind); d["eligibility"] = el; d["state"] = st
                if np.all(np.isfinite(e)):
                    zt, ncap = c.target_transform(e); d["score"] = c.score(zt, z); d["capped_entries"] = ncap
                desc[ic] = d
            ens = c.ensemble(per_ic, z); conds[(g, b)] = ens
            table[ov.cond_tag(g, b)] = dict(G_over_Gstar=g, beta_over_beta_H=b, per_ic=desc, ensemble=ens)
    out = dict(target=dict(path=os.path.relpath(c.TARGET, c.HERE), sha256=sha(c.TARGET), n_edges=int(z.size), **c.baselines(z)), conditions=table,
               record_states=states, nomination=c.nominate(conds),
               scope="exploratory single-step (0.5 ms) search; E_step UNASSESSED; preliminary nomination only; not a calibrated coupling",
               integrity="strict: reused and completed records must load; only absent or failed new records may be incomplete",
               source=dict(wrapper=sha(os.path.abspath(__file__)), calib=sha(os.path.join(c.HERE, "network82_calib.py"))), summary_s=time.time() - t0)
    json.dump(ck._clean(out), open(out_path, "w"), indent=1, allow_nan=False)
    import subprocess
    plot = os.path.join(c.HERE, "plot_calib_summary.py")
    r = subprocess.run(["python3", plot, out_path, out_path.replace(".json", ".png")], capture_output=True, text=True)
    if r.returncode:
        print("plot not produced:", r.stderr[-300:])
    return out



# ------------------------------------------------------------------ ledger reconciliation (Kaiti b8faf6f)
LOGP = os.path.join(c.NOTES, "calib_batch_log.json")


def reconcile(ledger, order=None):
    """Ledger as authority. Returns {triple: dict(state, status, reason)} for the 18 declared triples, with state in
    ('ok', 'failed', 'unsubmitted'). Raises IntegrityFailure for a partial ledger, wrong order, duplicate/unknown/missing
    completions or a suffix that disagrees with not_submitted. pl.run_queue logs worker exceptions with level=G, ic=beta
    (no IC); such an event is attributed only if exactly one submitted triple of that (G, beta) lacks a completion."""
    order = [tuple(o) for o in (order or c.campaign_order())]
    if len(set(order)) != len(order):
        raise IntegrityFailure("declared order has duplicates")
    launch_order = [tuple(o) for o in ledger.get("launch", {}).get("order", [])]
    if launch_order != order:
        raise IntegrityFailure("launch order differs from the declared 18-triple order")
    log = ledger.get("log", []); q = ledger.get("queue")
    fin = [e for e in log if e.get("event") == "finished"]
    if q is None or len(fin) != 1:
        raise IntegrityFailure("partial ledger: no single final queue/finished record; no final nomination")
    subs = [e for e in log if e.get("event") == "submitted"]
    n = len(subs)
    if n != q["totals"]["submitted"]:
        raise IntegrityFailure("submitted events disagree with the queue totals")
    submitted, suffix = order[:n], order[n:]
    if [list(s_["job"]) for s_ in subs] != [list(t[:2]) for t in submitted]:
        raise IntegrityFailure("submitted (G, beta) sequence differs from the declared order prefix")
    if [list(x) for x in q["not_submitted"]] != [list(t[:2]) for t in suffix] or [list(x) for x in fin[0]["not_submitted"]] != [list(t[:2]) for t in suffix]:
        raise IntegrityFailure("unsubmitted suffix disagrees with not_submitted")
    out = {t: dict(state="unsubmitted") for t in suffix}
    done = [e for e in log if e.get("event") == "job finished"]
    pending = list(done); exc = []
    for e in pending:
        if e.get("status") == "worker_exception" and "cond" not in e:
            exc.append(e); continue
        t = next((s for s in submitted if ov.cond_tag(s[0], s[1]) == e.get("cond") and s[2] == e.get("ic")), None)
        if t is None:
            raise IntegrityFailure(f"unknown completion {e.get('cond')} IC {e.get('ic')}")
        if t in out:
            raise IntegrityFailure(f"duplicate completion {e.get('cond')} IC {e.get('ic')}")
        out[t] = dict(state="ok" if e["status"] == "ok" else "failed", status=e["status"], reason=e.get("error") or e.get("failures") or e["status"])
    for e in exc:
        cand = [s for s in submitted if s not in out and (s[0], s[1]) == (e.get("level"), e.get("ic"))]
        if len(cand) != 1:
            raise IntegrityFailure("unattributable worker exception")
        out[cand[0]] = dict(state="failed", status="worker_exception", reason=e.get("error"))
    missing = [s for s in submitted if s not in out]
    if missing:
        raise IntegrityFailure(f"submitted without completion: {missing}")
    if len(done) != n:
        raise IntegrityFailure("completion count differs from submissions")
    return out


def summarize_final(dirs=c.DIRS, out_path=os.path.join(c.NOTES, "calib_summary.json"), logp=None, loader=None, check_pins=True):
    """Final summary with the ledger as authority; nominations only from a complete, reconciled ledger."""
    if os.path.exists(out_path):
        raise SystemExit("refusing to overwrite the summary")
    logp = logp or os.path.join(dirs["out"], "calib_batch_log.json")
    t0 = time.time(); ledger = json.load(open(logp)); launch = ledger["launch"]
    rec = reconcile(ledger)
    if check_pins:
        c.check_pins(launch)
        now = c.reused_inputs()
        if now != launch.get("reused_inputs"):
            raise IntegrityFailure("reused archive hashes differ from the launch record")
    loader = loader or (lambda g, b, ic, st: load_strict(g, b, ic, dirs, expect=st))
    z = c.load_target()
    _, _, net, _, _, _ = ov.setup(1.0, 0.0); scv = np.asarray(net["W"])[np.triu_indices(82, 1)]
    conds, table, states = {}, {}, {}
    for g in c.GFACS_REUSED + c.GFACS_NEW:
        for b in c.BFACS:
            per_ic, desc = {}, {}
            for ic in c.ICS:
                lr = dict(state="reused") if g in c.GFACS_REUSED else rec[(g, b, ic)]
                states[f"{ov.cond_tag(g, b)}_ic{ic}"] = lr
                if lr["state"] in ("failed", "unsubmitted"):
                    per_ic[ic] = dict(edges=None, eligible=False); desc[ic] = dict(ledger=lr); continue
                A, man, fcres, kind = loader(g, b, ic, lr["state"])
                e, P, el = fcres
                per_ic[ic] = dict(edges=e, eligible=el["eligible"])
                d = c._desc(e, P, man["summaries"], scv, kind); d["eligibility"] = el; d["ledger"] = lr
                if np.all(np.isfinite(e)):
                    zt, ncap = c.target_transform(e); d["score"] = c.score(zt, z); d["capped_entries"] = ncap
                desc[ic] = d
            ens = c.ensemble(per_ic, z); conds[(g, b)] = ens
            table[ov.cond_tag(g, b)] = dict(G_over_Gstar=g, beta_over_beta_H=b, per_ic=desc, ensemble=ens)
    if check_pins:
        c.check_pins(launch)
    out = dict(target=dict(path=os.path.relpath(c.TARGET, c.HERE), sha256=sha(c.TARGET), n_edges=int(z.size), **c.baselines(z)), conditions=table,
               record_states=states, nomination=c.nominate(conds),
               scope="exploratory single-step (0.5 ms) search; E_step UNASSESSED; preliminary nomination only; not a calibrated coupling",
               integrity="ledger-reconciled; reused and ok records validated; pins rechecked after the summary",
               binding=dict(ledger_sha256=sha(logp), wrapper_sha256=sha(os.path.abspath(__file__)), calib_sha256=sha(os.path.join(c.HERE, "network82_calib.py")),
                            launch_git_head=launch.get("git_head"), reused_inputs=launch.get("reused_inputs")),
               summary_s=time.time() - t0)
    json.dump(ck._clean(out), open(out_path, "w"), indent=1, allow_nan=False)
    import subprocess
    r = subprocess.run(["python3", os.path.join(c.HERE, "plot_calib_summary.py"), out_path, out_path.replace(".json", ".png")], capture_output=True, text=True)
    out["plot"] = "ok" if r.returncode == 0 else f"render failed: {r.stderr[-300:]}"
    return out


def ledger_fixtures(record_path):
    """Synthetic ledger fixtures (no neural integration, no extraction). Writes the first outcome."""
    import tempfile, copy
    if os.path.exists(record_path):
        raise SystemExit("refusing to overwrite")
    order = c.campaign_order(); res = {}
    def ledger(n_sub, completions, finished=True):
        lg = [dict(event="launched")] + [dict(event="submitted", job=[o[0], o[1]]) for o in order[:n_sub]] + completions
        L = dict(launch=dict(order=[list(o) for o in order]), log=lg)
        if finished:
            ns = [[o[0], o[1]] for o in order[n_sub:]]
            L["log"].append(dict(event="finished", not_submitted=ns)); L["queue"] = dict(totals=dict(submitted=n_sub), not_submitted=ns)
        return L
    ok = lambda o, st="ok": dict(event="job finished", cond=ov.cond_tag(o[0], o[1]), ic=o[2], status=st)
    def outcome(fn, want):
        try:
            r = fn(); got = "pass" if want == "pass" else "NO ABORT"
            return dict(expected=want, got=got, ok=want == "pass", detail=str(r)[:200])
        except IntegrityFailure as e:
            return dict(expected=want, got="abort", ok=want == "abort", detail=str(e)[:200])
    full = ledger(18, [ok(o) for o in order])
    res["normal_success"] = outcome(lambda: reconcile(full), "pass")
    res["partial_ledger"] = outcome(lambda: reconcile(ledger(4, [ok(o) for o in order[:2]], finished=False)), "abort")
    dup = ledger(18, [ok(o) for o in order] + [ok(order[3])])
    res["duplicate_completion"] = outcome(lambda: reconcile(dup), "abort")
    unk = ledger(18, [ok(o) for o in order[:17]] + [dict(event="job finished", cond="G7_b0", ic=402, status="ok")])
    res["unknown_completion"] = outcome(lambda: reconcile(unk), "abort")
    bad = ledger(6, [ok(o) for o in order[:5]] + [ok(order[5], "extraction_failed")]); bad["queue"]["not_submitted"] = bad["queue"]["not_submitted"][1:]
    res["wrong_suffix"] = outcome(lambda: reconcile(bad), "abort")
    stop = ledger(6, [ok(o) for o in order[:5]] + [ok(order[5], "normalization_failure")])
    r_ = reconcile(stop)
    res["normalization_failure_reconciles"] = dict(ok=r_[order[5]]["state"] == "failed" and r_[order[6]]["state"] == "unsubmitted" and r_[order[0]]["state"] == "ok",
                                                   states={str(k): v["state"] for k, v in list(r_.items())[:7]})
    # normalization failure with a complete integration sidecar and no archive: summary keeps it failed (no load), condition not nominable
    d = tempfile.mkdtemp(); dirs = dict(out=d, archive=os.path.join(d, "a"), scratch=os.path.join(d, "s")); os.makedirs(dirs["archive"])
    json.dump(dict(status="complete"), open(c.sidecar_path(*order[5], dirs), "w"))
    json.dump(stop, open(os.path.join(d, "calib_batch_log.json"), "w"))
    calls = []
    def stub(g, b, ic, st):
        calls.append((g, b, ic, st))
        if g in c.GFACS_REUSED:
            raise IntegrityFailure("stub: reused not loaded in fixture")
        raise IntegrityFailure("stub")
    def stub_ok(g, b, ic, st):
        calls.append((g, b, ic, st)); e = np.tanh(c.load_target()) * 0.5
        S = dict(phases=dict(PING=dict(W1={})), rows={})
        return dict(), dict(summaries=S), (e, np.ones(82), dict(eligible=True)), "stub"
    try:
        o = summarize_final(dirs, os.path.join(d, "s.json"), loader=stub_ok, check_pins=False)
        res["failed_job_sidecar_without_archive"] = dict(ok=o["nomination"][f"b{order[5][1]:g}"] is None or o["conditions"][ov.cond_tag(*order[5][:2])]["ensemble"]["nominable"] is False,
                                                          loaded_failed=any(t[:3] == order[5] for t in calls), nomination=o["nomination"])
        res["failed_job_sidecar_without_archive"]["ok"] &= not res["failed_job_sidecar_without_archive"]["loaded_failed"]
    except Exception as e:
        res["failed_job_sidecar_without_archive"] = dict(ok=False, error=repr(e))
    # ok event whose files are all missing must abort (real loader on an empty directory)
    d2 = tempfile.mkdtemp(); dirs2 = dict(out=d2, archive=os.path.join(d2, "a"), scratch=os.path.join(d2, "s")); os.makedirs(dirs2["archive"])
    json.dump(full, open(os.path.join(d2, "calib_batch_log.json"), "w"))
    def real_new_only(g, b, ic, st):
        if g in c.GFACS_REUSED:
            e = np.tanh(c.load_target()) * 0.5
            return dict(), dict(summaries=dict(phases=dict(PING=dict(W1={})), rows={})), (e, np.ones(82), dict(eligible=True)), "stub"
        return load_strict(g, b, ic, dirs2, expect=st)
    res["ok_event_files_missing"] = outcome(lambda: summarize_final(dirs2, os.path.join(d2, "s.json"), loader=real_new_only, check_pins=False), "abort")
    out = dict(fixtures=res, overall="pass" if all(v["ok"] for v in res.values()) else "fail", wrapper_sha256=sha(os.path.abspath(__file__)),
               t=time.strftime("%Y-%m-%d %H:%M:%S %Z"), neural_integration=False)
    json.dump(ck._clean(out), open(record_path, "w"), indent=1, default=str)
    return out

if __name__ == "__main__":
    if sys.argv[1:2] == ["fixtures"]:
        print(json.dumps(ledger_fixtures(sys.argv[2]), indent=1, default=str))
    elif sys.argv[1:2] == ["final"]:
        o = summarize_final()
        print(json.dumps(dict(nomination=o["nomination"], plot=o["plot"]), indent=1, default=str))
    else:
        o = summarize_strict(*([] if len(sys.argv) < 2 else [c.DIRS, sys.argv[1]]))
        print(json.dumps(dict(nomination=o["nomination"], states=o["record_states"]), indent=1))
