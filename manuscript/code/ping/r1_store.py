"""TN0486 R1 records: archives validated against independent expectations, provenance-checked retirement, pin guards,
a persistent cost ledger and a two-worker scheduler with prospective reservations and resource-breach stops.

Repairs after Kaiti's Stage-0 review (cf02001):
  - load/save compare the array schema with an expectation derived independently from the manifest (not only with the
    archive's own record) and bind declared metadata (setup, initial/filter states, pins) to expected values;
  - retirement verifies every raw path, byte count and hash recorded at archive time, restricts deletion to this
    release's scratch root, and logs intent and per-file completion;
  - admission counts processing and active elapsed time (used + running reservations + candidate + summary reserve),
    permanent output of running jobs, and only the unallocated part of running scratch reservations;
  - measured RSS/output/processing/elapsed breaches and worker exceptions stop new submissions, with accounting.
"""
import json, os, time
import numpy as np
import r1_core as rc

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS")


def enforce_threads():
    """One BLAS/Numba thread; returns the effective settings to record."""
    for v in THREAD_VARS:
        os.environ[v] = "1"
    out = {v: os.environ.get(v) for v in THREAD_VARS}
    try:
        import numba
        numba.set_num_threads(1)
        out["numba_get_num_threads"] = int(numba.get_num_threads())
    except Exception as e:                                      # recorded, not hidden
        out["numba_get_num_threads"] = repr(e)
    return out


def schema(arrays):
    return {k: dict(shape=[int(x) for x in np.shape(v)], dtype=str(np.asarray(v).dtype)) for k, v in arrays.items()}


def _check_schema(arrays_schema, expected):
    if arrays_schema != expected:
        raise ValueError(f"schema differs from the independent expectation: {arrays_schema} != {expected}")


META_REL = 1e-12                                       # numeric metadata agreement (independently recomputed floats)


def _same(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(a - b) <= META_REL * max(1.0, abs(b))
    return a == b


def _check_meta(meta, expected_meta):
    for k, v in expected_meta.items():
        if k not in meta or not _same(json.loads(json.dumps(meta[k], default=_jd)), json.loads(json.dumps(v, default=_jd))):
            raise ValueError(f"metadata {k!r} differs from the expected value")


def _jd(o):
    return o.tolist() if hasattr(o, "tolist") else str(o)


def save_archive(base, identity, arrays, expected_schema, meta, expected_meta, raw_sources=()):
    """raw_sources: scratch paths whose (path, bytes, sha256) are recorded now for later provenance-checked retirement."""
    npz, js = base + ".npz", base + ".json"
    for p in (npz, js):
        if os.path.exists(p):
            raise FileExistsError(f"refusing to overwrite {p}")
    _check_schema(schema(arrays), expected_schema)
    _check_meta(meta, expected_meta)
    for k, v in arrays.items():
        a = np.asarray(v)
        if a.dtype.kind in "fc" and not np.all(np.isfinite(a)):
            raise ValueError(f"nonfinite values in {k}")
    raws = [dict(path=os.path.realpath(p), bytes=os.path.getsize(p), sha256=rc.sha(p)) for p in raw_sources]
    os.makedirs(os.path.dirname(base), exist_ok=True)
    np.savez(npz, **arrays)
    rec = dict(identity=identity, schema=schema(arrays), npz_sha256=rc.sha(npz), npz_bytes=os.path.getsize(npz), meta=meta,
               raw_sources=raws)
    with open(js, "x") as fh:
        json.dump(rec, fh, indent=1, allow_nan=False, default=_jd)
    return rec


def load_archive(base, identity, expected_schema, expected_meta):
    npz, js = base + ".npz", base + ".json"
    rec = json.load(open(js))
    if rec["identity"] != json.loads(json.dumps(identity, default=_jd)):
        raise ValueError("archive identity differs from the requested identity")
    if rc.sha(npz) != rec["npz_sha256"]:
        raise ValueError("archive hash mismatch")
    with np.load(npz) as z:
        arrays = {k: z[k] for k in z.files}
    _check_schema(schema(arrays), expected_schema)
    if rec["schema"] != expected_schema:
        raise ValueError("recorded schema differs from the independent expectation")
    _check_meta(rec["meta"], expected_meta)
    for k, a in arrays.items():
        if a.dtype.kind in "fc" and not np.all(np.isfinite(a)):
            raise ValueError(f"nonfinite values in {k}")
    return rec, arrays


def retire(base, identity, expected_schema, expected_meta, scratch_root=rc.SCRATCH):
    """Validate the archive; verify every recorded raw source (inside scratch_root, same bytes and hash) before deleting
    anything; log intent, then each deletion."""
    rec, _ = load_archive(base, identity, expected_schema, expected_meta)
    root = os.path.realpath(scratch_root)
    for r in rec["raw_sources"]:
        p = r["path"]
        if os.path.commonpath([root, os.path.realpath(p)]) != root:
            raise ValueError(f"{p} is outside this release's scratch root")
        if not os.path.exists(p) or os.path.getsize(p) != r["bytes"] or rc.sha(p) != r["sha256"]:
            raise ValueError(f"{p} differs from its archived source record")
    path = base + "_retention.json"
    if os.path.exists(path):
        raise FileExistsError(f"refusing to overwrite {path}")
    log = dict(archive=base, identity=identity, intent=rec["raw_sources"], deleted=[], started=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    _write(path, log)
    for r in rec["raw_sources"]:
        os.remove(r["path"]); log["deleted"].append(r["path"]); _write(path, log)
    log["completed"] = time.strftime("%Y-%m-%d %H:%M:%S %Z"); _write(path, log)
    return log


def _write(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=_jd)
    os.replace(tmp, path)


def guard(manifest_pins, current_pins):
    """Refuse before any output when a source, wrapper or input pin differs from the manifest."""
    bad = sorted(k for k in set(manifest_pins) | set(current_pins) if manifest_pins.get(k) != current_pins.get(k))
    if bad:
        raise RuntimeError(f"pin mismatch before execution: {bad}")


def rss_bytes():
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if os.uname().sysname == "Darwin" else r * 1024)


def dir_bytes(root):
    tot = 0
    for d, _, fs in os.walk(root):
        for f in fs:
            try:
                tot += os.path.getsize(os.path.join(d, f))
            except OSError:
                pass
    return tot


class Ledger:
    """Persistent append-only events: job submission/completion/failure, stage intervals. Processing = sum of job walls
    (unknown cost after a worker failure is charged at its reservation); active elapsed = union of stage intervals."""

    def __init__(self, path):
        self.path = path
        self.rows = json.load(open(path))["rows"] if (path and os.path.exists(path)) else []

    def add(self, **row):
        row.setdefault("time", time.time())
        self.rows.append(row)
        if self.path:
            _write(self.path, dict(rows=self.rows))

    def processing_s(self):
        return float(sum(r.get("charged_s", 0.0) for r in self.rows if r.get("kind") in ("job_done", "job_failed")))

    def output_bytes(self):
        return float(sum(r.get("output_bytes", 0) for r in self.rows if r.get("kind") in ("job_done", "job_failed")))

    def elapsed_s(self, now=None):
        iv = [(r["t0"], r["t1"]) for r in self.rows if r.get("kind") == "stage_interval"]
        iv += [(r["t0"], now) for r in self.rows if r.get("kind") == "stage_open" and now is not None
               and not any(x.get("kind") == "stage_interval" and x.get("stage") == r.get("stage") and x["t0"] == r["t0"] for x in self.rows)]
        tot, cur = 0.0, None
        for a, b in sorted(iv):
            if cur is None or a > cur[1]:
                if cur:
                    tot += cur[1] - cur[0]
                cur = [a, b]
            else:
                cur[1] = max(cur[1], b)
        return tot + (cur[1] - cur[0] if cur else 0.0)


class Scheduler:
    """caps: processing_s, elapsed_s, summary_reserve_s, rss_bytes (per worker), output_bytes, scratch_bytes, workers (<= 2).
    A job: id, reserve dict(processing_s, elapsed_s, rss_bytes, output_bytes, scratch_bytes), optional scratch_paths.
    runner(job) returns dict(status, output_bytes, rss_bytes, scratch_bytes_used)."""

    def __init__(self, caps, ledger, clock=time.time):
        if caps["workers"] > 2:
            raise ValueError("at most two computation workers")
        self.caps, self.ledger, self.clock = dict(caps), ledger, clock
        self.failed = False; self.log = []

    def admit(self, job, running, live_scratch):
        c, r = self.caps, job["reserve"]; why = []
        now = self.clock()
        if self.failed:
            why.append("stopped after failure")
        if len(running) >= c["workers"]:
            why.append("worker limit")
        held_p = sum(x["reserve"]["processing_s"] for x in running)
        if self.ledger.processing_s() + held_p + r["processing_s"] + c["summary_reserve_s"] > c["processing_s"]:
            why.append("processing cap")
        held_e = max([x["reserve"]["elapsed_s"] - (now - x["t0"]) for x in running] + [0.0])
        if self.ledger.elapsed_s(now) + max(held_e, r["elapsed_s"]) + c["summary_reserve_s"] > c["elapsed_s"]:
            why.append("elapsed cap")
        if r["rss_bytes"] > c["rss_bytes"]:
            why.append("rss cap")
        if self.ledger.output_bytes() + sum(x["reserve"]["output_bytes"] for x in running) + r["output_bytes"] > c["output_bytes"]:
            why.append("output cap")
        unalloc = sum(max(x["reserve"]["scratch_bytes"] - sum(os.path.getsize(p) for p in x.get("scratch_paths", ()) if os.path.exists(p)), 0)
                      for x in running)
        if live_scratch + unalloc + r["scratch_bytes"] > c["scratch_bytes"]:
            why.append("scratch cap")
        return why

    def _complete(self, job, out, wall):
        c = self.caps; breach = []
        if out.get("rss_bytes", 0) > c["rss_bytes"]:
            breach.append("measured rss above cap")
        if out.get("output_bytes", 0) > job["reserve"]["output_bytes"]:
            breach.append("output above reservation")
        status = out.get("status")
        kind = "job_done" if status == "ok" and not breach else "job_failed"
        self.ledger.add(kind=kind, job=job["id"], charged_s=wall, wall_s=wall, status=status, breach=breach,
                        output_bytes=out.get("output_bytes", 0), rss_bytes=out.get("rss_bytes"), scratch_bytes_used=out.get("scratch_bytes_used"))
        if self.ledger.processing_s() > c["processing_s"] - c["summary_reserve_s"]:
            breach.append("processing above cap"); self.ledger.add(kind="breach", job=job["id"], what="processing")
        if self.ledger.elapsed_s(self.clock()) > c["elapsed_s"] - c["summary_reserve_s"]:
            breach.append("elapsed above cap"); self.ledger.add(kind="breach", job=job["id"], what="elapsed")
        if self.ledger.output_bytes() > c["output_bytes"]:
            breach.append("output above cap"); self.ledger.add(kind="breach", job=job["id"], what="output")
        if kind == "job_failed" or breach:
            self.failed = True
        self.log.append(dict(job=job["id"], admitted=True, status=status, breach=breach, wall_s=wall))

    def run(self, jobs, runner, executor=None, live_scratch=lambda: 0):
        """executor: None for in-process serial execution (tests), or a concurrent.futures executor with <= 2 workers."""
        from concurrent.futures import FIRST_COMPLETED, wait
        pending = list(jobs); running = {}
        while pending or running:
            while pending:
                job = pending[0]
                why = self.admit(job, list(running.values()), live_scratch())
                if why:
                    break
                pending.pop(0)
                rec = dict(job, t0=self.clock())
                self.ledger.add(kind="job_submitted", job=job["id"], reserve=job["reserve"])
                if executor is None:
                    t0 = self.clock()
                    try:
                        out = runner(job)
                    except Exception as e:
                        out = dict(status="exception", error=repr(e))
                    self._complete(job, out, self.clock() - t0)
                else:
                    running[executor.submit(runner, job)] = rec
            if not running:
                break
            done, _ = wait(list(running), return_when=FIRST_COMPLETED)
            for fut in done:
                job = running.pop(fut); wall = self.clock() - job["t0"]
                try:
                    out = fut.result()
                except Exception as e:                      # worker failure: unknown cost charged at reservation
                    alloc = sum(os.path.getsize(p) for p in job.get("scratch_paths", ()) if os.path.exists(p))
                    out = dict(status="exception", error=repr(e), scratch_bytes_used=alloc)
                    wall = max(wall, job["reserve"]["processing_s"])
                self._complete(job, out, wall)
        for job in pending:
            self.log.append(dict(job=job["id"], admitted=False, reasons=self.admit(job, [], live_scratch()) or ["not reached"]))
        return self.log
