"""Block identity of the lower-tonic extension of the long-record confirmation. Specification: Kaiti's
notes/2026-12-01_kaiti_low_tonic_extension/SPEC.md. Prepared, not released; nothing here starts a block.

This file is no worker and holds no numerical statement. The records of the extension are integrated by the unchanged worker
r1_tdcslong.py (SHA-256 WORKER_SHA256), which the launcher starts by its own command line, `r1_tdcslong.py record <case> <out_dir>
<scratch_root>`, with the block folder and the scratch root of the extension as arguments. A worker process reads its case from the
file, the two folders from its arguments, and never imports this module.

The worker module holds the identity of a block in six module globals that its functions read when they are called: BLOCK (the
prefix of every record identifier and the block name of every case), ROOT_DIR (the block folder), SCRATCH (the production scratch
root), FIX_DIR and FIX_SCRATCH (the fixture folders), WIT_DIR (the scratch of the in-process witnesses), and the list SPEC_NOTES
that every case names. This module imports the worker, keeps the values of the completed study in SOURCE, assigns the values of the
extension and calls the worker's own configure(), which passes them to r1_tdcs as it does for the completed study. Nothing else of
the worker is assigned: no function, no constant of the model or of the schedule, no pin. The import refuses when the worker file
is not the reviewed one.

The launcher r1_tdcslow_run.py and the witnesses r1_tdcslow_check.py import this module before any other module of the block, so
that every folder they derive from the worker module is a folder of the extension. The report r1_tdcslow_report.py imports no
simulation driver and does not import this module: it names the block and its folder itself, as the pinned report does.

    ../.venv/bin/python r1_tdcslow.py                    prints the two identities
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r1_core as rc
import r1_tdcslong as lg                                                        # frozen worker; reconfigured below by assignment, never edited

WORKER = "manuscript/code/ping/r1_tdcslong.py"; WORKER_SHA256 = "9a97f18138c5ad7e7851d6dd5b58d056e1de290965b60671ba4b0a0b74f34e4a"
SPEC = "notes/2026-12-01_kaiti_low_tonic_extension/SPEC.md"                     # the specification of the extension, named by every case of the block
BLOCK = "tdcslow"; FOLDER = "2026-12-01_klaus_low_tonic"
GLOBALS = ("BLOCK", "ROOT_DIR", "SCRATCH", "FIX_DIR", "FIX_SCRATCH", "WIT_DIR", "SPEC_NOTES")

if rc.sha(os.path.join(rc.ROOT, WORKER)) != WORKER_SHA256 or os.path.abspath(lg.__file__) != os.path.join(rc.ROOT, WORKER):
    raise RuntimeError("the worker r1_tdcslong.py is not the reviewed file: the extension runs on the unchanged worker or not at all")

if "SOURCE" not in globals():                                                   # the identity of the completed study, read from the worker before anything is assigned
    SOURCE = {k: (list(getattr(lg, k)) if k == "SPEC_NOTES" else getattr(lg, k)) for k in GLOBALS}
if SOURCE["BLOCK"] != "tdcslong":
    raise RuntimeError("the worker module was reconfigured before this import: the identity of the completed study cannot be read from it")
EXTENSION = dict(BLOCK=BLOCK, ROOT_DIR=os.path.join(rc.NOTES, FOLDER), SCRATCH=os.path.join(rc.SCRATCH, "fit_" + BLOCK), FIX_DIR=os.path.join(rc.SCRATCH, "fixture_" + BLOCK),
                 FIX_SCRATCH=os.path.join(rc.SCRATCH, "fit_" + BLOCK + "_fixture"), WIT_DIR=os.path.join(rc.SCRATCH, "witness_" + BLOCK), SPEC_NOTES=SOURCE["SPEC_NOTES"] + [SPEC])


def configure():
    """Assign the identity of the extension to the worker module and let the worker pass it on (r1_tdcslong.configure)."""
    for k, v in EXTENSION.items():
        setattr(lg, k, list(v) if k == "SPEC_NOTES" else v)
    lg.configure()


def folders(which):
    """The folders of an identity (SOURCE or EXTENSION), absolute: block folder, scratch root, fixture folder, fixture scratch, witness scratch."""
    return {k: os.path.abspath(which[k]) for k in GLOBALS if k not in ("BLOCK", "SPEC_NOTES")}


configure()


if __name__ == "__main__":
    import json
    print(json.dumps(dict(worker=WORKER, worker_sha256=WORKER_SHA256, completed_study={k: (os.path.relpath(v, rc.ROOT) if isinstance(v, str) and os.path.isabs(v) else v) for k, v in SOURCE.items()},
                          extension={k: (os.path.relpath(v, rc.ROOT) if isinstance(v, str) and os.path.isabs(v) else v) for k, v in EXTENSION.items()}), indent=1))
