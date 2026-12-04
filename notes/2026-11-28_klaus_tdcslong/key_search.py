"""Searches the repository for a use of the initialization identifiers of the confirmation, 1405 to 1412, outside the files that declare
them, and writes key_search.json. Read only; no simulation module is imported. Kaiti's acceptance of the benchmark asks for this
recheck before the configuration is frozen (notes/2026-11-29_kaiti_tdcslong_results/ACCEPTANCE.md).

What is searched
    names      the path of every file and folder of the working tree from the repository root, without .git and the virtual environment
               of the code; ignored and untracked files, archives and the scratch folders are included. The output of an earlier
               run of this script, key_search.json, is not searched. A name is a hit when it
               carries ic<key> (any letter case, up to three separators, no further digit). Names that carry the number as a token
               of its own are listed beside them.
    contents   every file that is text (no zero byte in its first 8192 bytes) is read whole. Every place where one of the numbers
               stands without a further digit beside it is put into one class: a part of a decimal number; inside a run of 16 or
               more hexadecimal characters (a hash); inside another word; with a key prefix (ic<key>, also seed, key, draw,
               realization, replica); or a token of its own. A number with a key prefix is a key hit. A JSON file that holds
               a token of its own or a prefixed number is parsed, with a summary kept of each object in place of the object; a
               JSON file without one cannot hold a key in a value or a field name and is not parsed. In a parsed file a
               key hit is an identifier as an integer or numeric string under a field whose name is, or contains as a word, one
               of FIELDS, at any depth below it, also inside a list or as a field name, and any string value or field name with
               a key prefix. In a CSV or TSV file a key hit is a cell equal to an identifier in a column whose header is such a
               field. In any other text file, and in a JSON file that does not parse, a token of its own is a key hit when one
               of the WORDS stands within 90 characters of it, and always in a source file. Integers equal to an identifier
               under other JSON fields are counted by field name; tokens that are no key hit are counted and, for prose files,
               listed.
    history    the paths of every object reachable from any ref (git rev-list --all --objects) for ic<key>, and the commits
               whose changes add or remove a string ic<key> (git log --all -S with the regular expression of the eight strings),
               with the files of those commits that carry a key prefix. The archives of the history, by the extensions of
               HISTORY_BINARY, enter this pass by their paths and not by their content; git would otherwise hold each of them
               in memory, up to several GB.
    launcher   key_use of r1_tdcslong_run.py, the check that `config` and `plan` apply, as the configuration file records it
               (keys[].used_elsewhere). This script does not import the launcher.

Classes of a file with a key hit, by its place
    declaration   this folder outside base/ and arm/ (the configuration, its copies in the superseded folders, the notes and the
                  evidence files that quote it), and the launcher source, which holds the tuple of the keys
    plan          base/ and arm/ of this folder, once a phase is planned: the queue, the manifest and the cases of this confirmation
    prose         a Markdown, text or LaTeX file elsewhere: reviews, plans and design notes that name the planned keys
    script        a source file under notes/ elsewhere: a review or build script; its lines are listed
    use           anything else: a record, ledger, queue, manifest, case, result, table, log or archive outside this folder, and a
                  source under manuscript/ other than the launcher
The search passes when no file is of the class use, no name outside the declarations and the plan carries ic<key>, the history
holds no path with ic<key> and no file of the class use in a commit that adds or removes it, and the launcher's own check lists no
use for any of the eight keys. Scripts and prose are listed for the reader and do not fail the search.

    cd manuscript/code/ping && ../.venv/bin/python ../../../notes/2026-11-28_klaus_tdcslong/key_search.py
"""
import collections, csv, hashlib, io, json, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); FOLDER = os.path.relpath(HERE, ROOT)
KEYS = tuple(range(1405, 1413)); ALT = "14(?:0[5-9]|1[0-2])"; GIT_RE = "ic14(0[5-9]|1[0-2])"; HISTORY_BINARY = (".npz", ".npy", ".gz", ".png", ".pdf", ".sqlite", ".zip", ".mat", ".h5", ".bin"); PREFIXES = ("ic", "ics", "seed", "seeds", "key", "keys", "draw", "draws", "realization", "replica")
ANY = re.compile(rf"(?<![0-9])({ALT})(?![0-9])")                                # one of the numbers, no digit on either side
PREF = re.compile(r"(?i)(?<![0-9a-z])(?:" + "|".join(PREFIXES) + rf")[ _=:\-]{{0,3}}({ALT})(?![0-9])")     # ic1405, IC 1405, ic=1405, seed_1405
FIELDS = ("ic", "ics", "ic_set", "key", "keys", "seed", "seeds", "realization", "realizations", "replica", "replicas", "draw", "draws", "initial_condition", "initial_conditions", "initialization", "initializations")
FIELD = re.compile(r"(?i)(?:^|_)(?:" + "|".join(FIELDS) + r")(?:$|_)")
WORDS = re.compile(r"(?i)\b(?:ic|ics|key|keys|seed|seeds|draw|draws|realization|realizations|replica|replicas|initiali[sz]ation|initiali[sz]ations|initial conditions?|initial vectors?|identifiers?)\b")
SKIP_DIRS = (".git", os.path.join("manuscript", "code", ".venv")); PROSE = (".md", ".txt", ".tex", ".rst"); SOURCE = (".py", ".sh", ".m", ".jl", ".c", ".h", ".ipynb"); TABLE = (".csv", ".tsv"); SNIFF = 8192; HEXRUN = 16
LAUNCHER = "manuscript/code/ping/r1_tdcslong_run.py"; OWN = os.path.join(FOLDER, "key_search.json")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def classify(rel):
    """The class of a file with a key hit, by its place (module docstring)."""
    rel = rel.replace(os.sep, "/")
    if rel == LAUNCHER:
        return "declaration"
    if rel == FOLDER or rel.startswith(FOLDER + "/"):
        return "plan" if rel[len(FOLDER) + 1:].split("/")[0] in ("base", "arm") else "declaration"
    if rel.lower().endswith(PROSE):
        return "prose"
    return "script" if rel.startswith("notes/") and rel.lower().endswith(SOURCE) else "use"


def occurrences(line):
    """Every place of a line where one of the numbers stands without a further digit beside it, as (class, start, end): decimal, hash,
    word:<the word>, prefixed, token."""
    out = []; pref = {m.start(1) for m in PREF.finditer(line)}; n = len(line)
    for m in ANY.finditer(line):
        a, b = m.span(1)
        if (a >= 2 and line[a - 1] == "." and line[a - 2].isdigit()) or (b + 1 < n and line[b] == "." and line[b + 1].isdigit()):
            out.append(("decimal", a, b)); continue
        i, j = a, b                                                             # the run of letters and digits that holds the number
        while i > 0 and line[i - 1].isascii() and line[i - 1].isalnum():
            i -= 1
        while j < n and line[j].isascii() and line[j].isalnum():
            j += 1
        w = line[i:j]
        out.append(("prefixed" if a in pref else "token" if w == m.group(1) else "hash" if len(w) >= HEXRUN and re.fullmatch(r"[0-9a-fA-F]+", w) else "word:" + w[:40], a, b))
    return out


class Sub:
    """What a parsed JSON subtree holds, kept instead of the subtree: its key hits, and the identifiers in it that no key field of the
    subtree encloses (free: path inside the subtree, kind, value), which an enclosing key field turns into hits."""
    __slots__ = ("hits", "free")

    def __init__(self):
        self.hits = []; self.free = []


KEYSET = frozenset(KEYS); KEYSTR = frozenset(str(k) for k in KEYS)


def _take(v, path, s):
    """The value v at path into the summary s: a summary of a deeper object, a list, or a leaf."""
    if isinstance(v, Sub):
        s.hits += [dict(h, where=f"{path}.{h['where']}" if path else h["where"]) for h in v.hits]; s.free += [((f"{path}.{p}" if path else p), kind, val) for p, kind, val in v.free]
    elif isinstance(v, list):
        for i, x in enumerate(v):                                               # a path is formed only for an element that matters: number arrays are long
            if isinstance(x, (Sub, list)) or (type(x) is int and x in KEYSET) or (type(x) is str and (x.strip() in KEYSTR or PREF.search(x))):
                _take(x, f"{path}[{i}]", s)
    elif type(v) is int and v in KEYSET:
        s.free.append((path, "integer", v))
    elif isinstance(v, str):
        if PREF.search(v):
            s.hits.append(dict(where=path, how="string with a key prefix", value=v[:120]))
        elif v.strip() in KEYSTR:
            s.free.append((path, "numeric string", v))


def _pairs(pairs):
    """The summary of one JSON object, from its fields and the summaries of its values (object_pairs_hook of the parser)."""
    s = Sub()
    for k, v in pairs:
        k = str(k); sub = Sub(); _take(v, k, sub); s.hits += sub.hits
        if PREF.search(k):
            s.hits.append(dict(where=k, how="field name"))
        if FIELD.search(k):                                                     # a key field: every identifier below it is a key hit
            s.hits += [dict(where=p, how=kind + " under a key field", value=val) for p, kind, val in sub.free]
        else:
            s.free += sub.free
        if k.strip() in KEYSTR:
            s.free.append((k, "field name", k))
    return s


def json_hits(text):
    """(hits, other) of a JSON text. hits: the places where an identifier stands as an initialization key (an integer, a numeric string or
    a field name under a field named as in FIELDS, at any depth; a string or a field name with a key prefix). other: the field names
    under which an identifier stands as an integer outside every key field. The text is parsed with a hook that keeps a summary of
    every object instead of the object, so that a large file is not held as a tree."""
    top = Sub(); _take(json.loads(text, object_pairs_hook=_pairs), "", top); other = collections.Counter()
    for p, kind, val in top.free:
        if kind == "integer":
            last = p.split(".")[-1]; other[last.split("[")[0] + ("[]" if "[" in last else "")] += 1
    return top.hits, other


def table_hits(text, delimiter):
    """Cells equal to an identifier in a column whose header is a key field."""
    try:
        rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    except csv.Error:
        return []
    if not rows:
        return []
    cols = [i for i, h in enumerate(rows[0]) if FIELD.search(h.strip())]
    return [dict(row=n, column=rows[0][i], value=r[i]) for n, r in enumerate(rows[1:], 2) for i in cols if i < len(r) and r[i].strip() in map(str, KEYS)]


def scan():
    names = []; token_names = []; files = dict(walked=0, folders=0, text=0, binary=0, unreadable=0, own_output_not_searched=0, json_parsed=0, json_not_parsed=0, json_without_a_token_or_prefixed_number=0, tables_parsed=0, bytes_of_text_read=0, largest_text_file_bytes=0, with_one_of_the_numbers=0); content = {}; other_fields = collections.Counter()
    occ = collections.Counter(); words = collections.Counter(); token_only = {}; near = lambda line, a, b: line[max(0, a - 90):b + 90].strip()
    for dp, dn, fn in os.walk(ROOT):
        rel_d = os.path.relpath(dp, ROOT); dn[:] = sorted(d for d in dn if os.path.normpath(os.path.join(rel_d, d)) not in SKIP_DIRS); files["folders"] += 1
        for name in sorted(dn) + sorted(fn):
            rel = os.path.normpath(os.path.join(rel_d, name)); kinds = [k for k, _, _ in occurrences(name)]
            if "prefixed" in kinds:
                names.append(rel)
            elif "token" in kinds:
                token_names.append(rel)
        for name in sorted(fn):
            p = os.path.join(dp, name); rel = os.path.normpath(os.path.join(rel_d, name)); files["walked"] += 1; low = name.lower()
            if rel == OWN:                                                      # the output of an earlier run of this script is not searched
                files["own_output_not_searched"] += 1; continue
            try:
                with open(p, "rb") as fh:
                    head = fh.read(SNIFF)
                    if b"\0" in head:
                        files["binary"] += 1; continue
                    data = head + fh.read()
            except OSError:
                files["unreadable"] += 1; continue
            files["text"] += 1; files["bytes_of_text_read"] += len(data); files["largest_text_file_bytes"] = max(files["largest_text_file_bytes"], len(data)); text = data.decode("utf-8", errors="replace"); del data
            structured = []; n_struct = 0; parsed = False; pre = []; raw = []                       # raw: (row, a key word stands nearby) of every token of its own
            if ANY.search(text):
                files["with_one_of_the_numbers"] += 1
                for n, line in enumerate(io.StringIO(text), 1):
                    if not ANY.search(line):
                        continue
                    for kind, a, b in occurrences(line):
                        occ[kind.split(":")[0]] += 1
                        if kind.startswith("word:"):
                            words[kind[5:]] += 1
                        elif kind == "prefixed":
                            pre.append(dict(line=n, text=near(line, a, b)))
                        elif kind == "token":
                            raw.append((dict(line=n, text=near(line, a, b)), bool(low.endswith(SOURCE) or WORDS.search(line[max(0, a - 90):b + 90]))))
            if low.endswith(".json"):                                           # an identifier in a JSON value or field name is a token or a prefixed number of the text: a file without one holds no key and is not parsed
                if pre or raw:
                    try:
                        h, c = json_hits(text); structured = h[:40]; n_struct = len(h); other_fields.update(c); files["json_parsed"] += 1; parsed = True
                    except (ValueError, RecursionError):
                        files["json_not_parsed"] += 1
                else:
                    files["json_without_a_token_or_prefixed_number"] += 1
            elif low.endswith(TABLE):
                h = table_hits(text, "\t" if low.endswith(".tsv") else ","); structured = h[:40]; n_struct = len(h); files["tables_parsed"] += 1; parsed = True
            key = [r for r, w in raw if w and not parsed]; tok = [r for r, w in raw if parsed or not w]      # in a parsed JSON file or table the structure decides; elsewhere a key word nearby, or a source file
            hit = bool(n_struct or pre or key)
            if hit or tok:
                rec = dict(structured_hits=n_struct, structured=structured, prefixed_lines_total=len(pre), prefixed_lines=pre[:12], token_lines_with_a_key_word_total=len(key), token_lines_with_a_key_word=key[:12], token_lines_total=len(tok), token_lines=tok[:8])
                (content if hit else token_only)[rel] = rec
    return names, token_names, files, content, other_fields, occ, words, token_only


def git(*a):
    return subprocess.run(["git"] + list(a), cwd=ROOT, capture_output=True, check=True)


def history():
    """Paths of every object reachable from any ref that carry ic<key>; and the commits whose changes add or remove a string ic<key> (one
    pass of git log --all with the regular expression of the eight strings), with the files of each such commit whose content at
    that commit carries a key prefix."""
    objs = git("rev-list", "--all", "--objects").stdout.decode().splitlines(); paths = sorted({l.split(" ", 1)[1] for l in objs if " " in l and any(k == "prefixed" for k, _, _ in occurrences(l.split(" ", 1)[1]))}); files = {}
    commits = git("log", "--all", "--format=%h %ad %s", "--date=short", "--pickaxe-regex", "-S" + GIT_RE, "--", ".", *[f":(exclude)*{e}" for e in HISTORY_BINARY]).stdout.decode().splitlines()
    for c in sorted({l.split()[0] for l in commits}):
        hit = []
        for f in git("show", "--format=", "--name-only", c).stdout.decode().split("\n"):
            if f:
                b = subprocess.run(["git", "show", f"{c}:{f}"], cwd=ROOT, capture_output=True)
                if b.returncode == 0 and b"\0" not in b.stdout[:SNIFF] and PREF.search(b.stdout.decode("utf-8", errors="replace")):
                    hit.append(f)
        files[c] = hit
    return dict(refs=git("for-each-ref", "--format=%(refname)").stdout.decode().split(), commits_reachable=int(git("rev-list", "--all", "--count").stdout), objects=len(objs), paths_with_ic_key=paths, commits_that_add_or_remove_ic_key=commits,
                files_with_a_key_prefix_in_those_commits=files, files_of_the_class_use=sorted({f for fs in files.values() for f in fs if classify(f) == "use"}))


if __name__ == "__main__":
    t0 = time.time(); names, token_names, files, content, other_fields, occ, words, token_only = scan(); hist = history(); cfg_p = os.path.join(HERE, "confirmation_config.json"); cfg = json.load(open(cfg_p)); by_class = collections.defaultdict(list)
    for rel in sorted(set(names) | set(content)):
        by_class[classify(rel)].append(rel)
    brief = lambda rel: {k: v for k, v in (content.get(rel) or {}).items() if k in ("structured_hits", "prefixed_lines_total", "token_lines_with_a_key_word_total", "token_lines_total")}
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), keys=list(KEYS), git_head=git("rev-parse", "HEAD").stdout.decode().strip(), script_sha256=sha(os.path.abspath(__file__)),
               patterns=dict(number=ANY.pattern, key_prefix=PREF.pattern, history_extended_regular_expression=GIT_RE, history_extensions_searched_by_path_only=list(HISTORY_BINARY), key_fields=list(FIELDS), key_words_beside_a_token=WORDS.pattern, hash_run_characters=HEXRUN), excluded_folders=list(SKIP_DIRS), files=files,
               occurrences_by_class=dict(occ.most_common()), words_that_contain_a_number=dict(words.most_common(40)), integers_equal_to_an_identifier_under_other_json_fields=dict(other_fields.most_common()),
               names=dict(with_ic_key=names, with_the_number_as_a_token=token_names), files_with_a_key_hit=len(content), files_by_class={k: len(v) for k, v in sorted(by_class.items())},
               declaration={rel: brief(rel) for rel in by_class["declaration"]}, plan={rel: brief(rel) for rel in by_class["plan"]}, prose={rel: content.get(rel) for rel in by_class["prose"]}, script={rel: content.get(rel) for rel in by_class["script"]},
               use=[dict(file=rel, in_name=rel in names, content=content.get(rel)) for rel in by_class["use"]],
               tokens_without_a_key_word=dict(files=len(token_only), lines=sum(v["token_lines_total"] for v in token_only.values()), prose={rel: v["token_lines"] for rel, v in sorted(token_only.items()) if rel.lower().endswith(PROSE)},
                                              other_files=sorted(rel for rel in token_only if not rel.lower().endswith(PROSE))),
               history=hist, launcher=dict(configuration=os.path.relpath(cfg_p, ROOT), configuration_sha256=sha(cfg_p), used_elsewhere={str(k["key"]): k["used_elsewhere"] for k in cfg["keys"]},
                                           rule="key_use of r1_tdcslong_run.py: file names under notes/ and under the scratch root with ic<key>, and frozen sources of the code folder that name the number, outside the folders of this block"))
    out["uses"] = len(by_class["use"]); out["names_outside_the_declarations_and_the_plan"] = sorted(n for n in names if classify(n) not in ("declaration", "plan"))
    out["pass_"] = bool(out["uses"] == 0 and not out["names_outside_the_declarations_and_the_plan"] and not hist["paths_with_ic_key"] and not hist["files_of_the_class_use"] and not any(out["launcher"]["used_elsewhere"].values())
                        and sorted(int(k) for k in out["launcher"]["used_elsewhere"]) == list(KEYS))
    out["wall_s"] = time.time() - t0; json.dump(out, open(os.path.join(HERE, "key_search.json"), "w"), indent=1)
    print(json.dumps(dict(files=files, occurrences_by_class=out["occurrences_by_class"], names_with_ic_key=len(names), names_with_the_number_as_a_token=len(token_names), files_by_class=out["files_by_class"], uses=out["uses"],
                          scripts=sorted(out["script"]), prose=sorted(out["prose"]), history_paths=len(hist["paths_with_ic_key"]), history_commits=len(hist["commits_that_add_or_remove_ic_key"]),
                          history_files_of_the_class_use=hist["files_of_the_class_use"], launcher_used_elsewhere=out["launcher"]["used_elsewhere"], wall_s=round(out["wall_s"], 1), pass_=out["pass_"]), indent=1))
    sys.exit(0 if out["pass_"] else 1)
