"""Crosswalk from the Hansen et al. (2022) Lausanne scale033 order to the 82 ENIGMA HCP labels.

Source order (region_info_scale033.xlsx, data/lausanne in github.com/netneurolab/hansen_receptors):
83 parcels, right hemisphere first (34 Desikan-Killiany cortical, then 7 subcortical), then the left
hemisphere in the same order, then the brainstem. ENIGMA order (data/fc_enigma_hcp/funcLabels_with_sctx.csv):
L cortex (34), R cortex (34), then Laccumb ... Lthal, Raccumb ... Rthal.

    python receptor_crosswalk.py <path to region_info_scale033.xlsx>

writes receptor_crosswalk_scale033.csv (labels and indices only, no PET values) and checks that the
mapping is one-to-one over all 82 ENIGMA labels with only the brainstem left unmapped.
"""
import csv, os, re, sys, zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ENIGMA = os.path.join(HERE, "..", "data", "fc_enigma_hcp", "funcLabels_with_sctx.csv")
OUT = os.path.join(HERE, "receptor_crosswalk_scale033.csv")
SUBCORTEX = {"thalamusproper": "thal", "caudate": "caud", "putamen": "put", "pallidum": "pal",
             "accumbensarea": "accumb", "hippocampus": "hippo", "amygdala": "amyg"}


def lausanne_regions(xlsx):
    """(label, hemisphere, structure) for the 83 rows, in file order (stdlib xlsx reader)."""
    z = zipfile.ZipFile(xlsx)
    strings = re.findall(r"<t[^>]*>([^<]*)</t>", z.read("xl/sharedStrings.xml").decode())
    rows = re.findall(r"<row[^>]*>(.*?)</row>", z.read("xl/worksheets/sheet1.xml").decode())
    out = []
    for r in rows[1:]:
        cells = {c: (strings[int(v)] if 't="s"' in a else v)
                 for c, a, v in re.findall(r'<c r="([A-Z]+)\d+"([^>]*)>(?:<v>([^<]*)</v>)?', r)}
        out.append((cells["C"], cells["D"], cells["E"]))
    return out


def enigma_name(label, hemi, structure):
    if label == "brainstem":
        return None
    if structure == "cortex":
        return f"{hemi}_{label}"
    return f"{hemi}{SUBCORTEX[label]}"


def build(xlsx):
    src = lausanne_regions(xlsx)
    assert len(src) == 83, len(src)
    assert [h for _, h, _ in src[:41]] == ["R"] * 41 and [h for _, h, _ in src[41:82]] == ["L"] * 41
    assert src[82][0] == "brainstem"
    enigma = open(ENIGMA).read().strip().split(",")
    assert len(enigma) == 82 and len(set(enigma)) == 82
    pos = {name: i for i, name in enumerate(enigma)}
    rows, used = [], set()
    for j, (label, hemi, structure) in enumerate(src):
        name = enigma_name(label, hemi, structure)
        if name is None:
            continue
        i = pos[name]                                   # KeyError if a label has no ENIGMA match
        assert i not in used
        used.add(i)
        rows.append((i, name, j, label, hemi, structure))
    assert used == set(range(82)), "ENIGMA labels not covered one-to-one"
    rows.sort()
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["enigma_index", "enigma_label", "scale033_index", "scale033_label", "hemisphere", "structure"])
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    xlsx = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        HERE, "..", "..", "..", "references", "receptor_maps_hansen2022", "region_info_scale033.xlsx")
    rows = build(xlsx)
    print(f"{len(rows)} ENIGMA labels mapped one-to-one; brainstem (scale033 index 82) dropped -> {OUT}")
