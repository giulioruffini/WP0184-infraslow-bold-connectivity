"""Apply the paper's two vector regime glyphs to the frozen figure PDFs.

Run with pypdf 6 after generating cycle_mark.pdf and damped_mark.pdf from the
paper macros. Only the single-character label runs following PING or SL change.
The original data, rotations, colors, fonts and other labels stay in the PDFs.
"""
from pathlib import Path
import re

from pypdf import PdfReader, PdfWriter
from pypdf._font import Font
from pypdf.generic import (
    ArrayObject, DecodedStreamObject, DictionaryObject,
    FloatObject, NameObject, NumberObject, RectangleObject,
)


HERE = Path(__file__).resolve().parent
FIGURES = HERE.parent.parent
# Counts in plot order (limit cycle, damped), including both vertical axis labels.
SOURCES = {
    "20261203/fig1_model_and_contrast.pdf": (2, 2),
    "20261023/fig4_ping_branch_comparison.pdf": (6, 6),
    "jne/fig4_transmission_power_and_fc.pdf": (1, 1),
    "jne/fig5_bold_covariance_components.pdf": (2, 2),
    "20261023/fig6_shared_and_independent_noise.pdf": (0, 10),
    "20261023/figS2_sampling_and_readout.pdf": (1, 2),
}
FONT_NAME = NameObject("/RegimeMarks")


def numbers(*values):
    return ArrayObject([FloatObject(x) for x in values])


def add_stream(writer, data):
    stream = DecodedStreamObject()
    stream.set_data(data)
    return writer._add_object(stream)


def regime_font(writer):
    # The graphic PDFs contain one script-style mark. Their common TikZ box is
    # 1.28 * 0.66 em wide, and the zero level lies 0.58 * 0.66 - 0.27 em up.
    charprocs = DictionaryObject()
    labels = ["(limit cycle)", "(damped)"]
    for name in ("cycle", "damped"):
        mark = PdfReader(HERE / f"{name}_mark.pdf").pages[0]
        width, height = float(mark.mediabox.width), float(mark.mediabox.height)
        em = width / (1.28 * 0.66)
        baseline = (0.58 * 0.66 - 0.27) * em
        glyph = mark.get_contents()
        # A d1 Type 3 glyph inherits the plotting text's color.
        glyph.operations = [(a, op) for a, op in glyph.operations if op not in (b"g", b"G")]
        prefix = (f"{width} 0 0 {-baseline:.6f} {width} {height-baseline:.6f} d1\n"
                  f"1 0 0 1 0 {-baseline:.6f} cm\n")
        charprocs[NameObject("/" + name)] = add_stream(writer, prefix.encode() + glyph.get_data())
    unicode_map = """/CIDInit /ProcSet findresource begin 12 dict begin begincmap
/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def
/CMapName /RegimeLabels def /CMapType 2 def
1 begincodespacerange <01> <02> endcodespacerange
2 beginbfchar
""" + "\n".join(f"<{i:02x}> <{s.encode('utf-16be').hex()}>" for i, s in enumerate(labels, 1)) + """
endbfchar endcmap CMapName currentdict /CMap defineresource pop end end
"""
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type3"),
        NameObject("/FontBBox"): RectangleObject([0, -baseline, width, height-baseline]),
        NameObject("/FontMatrix"): numbers(1/em, 0, 0, 1/em, 0, 0),
        NameObject("/Resources"): DictionaryObject(), NameObject("/CharProcs"): charprocs,
        NameObject("/FirstChar"): NumberObject(1), NameObject("/LastChar"): NumberObject(2),
        NameObject("/Widths"): numbers(width, width),
        NameObject("/Encoding"): DictionaryObject({NameObject("/Differences"): ArrayObject(
            [NumberObject(1), NameObject("/cycle"), NameObject("/damped")])}),
        NameObject("/ToUnicode"): add_stream(writer, unicode_map.encode()),
    })
    return writer._add_object(font)


def text_run(arg, font):
    pieces = arg if isinstance(arg, ArrayObject) else [arg]
    chars = []
    for piece in pieces:
        if isinstance(piece, (NumberObject, FloatObject)):
            continue
        data = piece.original_bytes if hasattr(piece, "original_bytes") else bytes(piece)
        codes = data.decode(font.encoding)
        chars.extend(font.character_map.get(c, c) for c in codes)
    return "".join(chars)


def apply_marks(source, expected):
    writer = PdfWriter(clone_from=source)
    page = writer.pages[0]
    fonts = page["/Resources"]["/Font"]
    lookup = {name: Font.from_font_resource(obj.get_object()) for name, obj in fonts.items()}
    fonts[FONT_NAME] = regime_font(writer)
    content = page.get_contents()
    raw = content.get_data()
    # Matplotlib emits one Tj per line for mathtext. Preserve the original PDF
    # bytes elsewhere, including the full precision of rotated text transforms.
    text_shows = iter(re.finditer(rb"(?m)^\([^\n]*\) Tj(?=\s|$)", raw))
    edits = []
    counts = [0, 0]
    for args, op in content.operations:
        if op == b"BT":
            preceding = ""
        elif op == b"Tf":
            active_font, size = args
        elif op in (b"Tj", b"TJ"):
            slot = next(text_shows) if op == b"Tj" else None
            label = text_run(args[0], lookup[active_font])
            if preceding.endswith(("PING", "SL")) and label in ("+", "−"):
                assert slot and slot.group() == b"(" + args[0].original_bytes + b") Tj"
                index = int(label == "−")
                counts[index] += 1
                substitute = f"{FONT_NAME} {size} Tf <0{index+1}> Tj {active_font} {size} Tf"
                edits.append((slot.start(), slot.end(), substitute.encode()))
            preceding += label
    assert next(text_shows, None) is None
    if tuple(counts) != expected:
        raise ValueError(f"{source.name}: expected {expected} signed labels, found {counts}")
    for start, end, substitute in reversed(edits):
        raw = raw[:start] + substitute + raw[end:]
    content.set_data(raw)
    page.replace_contents(content.flate_encode())
    with (HERE / source.name).open("wb") as target:
        writer.write(target)
    print(f"{source.name}: {counts[0]} limit cycle, {counts[1]} damped")


if __name__ == "__main__":
    for relative, expected in SOURCES.items():
        apply_marks(FIGURES / relative, expected)
