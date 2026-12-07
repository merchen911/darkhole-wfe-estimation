"""Final pass on every manuscript figure before it is written: one typeface and sentence-case labels.

Scientific Reports, figure guidelines (paper/reference/scirep_submission_guidelines_2026-11-16.txt):
    "Use a clear, sans-serif typeface (for example, Helvetica) for figure lettering. Use the same
     typeface in the same font size for all figures in your paper."
    "Lettering in figures should be in lower-case type, with only the first letter of each label
     capitalised."
    "Figures divided into parts should be labelled with a lower-case, bold letter (a, b, c …)."
Liberation Sans is used, the metric twin of Arial/Helvetica (package fonts-liberation, in
/usr/share/fonts/truetype/liberation; UL_FONT_DIR points elsewhere).

Use: `import figtext; figtext.install()` once, before any figure is drawn. From then on every
`savefig` first calls `finalize(fig)`, which
  * sets Liberation Sans on every text artist and in mathtext;
  * capitalises the first letter of each label (axis labels, panel titles, legend entries and
    titles, annotations, colour-bar labels). It leaves alone: tick labels; panel letters (one
    lower-case letter); labels that start with mathtext, a digit or a symbol; units and function
    names (nm, log, …); and a single-letter variable such as "m = 3" or "k".
"""
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]          # the repository root (README.md, "Layout")
_sys.path[:0] = [str(_ROOT / _d) for _d in ('linear', 'analysis', 'figures')] + [str(_ROOT)]   # code folders importable by name
import os
import re
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager as fm
from matplotlib.axis import Axis
from matplotlib.figure import Figure
from matplotlib.text import Text

FAMILY = "Liberation Sans"
FONT_DIR = Path(os.environ.get("UL_FONT_DIR", "/usr/share/fonts/truetype/liberation"))
SHOWN_PT = 8.0     # every text, as it appears in the manuscript; one size for all text, panel letters included (guideline: "the same typeface in
                   # the same font size for all figures"; letters "in the same type size as used elsewhere")
KEEP_LOWER = {"nm", "mm", "ms", "log", "ln", "exp", "sin", "cos", "tan", "e.g", "i.e", "vs"}


def register():
    for f in sorted(FONT_DIR.glob("LiberationSans-*.ttf")):
        fm.fontManager.addfont(str(f))
    found = fm.findfont(fm.FontProperties(family=FAMILY), fallback_to_default=False)
    if "LiberationSans" not in Path(found).name:
        raise SystemExit(f"figtext.py: {FAMILY} not found (got {found})")


def apply_rc():
    mpl.rcParams.update({
        "pdf.fonttype": 42,                     # TrueType in the PDFs: text stays text and the font is embedded
        "font.family": "sans-serif", "font.sans-serif": [FAMILY, "DejaVu Sans"],
        "mathtext.fontset": "custom", "mathtext.rm": FAMILY, "mathtext.sf": FAMILY,
        "mathtext.it": f"{FAMILY}:italic", "mathtext.bf": f"{FAMILY}:bold", "mathtext.cal": f"{FAMILY}:italic",
        "mathtext.fallback": "stixsans",
    })


def _cap_first(s: str) -> str:
    """Capitalise the first letter of one label line (see the module docstring for what is left alone)."""
    m = re.match(r"^(\s*\$\\mathbf\{[a-z]\}\$\s*)(.*)$", s, re.S)     # "$\mathbf{a}$   title"
    if m:
        return m.group(1) + _cap_first(m.group(2))
    lead = len(s) - len(s.lstrip(" \t←→↑↓"))                       # "← brighter than assumed"
    body = s[lead:]
    if not body or not ("a" <= body[0] <= "z"):                       # mathtext, digit, symbol, capital
        return s
    word = re.match(r"[A-Za-z.]+", body).group(0).rstrip(".")
    if word.lower() in KEEP_LOWER:
        return s
    if len(word) == 1 and (len(body) == 1 or not body[1].isalpha()):  # panel letter or a variable
        return s
    return s[:lead] + body[0].upper() + body[1:]


def sentence_case(s: str) -> str:
    """First line always; a later line only when it starts a new label, i.e. the line above ends with
    a number, '%' or mathtext ('peak/median = 483' / 'cyan: scoring mask'), not with a word or a comma
    ('Secondary dataset, 10–40 nm,' / 'amplitude unknown')."""
    lines = s.split("\n")
    out = [_cap_first(lines[0])]
    for prev, line in zip(lines, lines[1:]):
        out.append(_cap_first(line) if re.search(r"[0-9%$]\s*$", prev) else line)
    return "\n".join(out)


def finalize(fig: Figure) -> None:
    apply_rc()
    ticks = set()
    for axis in fig.findobj(Axis):
        ticks.update(axis.get_ticklabels(which="both"))
        ticks.add(axis.get_offset_text())
    w, h = fig.get_size_inches()
    drawn_pt = getattr(fig, "_figtext_drawn_pt", None) or SHOWN_PT / min(DISPLAY_W_IN / w, DISPLAY_H_IN / h)
    for t in fig.findobj(Text):
        t.set_fontfamily([FAMILY, "DejaVu Sans"])   # DejaVu Sans only for glyphs Liberation Sans lacks (e.g. ‖, ⟨ ⟩)
        t.set_fontsize(drawn_pt)
        if t in ticks:
            continue
        s = t.get_text()
        new = sentence_case(s) if s else s
        if new != s:
            t.set_text(new)


# ---- legibility audit -------------------------------------------------------------------------
# The manuscript places every figure at \linewidth of sn-jnl (single column: 31pc = 131.2 mm) and at
# most 0.8\textheight (0.8 x 194.25 mm). A text of size s points drawn in a figure of width W is shown
# at s * min(131.2 mm / W, 155.4 mm / H) points. Every save appends one line to AUDIT.
DISPLAY_W_IN = 31 * 12 / 72.27          # 31pc in inches (TeX points)
DISPLAY_H_IN = 0.8 * 194.25 / 25.4
AUDIT = Path(__file__).resolve().parents[1] / "results" / "figure_text_audit.jsonl"


def audit(fig, fname):
    """Shown size = drawn size x the scale at which LaTeX places the saved PNG (its real, cropped size)."""
    import json
    from PIL import Image
    with Image.open(fname) as im:
        wpx, hpx = im.size
        dpi = (im.info.get("dpi") or (fig.dpi, fig.dpi))[0]
    w, h = wpx / dpi, hpx / dpi
    scale = min(DISPLAY_W_IN / w, DISPLAY_H_IN / h)
    sizes = sorted({round(float(t.get_fontsize()), 2) for t in fig.findobj(Text) if t.get_text().strip() and t.get_visible()})
    rec = {"file": Path(str(fname)).name, "png_mm": [round(w * 25.4, 1), round(h * 25.4, 1)],
           "display_scale": round(scale, 3), "drawn_pt": sizes,
           "shown_pt": sorted({round(x * scale, 2) for x in sizes})}
    with open(AUDIT, "a") as f:
        f.write(json.dumps(rec) + "\n")


_orig_savefig = Figure.savefig


def _png_scale(fname, fig):
    from PIL import Image
    with Image.open(fname) as im:
        wpx, hpx = im.size
        dpi = (im.info.get("dpi") or (fig.dpi, fig.dpi))[0]
    return min(DISPLAY_W_IN / (wpx / dpi), DISPLAY_H_IN / (hpx / dpi))


def _savefig(self, *args, **kwargs):
    """Save; for a PNG, re-save until the text appears at SHOWN_PT once LaTeX scales the image
    (the tight bounding box makes the saved size differ from figsize)."""
    png = bool(args) and str(args[0]).lower().endswith(".png")
    for _ in range(4):
        finalize(self)
        out = _orig_savefig(self, *args, **kwargs)
        if not png:
            return out
        drawn = self.findobj(Text)[0].get_fontsize() if self.findobj(Text) else SHOWN_PT
        shown = drawn * _png_scale(args[0], self)
        if abs(shown / SHOWN_PT - 1) < 0.02:
            break
        self._figtext_drawn_pt = drawn * SHOWN_PT / shown
    audit(self, args[0])
    # 2026-12-08: every PNG also gets a vector PDF of the same figure, same bounding box (LaTeX uses the PDF; the
    # journal asks for graphs in vector form). Images inside a figure (imshow) stay raster at the PNG's dpi.
    pdf_kwargs = {k: v for k, v in kwargs.items() if k != "format"}
    _orig_savefig(self, str(Path(args[0]).with_suffix(".pdf")), *args[1:], **pdf_kwargs)
    return out


_savefig._figtext = True


def install():
    register()
    apply_rc()
    if not getattr(Figure.savefig, "_figtext", False):
        Figure.savefig = _savefig
