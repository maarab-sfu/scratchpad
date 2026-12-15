"""Draw the figures of docs/report.md from the result files, then print the report to a PDF.

    pip install -e ".[report]"
    python scripts/make_report.py

Needs Chrome or Edge to print the PDF.
"""

import json
import re
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DOCS, RESULTS = ROOT / "docs", ROOT / "results"
BROWSERS = (
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
    "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
)
# Slots 1 and 2 of the validated reference palette, with text inks and a recessive grid.
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230"
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": INK,
    }
)
KINDS = {  # kind: (colour, filled)
    "ours": (BLUE, True),
    "reduced": (BLUE, False),
    "other": (ORANGE, True),
}


NAMES = {
    "everything": "everything (34 writers)",
    "without pens": "without borrowed pen sounds",
    "without school": "without school letters",
    "without variety": "without imagined people",
    "without speed": "without speed changes",
    "without wavering": "without wavering",
    "10 writers": "only 10 writers",
    "20 writers": "only 20 writers",
}


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text("utf-8"))


def dots(axes, rows, limit, label, digits=1):
    """One line per row: (name, value, low, high, kind). Low and high may be None."""
    for y, (_, value, low, high, kind) in enumerate(reversed(rows)):
        colour, filled = KINDS[kind]
        if value is None:
            axes.text(0, y, "not reported", va="center", color=MUTED, fontsize=8)
            continue
        if low is not None:
            axes.plot([low, high], [y, y], color=colour, lw=2, solid_capstyle="round", zorder=2)
        axes.plot(value, y, "o", ms=8, color=colour, mfc=colour if filled else "white", mew=2)
        axes.text(
            (high if high is not None else value) + limit * 0.035,
            y,
            f"{value:.{digits}f}",
            va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
            zorder=4,
        )
    axes.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)])
    axes.set(xlim=(0, limit), ylim=(-0.6, len(rows) - 0.4), xlabel=label)
    axes.grid(axis="x", color=GRID, lw=0.8)
    axes.set_axisbelow(True)
    axes.tick_params(length=0)
    for side in axes.spines.values():
        side.set_visible(False)


def legend(figure, names):
    marks = [
        plt.Line2D([], [], marker="o", ls="", ms=7, color=c, mfc=c if f else "white", mew=2)
        for c, f in KINDS.values()
    ]
    figure.legend(
        marks, names, loc="lower center", ncol=3, frameon=False, fontsize=8,
        bbox_to_anchor=(0.5, -0.04),
    )  # fmt: skip


def final_test() -> None:
    test, base = load("final_test.json"), load("baselines.json")
    figure, panels = plt.subplots(1, 2, figsize=(7.4, 2.9), dpi=200, sharey=True)
    for axes, kind, theirs in zip(
        panels, ("stitched words", "one-take words"), ("stitched", "one_take"), strict=True
    ):
        known, unknown = test[kind]["length known"], test[kind]["length unknown"]
        guess = base[theirs]["Guessing without listening"]
        people = base[theirs].get("People", {}).get("all")
        rows = [
            ("ScratchPad, length known", known[1]["OLA"], *known[1]["95% interval"], "ours"),
            ("ScratchPad, length unknown", unknown[1]["OLA"], *unknown[1]["95% interval"], "ours"),
            ("Not listening, length known", known[0]["OLA"], *known[0]["95% interval"], "reduced"),
            (
                "Not listening, length unknown",
                unknown[0]["OLA"],
                *unknown[0]["95% interval"],
                "reduced",
            ),
            ("People (paper)", people, None, None, "other"),
            ("Gemini 2.5 Pro (paper)", base[theirs]["Gemini 2.5 Pro"]["all"], None, None, "other"),
            ("Paper's guesser", guess["all"], *guess.get("95% interval", (None, None)), "other"),
        ]
        dots(axes, rows, 55, "Letters in place (OLA %), 95% interval")
        axes.set_title(f"{kind.capitalize()} ({test[kind]['words']:,})", fontsize=9, loc="left")
    legend(figure, ["ScratchPad", "the same reader, not listening", "published comparison"])
    figure.tight_layout()
    figure.savefig(DOCS / "figures/final_test.png", bbox_inches="tight", facecolor="white")
    plt.close(figure)


def ablations() -> None:
    table = load("ablations.json")["versions"]
    whole = table["everything"]["bits heard per letter"]
    rows = []
    for name, row in table.items():
        low, high = (whole + x for x in row["95% interval of the change"])
        kind = "ours" if name == "everything" else "reduced"
        name = NAMES.get(name, name)
        rows.append((name, row["bits heard per letter"], low, high, kind))
    figure, axes = plt.subplots(figsize=(6.2, 0.3 * len(rows) + 1.0), dpi=200)
    dots(axes, rows, 1.2, "Bits heard per letter, real capitals (4.7 is perfect)", digits=2)
    axes.axvline(whole, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    figure.text(
        0.5, -0.06, "Lines: 95% interval of the change from everything, over the 67 letters.",
        ha="center", color=MUTED, fontsize=8,
    )  # fmt: skip
    figure.tight_layout()
    figure.savefig(DOCS / "figures/ablations.png", bbox_inches="tight", facecolor="white")
    plt.close(figure)


def print_pdf() -> None:
    import mistune

    text = (DOCS / "report.md").read_text("utf-8")
    body = mistune.create_markdown(escape=False, plugins=["table"])(text)
    body = re.sub(r'<a href="[^":#]+">(.*?)</a>', r"\1", body)  # local links mean nothing in a PDF
    style = """@page{size:A4;margin:17mm 18mm}
    body{font:10pt/1.42 'Segoe UI',sans-serif;color:#191919}
    h1{font-size:18pt;line-height:1.2;margin:0 0 4pt} h2{font-size:12.5pt;margin:13pt 0 4pt;
    break-after:avoid} h3{font-size:10.5pt;margin:9pt 0 3pt;break-after:avoid} p{margin:0 0 6pt}
    ul,ol{margin:0 0 6pt;padding-left:15pt} table{border-collapse:collapse;width:100%;
    font-size:8.6pt;margin:4pt 0 8pt;break-inside:avoid} th,td{border-bottom:.6pt solid #ddd;
    padding:2.5pt 5pt;text-align:left} th{border-bottom:1pt solid #191919}
    img{width:86%;display:block;margin:4pt auto} a{color:#1b64be;text-decoration:none}
    code{font-size:8.6pt}"""
    page = (
        f"<!doctype html><meta charset=utf-8><base href='{DOCS.as_uri()}/'>"
        f"<title>ScratchPad</title><style>{style}</style>{body}"
    )
    browser = next(b for b in BROWSERS if Path(b).is_file())
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        source = Path(folder) / "report.html"
        source.write_text(page, encoding="utf-8")
        command = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--allow-file-access-from-files",
            "--no-pdf-header-footer",
            f"--user-data-dir={folder}/profile",
            f"--print-to-pdf={DOCS / 'report.pdf'}",
            source.as_uri(),
        ]
        subprocess.run(command, check=True, capture_output=True)


if __name__ == "__main__":
    (DOCS / "figures").mkdir(exist_ok=True)
    final_test()
    ablations()
    print_pdf()
    print("docs/report.pdf")
