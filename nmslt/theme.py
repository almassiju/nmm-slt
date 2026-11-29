"""One colour theme ("Midnight Studio") for the live demo, plots and gate images.

Cue colours match the Term I manuscript architecture figure:
  M hands orange, U upper face purple, O mouth pink, H head pose teal.
"""
from __future__ import annotations

from pathlib import Path

HEX = {
    "bg": "#0F1420",        # window / page background (dark navy)
    "header": "#0B101A",    # header bar
    "panel": "#182033",     # cards
    "raised": "#1F2942",    # raised card / hover
    "line": "#2A3550",      # dividers, empty bar tracks
    "border": "#34405E",    # subtle border, outlines
    "card_edge": "#21293B",  # 1 px card edge: rgba(255,255,255,0.04) over the card colour
    "shadow": "#0A0E17",    # soft card shadow on the page background
    "text": "#E8ECF4",      # main text
    "muted": "#A3AEC7",     # secondary text (never darker on navy)
    "accent": "#F5B700",    # Team 06 / proposed model highlight (gold)
    "accent_hover": "#FFC933",
    "on_accent": "#141414",  # text on gold
    "good": "#3DDC97",      # word matches the reference
    "bad": "#FF6B6B",       # word not in the reference
    "M": "#F28C28",         # hands (manual)
    "U": "#9B7BFF",         # upper face: brows, eyes
    "O": "#FF5FA2",         # mouth
    "H": "#2EC4B6",         # head pose
    "F": "#C0C7D6",         # face without head-pose removal (control)
    "arm": "#6B7A99",
    "en": "#A9D6FF",        # English line (automatic translation)
    # light (paper) version of the plots
    "paper_bg": "#FFFFFF",
    "paper_text": "#1C2333",
    "paper_muted": "#4A5570",
    "paper_grid": "#E1E6EF",
    "face_dots": "#5A6785",  # full face mesh in (dark) skeleton plots
}

CUE_LABEL = {"M": "Hands", "U": "Upper face", "O": "Mouth", "H": "Head pose", "F": "Face (no head removal)"}


def bgr(name: str) -> tuple[int, int, int]:
    """Theme colour as an OpenCV BGR tuple."""
    h = HEX[name].lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def rgb(name: str) -> tuple[int, int, int]:
    b, g, r = bgr(name)
    return (r, g, b)


def font_path(bold: bool = False) -> str:
    """DejaVu Sans ships with matplotlib, so German umlauts render on every OS."""
    import matplotlib

    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name)


def apply_matplotlib(dark: bool = False) -> None:
    """Use the theme in matplotlib figures (light background by default for the paper;
    dark=True for slides and the demo figures)."""
    import matplotlib as mpl

    mpl.rcParams.update({
        "axes.prop_cycle": mpl.cycler(color=[HEX["U"], HEX["O"], HEX["H"], HEX["M"], HEX["F"]]),
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.linewidth": 0.8,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.linewidth": 1.0,
        "lines.linewidth": 2.2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 6,
        "ytick.major.pad": 6,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "errorbar.capsize": 4,
    })
    if dark:
        mpl.rcParams.update({"figure.facecolor": HEX["bg"], "savefig.facecolor": HEX["bg"],
                             "axes.facecolor": HEX["panel"], "axes.edgecolor": HEX["line"],
                             "grid.color": HEX["line"], "text.color": HEX["text"],
                             "axes.titlecolor": HEX["text"], "axes.labelcolor": HEX["muted"],
                             "xtick.color": HEX["muted"], "ytick.color": HEX["muted"],
                             "legend.labelcolor": HEX["text"]})
    else:
        mpl.rcParams.update({"figure.facecolor": HEX["paper_bg"], "savefig.facecolor": HEX["paper_bg"],
                             "axes.facecolor": HEX["paper_bg"], "axes.edgecolor": HEX["paper_grid"],
                             "grid.color": HEX["paper_grid"], "text.color": HEX["paper_text"],
                             "axes.titlecolor": HEX["paper_text"], "axes.labelcolor": HEX["paper_muted"],
                             "xtick.color": HEX["paper_muted"], "ytick.color": HEX["paper_muted"],
                             "legend.labelcolor": HEX["paper_text"]})
