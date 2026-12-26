"""Generate 3 native 6.30-in (160 mm) overview and schematic figures.

All figures are rendered at exact ACL \\textwidth (6.2992 in) with bbox_inches=None
so 1 pt in Matplotlib equals 1 pt on the printed PDF page (zero downscaling).

- fig_teaser_problem.png: Clean 4-hop bridge-comparison walkthrough (pure schematic).
- fig_study_overview.png: Programmatic 3-stage pipeline matching Algorithm 1 exactly.
- fig_supervision_regimes.png: Top-bottom structural supervision matrix + 2x2 treatments.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Polygon

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "assets/figures"
FIG.mkdir(parents=True, exist_ok=True)

PAGE_W = 160.0 / 25.4  # Exact ACL \textwidth (~6.2992 in)

# Unified low-saturation CCF-A palette (darker text tones for legibility at 8 pt)
NAVY = "#1B4965"
NAVY_SOFT = "#EEF3F8"
TEAL_FILL = "#2A9D8F"
TEAL_TEXT = "#147D73"
TEAL_SOFT = "#E7F4F2"
AMBER_FILL = "#D96B43"
AMBER_TEXT = "#B94F2D"
AMBER_SOFT = "#FDF1EC"
SLATE = "#64748B"
SLATE_SOFT = "#F3F6F9"
INK = "#1E293B"
BORDER = "#B8C7D4"
RULE = "#CBD5E1"
WHITE = "#FFFFFF"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.2,
    "figure.dpi": 150,
    "savefig.dpi": 350,
    "savefig.bbox": None,
    "savefig.pad_inches": 0.0,
    "figure.facecolor": WHITE,
    "savefig.facecolor": WHITE,
})


def rbox(ax, x, y, w, h, fc=WHITE, ec=BORDER, lw=0.75, r=0.018, ls="-", z=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(p)
    return p


def arr(ax, x1, y1, x2, y2, col=INK, lw=0.95, scale=8.5, ls="-", z=4, style="-|>"):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=scale,
        color=col, linewidth=lw, linestyle=ls, zorder=z,
        shrinkA=0, shrinkB=0,
    )
    ax.add_patch(a)
    return a


def new_canvas(height_in):
    fig = plt.figure(figsize=(PAGE_W, height_in), facecolor=WHITE)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def make_teaser():
    """Fig 1: Clean 4-hop bridge-comparison motivating walkthrough (6.30 x 2.55 in)."""
    fig, ax = new_canvas(2.55)

    # Top question & two-branch bridge structure (minimal, crisp)
    rbox(ax, 0.012, 0.725, 0.976, 0.245, fc=NAVY_SOFT, ec=NAVY, lw=0.8, r=0.020)
    ax.text(
        0.50, 0.892,
        "Which film has the younger director, Film A or Film B?",
        ha="center", va="center", fontsize=9.3, fontweight="bold", color=NAVY,
    )

    # Two-branch gold chain schematic
    nodes_top = [
        (0.115, "Film A"), (0.295, "Dir. A bio"),
        (0.555, "Film B"), (0.735, "Dir. B bio"),
    ]
    nw, nh, ny = 0.125, 0.082, 0.752
    for nx, lbl in nodes_top:
        rbox(ax, nx, ny, nw, nh, fc=WHITE, ec=NAVY, lw=0.65, r=0.016)
        ax.text(nx + nw / 2, ny + nh / 2, lbl, ha="center", va="center",
                fontsize=7.9, color=INK, fontweight="bold")
    arr(ax, 0.240, ny + nh / 2, 0.295, ny + nh / 2, col=NAVY, lw=0.9, scale=7.5)
    arr(ax, 0.680, ny + nh / 2, 0.735, ny + nh / 2, col=NAVY, lw=0.9, scale=7.5)
    ax.text(0.487, ny + nh / 2, "vs.", ha="center", va="center", fontsize=8.0, color=SLATE, style="italic")
    ax.text(0.058, ny + nh / 2, "Gold:", ha="center", va="center", fontsize=7.8, color=NAVY, fontweight="bold")
    ax.text(0.916, ny + nh / 2, "(4 hops)", ha="center", va="center", fontsize=7.8, color=SLATE, style="italic")

    # Three comparison panels
    cols = [
        (0.012, SLATE, SLATE_SOFT, "(a) Fixed k = 2", "#475569"),
        (0.344, AMBER_FILL, AMBER_SOFT, "(b) Sufficiency stop", AMBER_TEXT),
        (0.676, TEAL_FILL, TEAL_SOFT, "(c) Conflict gate", TEAL_TEXT),
    ]
    pw = 0.312
    for x0, ec, hc, title, tcol in cols:
        rbox(ax, x0, 0.035, pw, 0.640, fc=WHITE, ec=ec, lw=0.8, r=0.018)
        # Subtle tinted header strip
        rbox(ax, x0 + 0.002, 0.562, pw - 0.004, 0.111, fc=hc, ec="none", lw=0, r=0.016, z=2.5)
        ax.plot([x0, x0 + pw], [0.562, 0.562], color=ec, lw=0.6, zorder=3)
        ax.text(x0 + pw / 2, 0.618, title, ha="center", va="center",
                fontsize=8.6, fontweight="bold", color=tcol, zorder=4)
        # Subtle connector from top bar
        arr(ax, x0 + pw / 2, 0.725, x0 + pw / 2, 0.675, col=ec, lw=0.85, scale=7.0)

    # Panel (a): Fixed k=2
    ax1 = 0.012
    for nx, lbl in [(ax1 + 0.025, "Film A"), (ax1 + 0.165, "Film B")]:
        rbox(ax, nx, 0.422, 0.122, 0.090, fc=SLATE_SOFT, ec=SLATE, lw=0.7, r=0.016)
        ax.text(nx + 0.061, 0.467, lbl, ha="center", va="center", fontsize=8.0, fontweight="bold", color=INK)
    ax.text(ax1 + pw / 2, 0.368, "High question overlap", ha="center", va="center", fontsize=7.8, color=SLATE, style="italic")
    arr(ax, ax1 + pw / 2, 0.336, ax1 + pw / 2, 0.290, col=SLATE, lw=0.85, scale=7.5)
    ax.text(ax1 + pw / 2, 0.232, "Cutoff at k = 2\nmisses both biographies",
            ha="center", va="center", fontsize=8.0, color=INK, linespacing=1.35)
    rbox(ax, ax1 + 0.026, 0.072, pw - 0.052, 0.092, fc="#FCECEC", ec="#C24141", lw=0.65, r=0.016)
    ax.text(ax1 + pw / 2, 0.118, "Incomplete chain", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color="#991B1B")

    # Panel (b): Sufficiency stop
    ax2 = 0.344
    rbox(ax, ax2 + 0.024, 0.422, 0.118, 0.090, fc=NAVY_SOFT, ec=NAVY, lw=0.7, r=0.016)
    ax.text(ax2 + 0.083, 0.467, "1. Film A", ha="center", va="center", fontsize=8.0, fontweight="bold", color=NAVY)
    arr(ax, ax2 + 0.142, 0.467, ax2 + 0.170, 0.467, col=NAVY, lw=0.85, scale=7.0)
    rbox(ax, ax2 + 0.170, 0.422, 0.118, 0.090, fc=NAVY_SOFT, ec=NAVY, lw=0.7, r=0.016)
    ax.text(ax2 + 0.229, 0.467, "2. Film B", ha="center", va="center", fontsize=8.0, fontweight="bold", color=NAVY)
    ax.text(ax2 + pw / 2, 0.352, "Sufficiency $\\geq\\tau$ $\\rightarrow$ STOP",
            ha="center", va="center", fontsize=7.9, fontweight="bold", color=AMBER_TEXT)
    arr(ax, ax2 + pw / 2, 0.312, ax2 + pw / 2, 0.275, col=AMBER_TEXT, lw=0.85, scale=7.5)
    ax.text(ax2 + pw / 2, 0.228, "Missing 2 bridge hops\n(recoverable along path)",
            ha="center", va="center", fontsize=7.9, color=INK, linespacing=1.35)
    rbox(ax, ax2 + 0.026, 0.072, pw - 0.052, 0.092, fc=AMBER_SOFT, ec=AMBER_FILL, lw=0.65, r=0.016)
    ax.text(ax2 + pw / 2, 0.118, "Premature stop", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color=AMBER_TEXT)

    # Panel (c): Conflict gate
    ax3 = 0.676
    rbox(ax, ax3 + 0.024, 0.422, 0.118, 0.090, fc=NAVY_SOFT, ec=NAVY, lw=0.7, r=0.016)
    ax.text(ax3 + 0.083, 0.467, "1. Film A", ha="center", va="center", fontsize=8.0, fontweight="bold", color=NAVY)
    arr(ax, ax3 + 0.142, 0.467, ax3 + 0.170, 0.467, col=NAVY, lw=0.85, scale=7.0)
    rbox(ax, ax3 + 0.170, 0.422, 0.118, 0.090, fc=NAVY_SOFT, ec=NAVY, lw=0.7, r=0.016)
    ax.text(ax3 + 0.229, 0.467, "2. Film B", ha="center", va="center", fontsize=8.0, fontweight="bold", color=NAVY)
    ax.text(ax3 + pw / 2, 0.352, "Next gain $\\geq\\gamma$: continue",
            ha="center", va="center", fontsize=7.9, fontweight="bold", color=TEAL_TEXT)
    arr(ax, ax3 + pw / 2, 0.312, ax3 + pw / 2, 0.282, col=TEAL_TEXT, lw=0.85, scale=7.5)
    rbox(ax, ax3 + 0.024, 0.190, 0.118, 0.086, fc=TEAL_SOFT, ec=TEAL_FILL, lw=0.7, r=0.016)
    ax.text(ax3 + 0.083, 0.233, "3. Dir. A", ha="center", va="center", fontsize=8.0, fontweight="bold", color=TEAL_TEXT)
    arr(ax, ax3 + 0.142, 0.233, ax3 + 0.170, 0.233, col=TEAL_TEXT, lw=0.85, scale=7.0)
    rbox(ax, ax3 + 0.170, 0.190, 0.118, 0.086, fc=TEAL_SOFT, ec=TEAL_FILL, lw=0.7, r=0.016)
    ax.text(ax3 + 0.229, 0.233, "4. Dir. B", ha="center", va="center", fontsize=8.0, fontweight="bold", color=TEAL_TEXT)
    rbox(ax, ax3 + 0.026, 0.072, pw - 0.052, 0.092, fc=TEAL_SOFT, ec=TEAL_FILL, lw=0.65, r=0.016)
    ax.text(ax3 + pw / 2, 0.118, "Complete 4-hop chain", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color=TEAL_TEXT)

    out = FIG / "fig_teaser_problem.png"
    fig.savefig(out, dpi=350, bbox_inches=None, pad_inches=0, facecolor=WHITE)
    plt.close(fig)
    print(f"WROTE {out} ({out.stat().st_size} bytes)")


def make_overview():
    """Fig 2: Clean programmatic 3-stage pipeline matching Algorithm 1 (6.30 x 2.75 in)."""
    fig, ax = new_canvas(2.75)

    # Three outer stage containers: widths [0.275, 0.285, 0.390] + gaps
    s1x, s1w = 0.012, 0.268
    s2x, s2w = 0.304, 0.276
    s3x, s3w = 0.604, 0.384
    sy, sh = 0.215, 0.650

    for sx, sw, lbl, ec, fc in [
        (s1x, s1w, "(a) Evidence packing", BORDER, "#FAFBFD"),
        (s2x, s2w, "(b) Dual-head scoring", BORDER, "#FAFBFD"),
        (s3x, s3w, "(c) Adaptive control ($K_{\\max}{=}5$)", BORDER, "#FAFBFD"),
    ]:
        rbox(ax, sx, sy, sw, sh, fc=fc, ec=ec, lw=0.75, ls="--", r=0.018, z=1)
        ax.text(sx + sw / 2, sy + sh - 0.050, lbl, ha="center", va="center",
                fontsize=8.6, fontweight="bold", color=NAVY)

    # Stage (a): Candidate-protected packing
    inputs = [
        (0.690, r"Question $q$", WHITE, BORDER, INK),
        (0.560, r"Prefix $S_t$", NAVY_SOFT, NAVY, NAVY),
        (0.430, r"Candidate $d$", TEAL_SOFT, TEAL_FILL, TEAL_TEXT),
    ]
    for iy, txt, fc, ec, tc in inputs:
        rbox(ax, s1x + 0.028, iy, s1w - 0.056, 0.092, fc=fc, ec=ec, lw=0.75, r=0.014)
        ax.text(s1x + s1w / 2, iy + 0.046, txt, ha="center", va="center",
                fontsize=8.2, color=tc, fontweight="bold")
    arr(ax, s1x + s1w / 2, 0.430, s1x + s1w / 2, 0.385, col=INK, lw=0.85, scale=7.5)

    rbox(ax, s1x + 0.018, 0.255, s1w - 0.036, 0.128, fc=WHITE, ec=NAVY, lw=0.8, r=0.015)
    ax.text(s1x + s1w / 2, 0.336, "Protected packing", ha="center", va="center",
            fontsize=8.2, fontweight="bold", color=NAVY)
    ax.text(s1x + s1w / 2, 0.285, r"$L{\leq}1024$; cand. $\geq\!\lfloor R/2\rfloor$",
            ha="center", va="center", fontsize=7.6, color=INK)

    # Arrow (a) -> (b)
    arr(ax, s1x + s1w, 0.565, s2x, 0.565, col=NAVY, lw=1.0, scale=8.5)

    # Stage (b): Shared 149M ModernBERT -> 2 heads
    rbox(ax, s2x + 0.020, 0.595, s2w - 0.040, 0.165, fc=NAVY_SOFT, ec=NAVY, lw=0.85, r=0.016)
    ax.text(s2x + s2w / 2, 0.703, "ModernBERT", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color=NAVY)
    ax.text(s2x + s2w / 2, 0.640, "149M · mean pool", ha="center", va="center",
            fontsize=7.9, color=INK)

    # Branch arrows down to two heads
    mid2 = s2x + s2w / 2
    ax.plot([mid2, mid2], [0.595, 0.545], color=INK, lw=0.85, zorder=3)
    ax.plot([s2x + 0.072, s2x + s2w - 0.072], [0.545, 0.545], color=INK, lw=0.85, zorder=3)
    arr(ax, s2x + 0.072, 0.545, s2x + 0.072, 0.495, col=TEAL_TEXT, lw=0.9, scale=7.5)
    arr(ax, s2x + s2w - 0.072, 0.545, s2x + s2w - 0.072, 0.495, col=AMBER_TEXT, lw=0.9, scale=7.5)

    # Gain & Sufficiency heads
    rbox(ax, s2x + 0.016, 0.365, 0.114, 0.128, fc=TEAL_SOFT, ec=TEAL_FILL, lw=0.8, r=0.014)
    ax.text(s2x + 0.073, 0.449, "Gain", ha="center", va="center", fontsize=8.3, fontweight="bold", color=TEAL_TEXT)
    ax.text(s2x + 0.073, 0.399, r"$g_t(d)$", ha="center", va="center", fontsize=8.4, color=INK)

    rbox(ax, s2x + s2w - 0.130, 0.365, 0.114, 0.128, fc=AMBER_SOFT, ec=AMBER_FILL, lw=0.8, r=0.014)
    ax.text(s2x + s2w - 0.073, 0.449, "Suff.", ha="center", va="center", fontsize=8.3, fontweight="bold", color=AMBER_TEXT)
    ax.text(s2x + s2w - 0.073, 0.399, r"$a_t(d)$", ha="center", va="center", fontsize=8.4, color=INK)

    ax.text(mid2, 0.285, "Shared trunk\nper-candidate pass", ha="center", va="center",
            fontsize=7.6, color=SLATE, style="italic", linespacing=1.25)

    # Arrow (b) -> (c)
    arr(ax, s2x + s2w, 0.565, s3x, 0.565, col=NAVY, lw=1.0, scale=8.5)

    # Stage (c): Exact Algorithm 1 logic (zero crossing arrows!)
    cx_l = s3x + 0.104
    cx_r = s3x + 0.302

    # Step 1: Select d* AND append to S (exact Alg. 1 order!)
    rbox(ax, s3x + 0.022, 0.665, 0.170, 0.118, fc=WHITE, ec=NAVY, lw=0.8, r=0.014)
    ax.text(cx_l + 0.003, 0.746, r"$d^*=\arg\max_d g_t(d)$", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=INK)
    ax.text(cx_l + 0.003, 0.695, r"$S_{t+1} \leftarrow S_t \Vert [d^*]$", ha="center", va="center",
            fontsize=7.6, color=NAVY)
    arr(ax, cx_l + 0.003, 0.665, cx_l + 0.003, 0.620, col=INK, lw=0.85, scale=7.5)

    # Step 2: Check sufficiency a_t(d*) >= tau
    rbox(ax, s3x + 0.022, 0.518, 0.170, 0.100, fc=AMBER_SOFT, ec=AMBER_FILL, lw=0.8, r=0.014)
    ax.text(cx_l + 0.003, 0.568, r"$a_t(d^*)\geq\tau$ ?", ha="center", va="center",
            fontsize=8.1, fontweight="bold", color=AMBER_TEXT)

    # Yes -> Peek next gain (clean gap, label above arrow)
    arr(ax, s3x + 0.192, 0.578, s3x + 0.234, 0.578, col=INK, lw=0.85, scale=7.2)
    ax.text(s3x + 0.213, 0.594, "Yes", ha="center", va="bottom", fontsize=7.5, color=INK)

    rbox(ax, s3x + 0.234, 0.506, 0.136, 0.134, fc=TEAL_SOFT, ec=TEAL_FILL, lw=0.8, r=0.014)
    ax.text(cx_r, 0.594, "Peek gain", ha="center", va="center", fontsize=8.0, fontweight="bold", color=TEAL_TEXT)
    ax.text(cx_r, 0.544, r"$\max g_{t+1}{\geq}\gamma$?", ha="center", va="center", fontsize=7.6, color=INK)

    # Low peek gain / no next step -> STOP -> Reader
    arr(ax, cx_r, 0.506, cx_r, 0.402, col=TEAL_TEXT, lw=0.9, scale=7.5)
    ax.text(cx_r + 0.013, 0.452, "No", ha="left", va="center", fontsize=7.5, color=TEAL_TEXT)

    rbox(ax, s3x + 0.234, 0.294, 0.136, 0.106, fc=NAVY, ec=NAVY, lw=0.8, r=0.014)
    ax.text(cx_r, 0.362, "STOP", ha="center", va="center", fontsize=8.1, fontweight="bold", color=WHITE)
    ax.text(cx_r, 0.319, "Fixed reader", ha="center", va="center", fontsize=7.5, color="#E2E8F0")

    # No (not suff) -> Continue
    arr(ax, cx_l + 0.003, 0.518, cx_l + 0.003, 0.402, col=INK, lw=0.85, scale=7.5)
    ax.text(cx_l - 0.008, 0.456, "No", ha="right", va="center", fontsize=7.5, color=INK)

    rbox(ax, s3x + 0.022, 0.294, 0.170, 0.106, fc=WHITE, ec=TEAL_FILL, lw=0.8, r=0.014)
    ax.text(cx_l + 0.003, 0.363, "Continue", ha="center", va="center", fontsize=8.1, fontweight="bold", color=TEAL_TEXT)
    ax.text(cx_l + 0.003, 0.319, r"if $|S_{t+1}| < K_{\max}$", ha="center", va="center", fontsize=7.5, color=INK)

    # High peek gain routes BELOW Peek & ABOVE Continue (ZERO crossings anywhere!)
    ax.plot([s3x + 0.256, s3x + 0.256], [0.506, 0.456], color=AMBER_TEXT, lw=0.9, zorder=3)
    ax.plot([s3x + 0.256, s3x + 0.165], [0.456, 0.456], color=AMBER_TEXT, lw=0.9, zorder=3)
    arr(ax, s3x + 0.165, 0.456, s3x + 0.165, 0.400, col=AMBER_TEXT, lw=0.9, scale=7.2)
    ax.text(s3x + 0.212, 0.464, "Override", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=AMBER_TEXT)

    # Top return feedback loop routed OUTSIDE Stage (c) title with generous top margin
    loop_y = 0.916
    ret_x = s3x + 0.009
    ax.plot([s3x + 0.022, ret_x], [0.350, 0.350], color=NAVY, lw=0.8, ls="--", zorder=2)
    ax.plot([ret_x, ret_x], [0.350, loop_y], color=NAVY, lw=0.8, ls="--", zorder=2)
    ax.plot([ret_x, s1x + s1w / 2], [loop_y, loop_y], color=NAVY, lw=0.85, ls="-", zorder=2)
    arr(ax, s1x + s1w / 2, loop_y, s1x + s1w / 2, sy + sh, col=NAVY, lw=0.85, scale=7.5)
    ax.text(0.412, loop_y + 0.016, r"Next step ($S_{t+1}$; reuse peek scores if available)",
            ha="center", va="bottom", fontsize=7.7, color=NAVY, fontweight="bold")

    # Bottom optional BM25 recovery strip (exact Alg. 1 condition)
    rbox(ax, 0.175, 0.030, 0.650, 0.118, fc=AMBER_SOFT, ec=AMBER_FILL, lw=0.75, ls="--", r=0.016)
    ax.text(0.500, 0.106, "Optional BM25 recovery  (if enabled and no affirmative stop)",
            ha="center", va="center", fontsize=7.8, fontweight="bold", color=AMBER_TEXT)
    ax.text(0.500, 0.060,
            "Query: q + top-2 titles (k1=1.5, b=0.75, exclude_docs)  \u2192  add \u22645 docs & re-run",
            ha="center", va="center", fontsize=7.5, color=INK)
    ax.plot([cx_l + 0.003, cx_l + 0.003], [0.294, 0.176], color=AMBER_FILL, lw=0.8, ls="--", zorder=2)
    ax.plot([cx_l + 0.003, 0.500], [0.176, 0.176], color=AMBER_FILL, lw=0.8, ls="--", zorder=2)
    arr(ax, 0.500, 0.176, 0.500, 0.148, col=AMBER_FILL, lw=0.85, scale=7.5)

    out = FIG / "fig_study_overview.png"
    fig.savefig(out, dpi=350, bbox_inches=None, pad_inches=0, facecolor=WHITE)
    plt.close(fig)
    print(f"WROTE {out} ({out.stat().st_size} bytes)")


def make_supervision():
    """Fig 3: Top-bottom structural supervision matrix + 2x2 treatments (6.30 x 3.25 in)."""
    fig, ax = new_canvas(3.25)

    # Top panel (a): 5 structural supervision regimes (fixed z-order so pastel stripes show!)
    rbox(ax, 0.012, 0.365, 0.976, 0.610, fc=WHITE, ec=NAVY, lw=0.8, r=0.016, z=0.5)
    ax.text(0.032, 0.933, "(a) Five structural supervision regimes",
            ha="left", va="center", fontsize=9.1, fontweight="bold", color=NAVY, zorder=3)
    ax.text(0.968, 0.933, r"$2H + 6$ examples / question",
            ha="right", va="center", fontsize=8.2, color=SLATE, style="italic", zorder=3)

    # Header bar (z=1 over outer z=0.5!)
    ax.add_patch(Rectangle((0.020, 0.840), 0.960, 0.062, facecolor=NAVY_SOFT, edgecolor="none", zorder=1))
    ax.plot([0.020, 0.980], [0.902, 0.902], color=NAVY, lw=0.75, zorder=2)
    ax.plot([0.020, 0.980], [0.840, 0.840], color=BORDER, lw=0.6, zorder=2)
    ax.text(0.034, 0.871, "Regime (count)", ha="left", va="center", fontsize=8.1, fontweight="bold", color=NAVY, zorder=3)
    ax.text(0.285, 0.871, r"Prefix $S_t$  +  candidate $d$", ha="left", va="center", fontsize=8.1, fontweight="bold", color=NAVY, zorder=3)
    ax.text(0.845, 0.871, r"$(g,\,a)$ target", ha="center", va="center", fontsize=8.1, fontweight="bold", color=NAVY, zorder=3)

    rows = [
        ("1. Progressive chain (2H)",
         r"$(G_{1:k},\; g_{k+1})$   |   $(G_{1:k},\; h)$",
         r"$(1,\mathbf{1}[k{=}H{-}1])$  |  $(0,0)$", TEAL_TEXT),
        ("2. Equal-length swap (1)",
         r"$(G_{1:H-1}\text{ w/ }m_1@j,\; g_H)$",
         r"$(1,0)$  [blocks slot cue]", AMBER_TEXT),
        ("3. Duplicate suppression (1)",
         r"$([g_1],\; g_1)$  [already selected]",
         r"$(0,0)$  [no re-select]", "#991B1B"),
        (r"4. Noisy complete, len $H{+}1$ (2)",
         r"$(G_{1:H-1}{+}m_1,\; g_H)$   |   $(G,\; h_1)$",
         r"$(1,1)$  |  $(0,1)$", TEAL_TEXT),
        (r"5. Noisy incomp., len $H{+}1$ (2)",
         r"$(p_{\mathrm{neg}}{+}m_2,\; g_H)$   |   $(p_{\mathrm{neg}}{+}h_2,\; d^-)$",
         r"$(1,0)$  |  $(0,0)$", SLATE),
    ]
    rh = 0.084
    for idx, (lbl, spec, tgt, tcol) in enumerate(rows):
        y0 = 0.840 - (idx + 1) * rh
        bg = "#F6F8FA" if idx % 2 == 1 else WHITE
        ax.add_patch(Rectangle((0.020, y0), 0.960, rh, facecolor=bg, edgecolor="none", zorder=1))
        ax.plot([0.020, 0.980], [y0, y0], color="#E2E8F0", lw=0.45, zorder=2)
        cy = y0 + rh / 2
        ax.text(0.034, cy, lbl, ha="left", va="center", fontsize=7.9, fontweight="bold", color=INK, zorder=3)
        ax.text(0.285, cy, spec, ha="left", va="center", fontsize=7.9, color=INK, zorder=3)
        ax.text(0.845, cy, tgt, ha="center", va="center", fontsize=7.9, fontweight="bold", color=tcol, zorder=3)

    ax.text(0.50, 0.398, r"No answers, support flags, or decompositions exposed; $p_{\mathrm{neg}}$ = len $H{-}1$ swap prefix.",
            ha="center", va="center", fontsize=7.6, color=SLATE, style="italic")

    # Bottom panel (b): Side-by-side 2x2 treatments
    ax.text(0.014, 0.312, "(b) 2×2 mechanistic training treatments  (matched 2,630 optimizer steps)",
            ha="left", va="center", fontsize=9.0, fontweight="bold", color=NAVY)

    # Card 1: errpref
    rbox(ax, 0.012, 0.030, 0.478, 0.248, fc=AMBER_SOFT, ec=AMBER_FILL, lw=0.8, r=0.016)
    ax.text(0.032, 0.236, "Treatment 1:  errpref", ha="left", va="center",
            fontsize=8.5, fontweight="bold", color=AMBER_TEXT)
    ax.text(0.032, 0.175, "Synthetic slots  →  OOF greedy error prefixes", ha="left", va="center",
            fontsize=8.0, color=INK)
    ax.text(0.032, 0.120, "• Keeps 21,040 examples & 6,000 suff. positives", ha="left", va="center",
            fontsize=7.8, color=INK)
    ax.text(0.032, 0.068, "• Shifts gain positives:  10,520 → 8,670–8,684", ha="left", va="center",
            fontsize=7.8, fontweight="bold", color=AMBER_TEXT)

    # Card 2: perm
    rbox(ax, 0.510, 0.030, 0.478, 0.248, fc=TEAL_SOFT, ec=TEAL_FILL, lw=0.8, r=0.016)
    ax.text(0.530, 0.236, "Treatment 2:  perm", ha="left", va="center",
            fontsize=8.5, fontweight="bold", color=TEAL_TEXT)
    ax.text(0.530, 0.175, r"For $|S_t| \geq 2$:   $[s_1,\dots,s_t] \;\leftrightarrow\; \pi([s_1,\dots,s_t])$", ha="left", va="center",
            fontsize=8.0, color=INK)
    ax.text(0.530, 0.120, r"• Blended suff. BCE + $\lambda_{\mathrm{perm}}\mathrm{MSE}(a, a_\pi)$", ha="left", va="center",
            fontsize=7.8, color=INK)
    ax.text(0.530, 0.068, "• Consistency MSE on suff. head ONLY (gain orig.)", ha="left", va="center",
            fontsize=7.8, fontweight="bold", color=TEAL_TEXT)

    out = FIG / "fig_supervision_regimes.png"
    fig.savefig(out, dpi=350, bbox_inches=None, pad_inches=0, facecolor=WHITE)
    plt.close(fig)
    print(f"WROTE {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    make_teaser()
    make_overview()
    make_supervision()
