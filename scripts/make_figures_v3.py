"""Generate 5 native 6.30-in (160 mm) data figures from results/exp-v3/.

All figures render at exact ACL \\textwidth (6.2992 in) with dpi=350 and bbox_inches=None
so every printed label matches its Matplotlib point size 1:1 (all regular text >= 7.5 pt).
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/exp-v3"
FIG = ROOT / "assets/figures"
FIG.mkdir(parents=True, exist_ok=True)

PAGE_W = 160.0 / 25.4  # Exact ACL \textwidth (~6.2992 in)

# Unified low-saturation CCF-A palette (darker text tones for legibility)
NAVY = "#1B4965"
TEAL = "#2A9D8F"
TEAL_TXT = "#147D73"
AMBER = "#D96B43"
AMBER_TXT = "#B94F2D"
SLATE = "#64748B"
STEEL = "#457B9D"
GOLD = "#E9C46A"
LIGHT_GRAY = "#CBD5E1"
PURPLE = "#6D28D9"
INK = "#1E293B"
GRID = "#DDE4EB"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.2,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.7,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.5,
    "legend.frameon": True,
    "legend.framealpha": 0.96,
    "legend.edgecolor": "#CBD5E1",
    "figure.dpi": 150,
    "savefig.dpi": 350,
    "savefig.bbox": None,
    "savefig.pad_inches": 0.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


def load_json(name):
    with (RES / name).open(encoding="utf-8") as f:
        return json.load(f)


def style_ax(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.45, zorder=0)
    ax.set_axisbelow(True)


def save_fig(fig, filename):
    out = FIG / filename
    fig.savefig(out, dpi=350, bbox_inches=None, pad_inches=0, facecolor="white")
    plt.close(fig)
    print(f"WROTE {out} ({out.stat().st_size} bytes)")


def fig1_regret_ablation():
    """Fig 4: 4-hop regret decomposition + real-prefix flip rate (6.30 x 3.00 in)."""
    sa = load_json("stopping_attribution.json")
    cp = load_json("closed_pool_agg.json")

    fams = [
        ("modernbert_dual", "MB"),
        ("cond_dual", "Dual"),
        ("cond_dual_errpref", "+E"),
        ("cond_dual_perm", "+P"),
        ("cond_dual_errpref_perm", "+EP"),
    ]
    splits = [
        ("eval_twowiki", "2Wiki 4h\n(n=110)"),
        ("eval_twowiki_confirm", "2Wiki-C 4h\n(n=150)"),
        ("eval_musique_ans", "MuSiQue 4h\n(n=84)"),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(PAGE_W, 3.00),
        gridspec_kw={"width_ratios": [1.20, 1.0], "wspace": 0.30,
                     "left": 0.075, "right": 0.985, "top": 0.78, "bottom": 0.21},
    )

    # Panel (a): Stacked bars for 4-hop outcome decomposition
    n_f = len(fams)
    bar_w = 0.165
    gap = 0.28
    tick_pos, tick_lbls = [], []
    for s_idx, (spk, slbl) in enumerate(splits):
        base = s_idx * (n_f * bar_w + gap)
        tick_pos.append(base + (n_f - 1) * bar_w / 2.0)
        tick_lbls.append(slbl)
        for f_idx, (fk, flbl) in enumerate(fams):
            x = base + f_idx * bar_w
            seeds = list(sa[fk].values())
            fcr = np.mean([sd[spk]["by_hop"]["4"]["policy_fcr"] for sd in seeds])
            rec = np.mean([sd[spk]["by_hop"]["4"]["recoverable_premature_stop_rate"] for sd in seeds])
            rnk = np.mean([sd[spk]["by_hop"]["4"]["unrecoverable_ranking_failure_rate"] for sd in seeds])
            ax1.bar(x, fcr * 100, width=bar_w * 0.88, color=TEAL, edgecolor="white", linewidth=0.35, zorder=3)
            ax1.bar(x, rec * 100, bottom=fcr * 100, width=bar_w * 0.88, color=AMBER, edgecolor="white", linewidth=0.35, zorder=3)
            ax1.bar(x, rnk * 100, bottom=(fcr + rec) * 100, width=bar_w * 0.88, color=NAVY, edgecolor="white", linewidth=0.35, zorder=3)
            ax1.text(x, -3.5, flbl, rotation=32, ha="right", va="top", fontsize=7.5, color=INK)
            if fk == "cond_dual_errpref_perm" and s_idx < 2:
                ax1.annotate(
                    f"{rnk*100:.1f}%",
                    xy=(x, 100.0), xytext=(x, 109.5),
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=NAVY,
                    arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.7),
                )
    for s_idx in range(len(splits) - 1):
        sep = s_idx * (n_f * bar_w + gap) + n_f * bar_w + 0.06
        ax1.axvline(sep, color="#CBD5E1", linestyle="--", linewidth=0.65, zorder=1)

    ax1.set_xticks(tick_pos)
    ax1.set_xticklabels(tick_lbls, fontsize=7.6, fontweight="bold")
    ax1.tick_params(axis="x", pad=21, length=0)
    ax1.set_ylabel("Share of 4-hop (%)")
    ax1.set_ylim(0, 121)
    ax1.set_yticks([0, 25, 50, 75, 100])
    style_ax(ax1)
    ax1.set_title("(a) Four-hop failure attribution", pad=22)

    leg_a = [
        mpatches.Patch(facecolor=TEAL, label="FCR"),
        mpatches.Patch(facecolor=AMBER, label="Recov. regret"),
        mpatches.Patch(facecolor=NAVY, label="Rank err."),
    ]
    ax1.legend(handles=leg_a, loc="lower center", bbox_to_anchor=(0.5, 1.005),
               ncol=3, fontsize=7.5, frameon=False, columnspacing=0.6, handlelength=1.0, handletextpad=0.3)

    # Panel (b): Real prefix-order flip rate at locked tau
    flip_splits = [
        ("eval_musique_ans", "MuSiQue"),
        ("eval_twowiki", "2Wiki"),
        ("eval_twowiki_confirm", "2Wiki-C"),
    ]
    fam_colors = [SLATE, STEEL, "#6A994E", TEAL, NAVY]
    x_pos = np.arange(len(flip_splits))
    w = 0.155
    for f_idx, (fk, flbl) in enumerate(fams):
        means = [cp["families"][fk]["real_prefix_flips"][sp]["flip_at_tau"]["mean"] * 100 for sp, _ in flip_splits]
        stds = [cp["families"][fk]["real_prefix_flips"][sp]["flip_at_tau"]["std"] * 100 for sp, _ in flip_splits]
        offset = (f_idx - (len(fams) - 1) / 2.0) * w
        ax2.bar(
            x_pos + offset, means, width=w * 0.88, yerr=stds, capsize=1.8,
            color=fam_colors[f_idx], edgecolor="white", linewidth=0.35,
            error_kw=dict(lw=0.65, ecolor="#334155"), label=flbl, zorder=3,
        )
    ep_val = cp["families"]["cond_dual_errpref_perm"]["real_prefix_flips"]["eval_twowiki_confirm"]["flip_at_tau"]["mean"] * 100
    ep_sd = cp["families"]["cond_dual_errpref_perm"]["real_prefix_flips"]["eval_twowiki_confirm"]["flip_at_tau"]["std"] * 100
    ax2.annotate(
        f"−43% vs. Dual\n({ep_val:.1f}%)",
        xy=(x_pos[2] + 2 * w, ep_val + ep_sd + 0.4),
        xytext=(x_pos[2] - 0.18, 17.5),
        ha="center", fontsize=7.5, fontweight="bold", color=NAVY,
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.75, connectionstyle="arc3,rad=-0.12"),
    )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([s[1] for s in flip_splits], fontsize=7.7)
    ax2.set_ylabel("Flip rate at locked $\\tau$ (%)")
    ax2.set_ylim(0, 29.0)
    style_ax(ax2)
    ax2.set_title("(b) Prefix-order sensitivity", pad=22)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.48, 1.005), ncol=5,
               fontsize=7.5, frameon=False, columnspacing=0.45, handlelength=0.85, handletextpad=0.25)

    save_fig(fig, "fig_regret_ablation.png")


def fig4_threshold_calibration():
    """Fig 5: Threshold sensitivity & calibration reliability (6.30 x 2.85 in)."""
    cal = load_json("calibration_and_ablations.json")
    buckets = defaultdict(list)
    rej_buckets = defaultdict(list)
    with (RES / "threshold_sweeps.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            fam, sp, th = row["family"], row["split"], float(row["threshold"])
            if row["para_f1"] != "":
                buckets[(fam, sp, th)].append(float(row["para_f1"]) * 100)
            if row["rejection_rate"] != "":
                rej_buckets[(fam, sp, th)].append(float(row["rejection_rate"]) * 100)

    ths = sorted({k[2] for k in buckets})
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(PAGE_W, 2.85),
        gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.36,
                     "left": 0.08, "right": 0.985, "top": 0.735, "bottom": 0.17},
    )

    curves = [
        ("cond_dual", "eval_hotpot", "Hotpot", NAVY, "-"),
        ("cond_dual_errpref_perm", "eval_hotpot", "Hotpot (+EP)", NAVY, "--"),
        ("cond_dual", "eval_twowiki", "2Wiki", TEAL, "-"),
        ("cond_dual", "eval_twowiki_confirm", "2Wiki-C", STEEL, "-"),
        ("cond_dual", "eval_musique_ans", "MuSiQue", AMBER, "-"),
        ("cond_dual_errpref_perm", "eval_musique_ans", "MuSiQue (+EP)", AMBER, "--"),
    ]
    for fam, sp, lbl, col, ls in curves:
        ys = np.array([np.mean(buckets[(fam, sp, t)]) for t in ths])
        sd = np.array([np.std(buckets[(fam, sp, t)]) for t in ths])
        ax1.plot(ths, ys, color=col, linestyle=ls, linewidth=1.35, label=lbl, zorder=4)
        if ls == "-":
            ax1.fill_between(ths, ys - sd, ys + sd, color=col, alpha=0.11, zorder=2)

    ax1r = ax1.twinx()
    ax1r.spines["top"].set_visible(False)
    ax1r.spines["right"].set_color(PURPLE)
    ax1r.spines["right"].set_linewidth(0.7)
    ry = np.array([np.mean(rej_buckets[("cond_dual", "eval_musique_unans", t)]) for t in ths])
    ax1r.plot(ths, ry, color=PURPLE, linestyle=":", linewidth=1.45, label="Rej. (right)", zorder=3)
    ax1r.set_ylabel("Unans. rejection (%)", color=PURPLE, fontsize=7.9)
    ax1r.tick_params(axis="y", colors=PURPLE, labelsize=7.5)
    ax1r.set_ylim(0, 100)

    ax1.set_xlabel("Sufficiency threshold $\\tau$")
    ax1.set_ylabel("Para-F1 (%)")
    ax1.set_xlim(0.08, 0.92)
    ax1.set_ylim(67, 96.5)
    style_ax(ax1, grid_axis="both")
    ax1.set_title("(a) Threshold sensitivity", pad=36)

    leg_1 = [
        Line2D([0], [0], color=NAVY, lw=1.4, label="Hotpot"),
        Line2D([0], [0], color=TEAL, lw=1.4, label="2Wiki"),
        Line2D([0], [0], color=STEEL, lw=1.4, label="2Wiki-C"),
        Line2D([0], [0], color=AMBER, lw=1.4, label="MuSiQue"),
        Line2D([0], [0], color="#475569", lw=1.3, ls="-", label="Dual"),
        Line2D([0], [0], color="#475569", lw=1.3, ls="--", label="+EP"),
        Line2D([0], [0], color=PURPLE, lw=1.4, ls=":", label="Unans. Rej."),
    ]
    ax1.legend(handles=leg_1, loc="lower center", bbox_to_anchor=(0.49, 1.005),
               ncol=4, fontsize=7.5, frameon=False, columnspacing=0.45, handlelength=0.95, handletextpad=0.25)

    # Panel (b): Reliability diagram (no bloated ECE/Brier strings in legend)
    ax2.plot([0, 1], [0, 1], linestyle="--", color=SLATE, linewidth=0.9, label="Ideal", zorder=1)
    cal_curves = [
        ("cond_dual", "eval_hotpot", "Hotpot (Dual)", NAVY, "o"),
        ("cond_dual_perm", "eval_hotpot", "Hotpot (+P)", TEAL, "s"),
        ("cond_dual", "eval_musique_ans", "MuSiQue (Dual)", AMBER, "^"),
        ("cond_dual_errpref_perm", "eval_musique_ans", "MuSiQue (+EP)", PURPLE, "D"),
    ]
    for fam, sp, lbl, col, mk in cal_curves:
        seeds = list(cal[fam].values())
        xs_b, ys_b = [], []
        for bi in range(10):
            pts = [sd["calibration"][sp]["bins"][bi] for sd in seeds if sd["calibration"][sp]["bins"][bi]["count"] > 0]
            tot_c = sum(p["count"] for p in pts)
            if tot_c >= 15:
                xs_b.append(sum(p["mean_pred"] * p["count"] for p in pts) / tot_c)
                ys_b.append(sum(p["mean_true"] * p["count"] for p in pts) / tot_c)
        ax2.plot(xs_b, ys_b, color=col, linewidth=1.35, marker=mk, markersize=4.2,
                 markeredgecolor="white", markeredgewidth=0.35, label=lbl, zorder=4)

    # Key ECE improvement callout in clean bottom-right whitespace
    ax2.text(0.97, 0.08, "MuSiQue ECE:\n0.173 $\\rightarrow$ 0.107 (+EP)",
             ha="right", va="bottom", fontsize=7.5, fontweight="bold", color=PURPLE,
             bbox=dict(boxstyle="round,pad=0.25", fc="#F5F3FF", ec="#C4B5FD", lw=0.6), zorder=5)

    ax2.set_xlabel("Mean predicted prob.")
    ax2.set_ylabel("Empirical sufficiency")
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.02)
    style_ax(ax2, grid_axis="both")
    ax2.set_title("(b) Sufficiency calibration", pad=36)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.48, 1.005), ncol=3,
               fontsize=7.5, frameon=False, columnspacing=0.45, handlelength=0.95, handletextpad=0.25)

    save_fig(fig, "fig_threshold_calibration.png")


def fig2_pareto_pruning():
    """Fig 6: Online B=1 Pareto + Coarse-to-Fine Pruning (6.30 x 3.05 in)."""
    lp = load_json("llm_selfcheck_pareto.json")
    ps = load_json("pruning_summary.json")
    cp = load_json("closed_pool_agg.json")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(PAGE_W, 3.05),
        gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.29,
                     "left": 0.08, "right": 0.985, "top": 0.74, "bottom": 0.165},
    )

    split_cfg = [
        ("eval_hotpot", "Hotpot", NAVY, "o"),
        ("eval_twowiki", "2Wiki", TEAL, "s"),
        ("eval_musique_ans", "MuSiQue", AMBER, "^"),
    ]
    lat = lp["latency_b1"]["splits"]
    for spk, slbl, col, mk in split_cfg:
        x_ft = lat[spk]["ft_indep_k2"]["p50"]
        y_ft = cp["families"]["ft_indep"]["fixed"][spk]["2"]["para_f1"]["values"][0] * 100
        x_adp = lat[spk]["cond_dual_adaptive"]["p50"]
        y_adp = lp["selfcheck"][spk]["matched_cond_dual"]["para_f1"] * 100
        x_jc = lat[spk]["cond_dual_joint_conflict"]["p50"]
        y_jc = cp["families"]["cond_dual"]["same_traj_policies"]["joint_conflict_stop"][spk]["para_f1"]["values"][0] * 100
        x_q = lat[spk]["qwen7b_selfcheck_p05"]["p50"]
        sw05 = [row for row in lp["selfcheck"][spk]["sweep"] if row["threshold"] == 0.5][0]
        y_q = sw05["para_f1"] * 100

        # Dotted speedup comparison line matches speedup = x_q / x_adp (Dual-Adp -> 7B SC)!
        ax1.plot([x_ft, x_adp, x_jc], [y_ft, y_adp, y_jc], color=col, linewidth=1.25, zorder=2)
        ax1.plot([x_adp, x_q], [y_adp, y_q], color=col, linewidth=0.9, linestyle=":", alpha=0.75, zorder=2)
        ax1.scatter([x_ft], [y_ft], marker=mk, s=36, facecolor="white", edgecolor=col, linewidth=1.2, zorder=4)
        ax1.scatter([x_adp], [y_adp], marker=mk, s=46, facecolor=col, edgecolor="white", linewidth=0.5, zorder=5)
        ax1.scatter([x_jc], [y_jc], marker=mk, s=54, facecolor=col, edgecolor=INK, linewidth=0.9, zorder=5)
        ax1.scatter([x_q], [y_q], marker="X", s=48, facecolor="#DC2626", edgecolor="white", linewidth=0.4, zorder=5)

        speedup = x_q / x_adp
        if spk == "eval_hotpot":
            ax1.annotate(f"{speedup:.2f}$\\times$", xy=(x_q, y_q), xytext=(6, 4),
                         textcoords="offset points", fontsize=7.5, color="#B91C1C", fontweight="bold", ha="left")
        elif spk == "eval_twowiki":
            ax1.annotate(f"{speedup:.2f}$\\times$", xy=(x_q, y_q), xytext=(6, -10),
                         textcoords="offset points", fontsize=7.5, color="#B91C1C", fontweight="bold", ha="left")
        else:
            ax1.annotate(f"{speedup:.2f}$\\times$", xy=(x_q, y_q), xytext=(-6, -12),
                         textcoords="offset points", fontsize=7.5, color="#B91C1C", fontweight="bold", ha="right")

    ax1.set_xlabel("P50 latency (ms; $n{=}100$ warm)")
    ax1.set_ylabel("Para-F1 (%)")
    ax1.set_xlim(130, 760)
    ax1.set_ylim(59, 97.5)
    style_ax(ax1, grid_axis="both")
    ax1.set_title("(a) 149M vs. 7B self-check Pareto", pad=36)

    leg1 = [
        Line2D([0], [0], color=NAVY, lw=1.5, marker="o", ms=4.5, label="Hotpot"),
        Line2D([0], [0], color=TEAL, lw=1.5, marker="s", ms=4.5, label="2Wiki"),
        Line2D([0], [0], color=AMBER, lw=1.5, marker="^", ms=4.8, label="MuSiQue"),
        Line2D([0], [0], marker="o", color="w", mfc="white", mec=INK, mew=1.0, ms=4.5, label="ft k=2"),
        Line2D([0], [0], marker="o", color="w", mfc=INK, mec="white", ms=4.8, label="Dual-Adp"),
        Line2D([0], [0], marker="o", color="w", mfc=INK, mec=INK, mew=1.1, ms=4.8, label="JC (rim)"),
        Line2D([0], [0], marker="X", color="w", mfc="#DC2626", ms=5.5, label="7B SC"),
    ]
    ax1.legend(handles=leg1, loc="lower center", bbox_to_anchor=(0.48, 1.005),
               ncol=4, fontsize=7.5, frameon=False, columnspacing=0.45, handlelength=0.95, handletextpad=0.25)

    # Panel (b): Coarse-to-Fine Pruning (Top-5, Top-8, Full Pool)
    p_splits = [
        ("eval_hotpot", "Hotpot", NAVY),
        ("eval_twowiki", "2Wiki", TEAL),
        ("eval_twowiki_confirm", "2Wiki-C", STEEL),
        ("eval_musique_ans", "MuSiQue", AMBER),
    ]
    for spk, slbl, col in p_splits:
        c5 = ps["top_5"][spk]["joint_conflict_stop"]["avg_total_calls_incl_coarse"]
        f5 = ps["top_5"][spk]["joint_conflict_stop"]["para_f1"] * 100
        c8 = ps["top_8"][spk]["joint_conflict_stop"]["avg_total_calls_incl_coarse"]
        f8 = ps["top_8"][spk]["joint_conflict_stop"]["para_f1"] * 100
        cf = cp["families"]["cond_dual"]["same_traj_policies"]["joint_conflict_stop"][spk]["avg_calls"]["values"][0]
        ff = cp["families"]["cond_dual"]["same_traj_policies"]["joint_conflict_stop"][spk]["para_f1"]["values"][0] * 100
        ax2.plot([c5, c8, cf], [f5, f8, ff], color=col, linewidth=1.45, zorder=3)
        ax2.scatter([c5], [f5], marker="^", s=38, color=col, edgecolor="white", lw=0.4, zorder=5)
        ax2.scatter([c8], [f8], marker="s", s=44, color=col, edgecolor="white", lw=0.4, zorder=5)
        ax2.scatter([cf], [ff], marker="o", s=48, color=col, edgecolor=INK, lw=0.8, zorder=5)
        if spk == "eval_musique_ans":
            ax2.annotate("Top-8:\n−38.7% calls", xy=(c8, f8), xytext=(10, 22),
                         textcoords="offset points", fontsize=7.5, color=AMBER_TXT, fontweight="bold",
                         ha="center", va="bottom", arrowprops=dict(arrowstyle="->", color=AMBER_TXT, lw=0.7))
        elif spk == "eval_hotpot":
            ax2.annotate("99.6% gold\n@ Top-8", xy=(c8, f8), xytext=(28, -4),
                         textcoords="offset points", fontsize=7.5, color=NAVY, ha="left", va="center",
                         arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.65))

    ax2.set_xlabel("Encoder calls / question")
    ax2.set_ylabel("JC Para-F1 (%)")
    ax2.set_xlim(14, 80)
    ax2.set_ylim(70.5, 96.5)
    style_ax(ax2, grid_axis="both")
    ax2.set_title("(b) Coarse-to-fine pruning", pad=36)

    leg2 = [
        Line2D([0], [0], color=NAVY, lw=1.5, label="Hotpot"),
        Line2D([0], [0], color=TEAL, lw=1.5, label="2Wiki"),
        Line2D([0], [0], color=STEEL, lw=1.5, label="2Wiki-C"),
        Line2D([0], [0], color=AMBER, lw=1.5, label="MuSiQue"),
        Line2D([0], [0], marker="^", color="w", mfc=INK, ms=4.5, label="Top-5"),
        Line2D([0], [0], marker="s", color="w", mfc=INK, ms=4.5, label="Top-8"),
        Line2D([0], [0], marker="o", color="w", mfc=INK, mec=INK, ms=4.5, label="Full"),
    ]
    ax2.legend(handles=leg2, loc="lower center", bbox_to_anchor=(0.48, 1.005),
               ncol=4, fontsize=7.5, frameon=False, columnspacing=0.45, handlelength=0.95, handletextpad=0.25)

    save_fig(fig, "fig_pareto_pruning.png")


def fig3_intervention_readers():
    """Fig 7: Paired dumbbell reader EM + 360x6 interventions (6.30 x 3.35 in)."""
    r1 = load_json("reader_summary.json")["results"]
    r2 = load_json("reader2_summary.json")["results"]
    iv = load_json("intervention_summary.json")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(PAGE_W, 3.35),
        gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.28,
                     "left": 0.085, "right": 0.985, "top": 0.80, "bottom": 0.175},
    )

    # Panel (a): Paired dumbbell plot (ZERO dense 40-bar clutter, ZERO truncated bars!)
    splits = [
        ("eval_hotpot", "Hotpot"),
        ("eval_musique_ans", "MuSiQue"),
        ("eval_twowiki", "2Wiki"),
        ("eval_twowiki_confirm", "2Wiki-C"),
    ]
    policies = [
        ("ft_indep_k2", "ft k=2", SLATE, -0.26),
        ("cond_dual_adaptive", "Dual", STEEL, -0.09),
        ("cond_dual_joint_conflict", "JC", NAVY, 0.08),
        ("cond_dual_errpref_perm_adaptive", "+EP", TEAL, 0.25),
    ]
    for s_idx, (sp, _) in enumerate(splits):
        # Oracle horizontal reference tick
        oq = r1[sp]["gold_oracle"]["em"] * 100
        ol = r2[sp]["gold_oracle"]["em"] * 100
        ax1.plot([s_idx - 0.34, s_idx + 0.34], [oq, oq], color="#B45309", lw=0.95, ls=":", zorder=1)
        ax1.plot([s_idx - 0.34, s_idx + 0.34], [ol, ol], color="#D97706", lw=0.95, ls="--", zorder=1)
        for pk, plbl, col, dx in policies:
            xv = s_idx + dx
            yq = r1[sp][pk]["em"] * 100
            yl = r2[sp][pk]["em"] * 100
            # Slight horizontal dodge so close Qwen/Llama pairs never mask each other
            xq, xl = xv - 0.036, xv + 0.036
            ax1.plot([xq, xl], [yq, yl], color=col, lw=1.1, alpha=0.82, zorder=2)
            ax1.scatter([xq], [yq], s=22, facecolor=col, edgecolor="white", lw=0.35, zorder=4)
            ax1.scatter([xl], [yl], s=24, facecolor="white", edgecolor=col, lw=1.05, zorder=5)

    for sep in [0.5, 1.5, 2.5]:
        ax1.axvline(sep, color="#E2E8F0", lw=0.65, zorder=0)

    # Compact key annotations (>=7.5 pt, unambiguous 4-hop ΔEM scope)
    ax1.annotate("62.4 vs 62.6", xy=(0.286, 62.4), xytext=(0.12, 69.2),
                 ha="center", fontsize=7.5, fontweight="bold", color=TEAL_TXT,
                 arrowprops=dict(arrowstyle="->", color=TEAL_TXT, lw=0.65))
    ax1.text(2.08, 66.2, "4h ΔEM\nL +8.2 pp", ha="center", va="bottom", fontsize=7.5, color=NAVY, fontweight="bold")
    ax1.text(3.04, 67.5, "4h ΔEM\nQ+5.3, L+6.0", ha="center", va="bottom", fontsize=7.5, color=NAVY, fontweight="bold")

    ax1.set_xticks(range(len(splits)))
    ax1.set_xticklabels([s[1] for s in splits], fontsize=7.8, fontweight="bold")
    ax1.set_ylabel("Exact Match (%)")
    ax1.set_xlim(-0.46, 3.46)
    ax1.set_ylim(24, 78)
    style_ax(ax1)
    ax1.set_title("(a) Cross-family readers (EM)", pad=32)

    leg_a = [
        Line2D([0], [0], marker="o", color="w", mfc=SLATE, ms=4.5, label="ft k=2"),
        Line2D([0], [0], marker="o", color="w", mfc=STEEL, ms=4.5, label="Dual"),
        Line2D([0], [0], marker="o", color="w", mfc=NAVY, ms=4.5, label="JC"),
        Line2D([0], [0], marker="o", color="w", mfc=TEAL, ms=4.5, label="+EP"),
        Line2D([0], [0], marker="o", color="w", mfc=INK, ms=4.5, label="Qwen"),
        Line2D([0], [0], marker="o", color="w", mfc="white", mec=INK, mew=1.0, ms=4.5, label="Llama"),
        Line2D([0], [0], color="#B45309", lw=1.0, ls=":", label="Q gold"),
        Line2D([0], [0], color="#D97706", lw=1.0, ls="--", label="L gold"),
    ]
    ax1.legend(handles=leg_a, loc="lower center", bbox_to_anchor=(0.48, 1.005),
               ncol=4, fontsize=7.5, frameon=False, columnspacing=0.4, handlelength=0.95, handletextpad=0.25)

    # Panel (b): 360x6 Counterfactual Evidence Interventions
    conds = [
        ("no_evidence", "No\nev."),
        ("dual_early_stop", "Early\nstop"),
        ("dual_continued_k5", "Cont.\nk=5"),
        ("gold_full", "Gold\nfull"),
        ("gold_minus_one", "Gold\n−1"),
        ("gold_swapped_distractor", "Gold\nswap"),
    ]
    iv_splits = [
        ("eval_hotpot", "Hotpot", NAVY, "o"),
        ("eval_musique_ans", "MuSiQue", AMBER, "^"),
        ("eval_twowiki", "2Wiki 4h", TEAL, "s"),
    ]
    cx = np.arange(len(conds))
    for spk, slbl, col, mk in iv_splits:
        ys = [iv[spk]["ems"][ck] * 100 for ck, _ in conds]
        ax2.plot(cx, ys, color=col, linewidth=1.5, marker=mk, markersize=4.8,
                 markeredgecolor="white", markeredgewidth=0.4, label=slbl, zorder=4)

    ax2.axvspan(0.55, 2.45, color="#F1F5F9", alpha=0.85, zorder=0)
    ax2.axvspan(2.55, 5.45, color="#FEF3EC", alpha=0.60, zorder=0)
    ax2.text(1.5, 73.5, "Stop perturb.", ha="center", va="center", fontsize=7.5, color="#475569", style="italic")
    ax2.text(4.0, 73.5, "Gold perturb.", ha="center", va="center", fontsize=7.5, color=AMBER_TXT, style="italic")

    ax2.annotate("+2.7 pp", xy=(2, iv["eval_twowiki"]["ems"]["dual_continued_k5"] * 100),
                 xytext=(-2, 11), textcoords="offset points", ha="center",
                 fontsize=7.5, fontweight="bold", color=TEAL_TXT)
    ax2.annotate("−21 pp", xy=(5, iv["eval_hotpot"]["ems"]["gold_swapped_distractor"] * 100),
                 xytext=(-14, -18), textcoords="offset points", ha="center",
                 fontsize=7.5, fontweight="bold", color=NAVY,
                 arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.65))
    ax2.annotate("−20 pp", xy=(5, iv["eval_musique_ans"]["ems"]["gold_swapped_distractor"] * 100),
                 xytext=(-12, -16), textcoords="offset points", ha="center",
                 fontsize=7.5, fontweight="bold", color=AMBER_TXT,
                 arrowprops=dict(arrowstyle="->", color=AMBER_TXT, lw=0.65))

    ax2.set_xticks(cx)
    ax2.set_xticklabels([c[1] for c in conds], fontsize=7.5)
    ax2.set_ylabel("Qwen2.5-7B EM (%)")
    ax2.set_ylim(-2, 78)
    style_ax(ax2)
    ax2.set_title("(b) Evidence interventions (360×6)", pad=32)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.48, 1.005), ncol=3,
               fontsize=7.5, frameon=False, columnspacing=0.65, handlelength=1.1, handletextpad=0.3)

    save_fig(fig, "fig_intervention_readers.png")


def fig5_recovery_funnel():
    """Fig 8: 4-stage recovery funnel separated from Overall EM + Calls vs EM (6.30 x 3.10 in)."""
    rf = load_json("recovery_funnel_full.json")
    r1 = load_json("reader_summary.json")["results"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(PAGE_W, 3.10),
        gridspec_kw={"width_ratios": [1.12, 1.0], "wspace": 0.28,
                     "left": 0.078, "right": 0.985, "top": 0.78, "bottom": 0.19},
    )

    stages = [
        ("triggered_rate", "Trig."),
        ("bm25_hit_rate", "BM25\nhit"),
        ("selected_removed_gold_rate", "Sel."),
        ("full_chain_complete_rate", "Full\nchain"),
    ]
    pol_cfg = [
        ("oracle_retrieval", "Oracle", SLATE, "--", "D"),
        ("sufficiency_triggered", "Suff.", NAVY, "-", "o"),
        ("joint_conflict_triggered", "JC", TEAL, "-", "s"),
        ("gain_triggered", "Gain", AMBER, ":", "^"),
    ]
    sx = np.arange(len(stages))
    em_x = 4.30  # Visually separated standalone column for unconditional EM
    pol_dx = {
        "oracle_retrieval": -0.24,
        "sufficiency_triggered": -0.08,
        "joint_conflict_triggered": 0.08,
        "gain_triggered": 0.24,
    }
    for pk, plbl, col, ls, mk in pol_cfg:
        yh = [rf["eval_hotpot"][pk]["recoverable_missing"][sk] * 100 for sk, _ in stages]
        ym = [rf["eval_musique_ans"][pk]["recoverable_missing"][sk] * 100 for sk, _ in stages]
        ax1.plot(sx - 0.04, yh, color=col, linestyle=ls, linewidth=1.4, marker=mk, ms=4.5,
                 markeredgecolor="white", zorder=4, label=plbl)
        ax1.plot(sx + 0.04, ym, color=col, linestyle=ls, linewidth=1.1, marker=mk, ms=4.0,
                 mfc="white", mec=col, mew=1.0, alpha=0.9, zorder=3)
        # Standalone unlinked EM markers, dodged by policy so identical EM (23.2%) stay distinct!
        em_h = rf["eval_hotpot"][pk]["recoverable_missing"]["reader_em_rate"] * 100
        em_m = rf["eval_musique_ans"][pk]["recoverable_missing"]["reader_em_rate"] * 100
        ex = em_x + pol_dx[pk]
        ax1.scatter([ex], [em_h], marker=mk, s=26, color=col, edgecolor="white", zorder=5)
        ax1.scatter([ex], [em_m], marker=mk, s=24, facecolor="white", edgecolor=col, lw=1.0, zorder=4)

    ax1.axvline(3.55, color="#94A3B8", linestyle="--", linewidth=0.8, zorder=1)
    ax1.text(1.5, 67.8, "Filled: Hotpot · Hollow: MuSiQue", ha="center", va="top",
             fontsize=7.5, color=SLATE, style="italic")

    ax1.set_xticks([0, 1, 2, 3, em_x])
    ax1.set_xticklabels([s[1] for s in stages] + ["EM\n(uncond.)"], fontsize=7.5)
    ax1.set_ylabel("Missing-item rate (%)")
    ax1.set_xlim(-0.35, 4.82)
    ax1.set_ylim(-2, 72)
    style_ax(ax1)
    ax1.set_title("(a) Recovery funnel & EM (n=250)", pad=24)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.005), ncol=4,
               fontsize=7.5, frameon=False, columnspacing=0.6, handlelength=1.2, handletextpad=0.3)

    # Panel (b): Decluttered Calls vs EM (Never = dark hollow circle; gray diamonds = random)
    all_pols = [
        ("never_retrieve", "Never", "white", "o"),
        ("gain_triggered", "Gain", "#B5838D", "v"),
        ("random_matched_mix", "", LIGHT_GRAY, "d"),
        ("random_matched_ans", "", "#94A3B8", "D"),
        ("sufficiency_triggered", "Suff.", NAVY, "s"),
        ("joint_conflict_triggered", "JC", TEAL, "P"),
        ("always_retrieve", "Always", AMBER, "^"),
        ("oracle_retrieval", "Oracle", GOLD, "*"),
    ]
    for spk, col_sp in [("eval_hotpot", NAVY), ("eval_musique_ans", AMBER)]:
        for pk, lbl, pcol, mk in all_pols:
            rk = "rec_" + pk
            em = r1[spk][rk]["em"] * 100
            calls = r1[spk][rk]["avg_calls"]
            sz = 68 if pk == "oracle_retrieval" else (46 if lbl else 30)
            ec = INK if pk in ("never_retrieve", "sufficiency_triggered", "joint_conflict_triggered", "oracle_retrieval") else "white"
            ax2.scatter([calls], [em], s=sz, marker=mk, facecolor=pcol, edgecolor=ec, linewidth=0.9 if pk == "never_retrieve" else 0.7, zorder=5)
            if lbl:
                if spk == "eval_hotpot":
                    offs = {
                        "never_retrieve": (14, -15), "gain_triggered": (-2, -20),
                        "sufficiency_triggered": (-22, -6), "joint_conflict_triggered": (14, -14),
                        "always_retrieve": (16, 4), "oracle_retrieval": (-12, 13),
                    }
                else:
                    offs = {
                        "never_retrieve": (-4, 12), "gain_triggered": (0, -13),
                        "sufficiency_triggered": (0, -13), "joint_conflict_triggered": (15, 3),
                        "always_retrieve": (-2, -13), "oracle_retrieval": (-17, 7),
                    }
                ox, oy = offs[pk]
                ax2.annotate(
                    lbl, xy=(calls, em), xytext=(ox, oy), textcoords="offset points",
                    fontsize=7.5, ha="center", va="center", color=INK,
                    fontweight="bold" if pk in ("sufficiency_triggered", "joint_conflict_triggered") else "normal",
                )
        ax2.plot([r1[spk]["rec_never_retrieve"]["avg_calls"],
                  r1[spk]["rec_sufficiency_triggered"]["avg_calls"],
                  r1[spk]["rec_always_retrieve"]["avg_calls"]],
                 [r1[spk]["rec_never_retrieve"]["em"] * 100,
                  r1[spk]["rec_sufficiency_triggered"]["em"] * 100,
                  r1[spk]["rec_always_retrieve"]["em"] * 100],
                 color=col_sp, linestyle="--", linewidth=0.85, alpha=0.55, zorder=2)

    ax2.text(68, 58.6, "HotpotQA", fontsize=7.6, color=NAVY, fontweight="bold", ha="center")
    ax2.text(114, 37.3, "MuSiQue-Ans", fontsize=7.6, color=AMBER_TXT, fontweight="bold", ha="center")
    ax2.set_xlabel("Encoder calls / answerable q.")
    ax2.set_ylabel("Qwen2.5-7B EM (%)")
    ax2.set_xlim(14, 156)
    ax2.set_ylim(23.5, 61.5)
    style_ax(ax2, grid_axis="both")
    ax2.set_title("(b) Calls vs. EM (diamonds: random)", pad=24)

    save_fig(fig, "fig_recovery_funnel.png")


def main():
    fig1_regret_ablation()
    fig4_threshold_calibration()
    fig2_pareto_pruning()
    fig3_intervention_readers()
    fig5_recovery_funnel()
    print("ALL 5 EXP-V3 DATA FIGURES GENERATED.")


if __name__ == "__main__":
    main()
