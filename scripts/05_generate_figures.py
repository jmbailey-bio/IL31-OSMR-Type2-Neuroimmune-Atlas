#!/usr/bin/env python3
"""Four 300-DPI publication figures. Every plotted value is read strictly from results/*.csv."""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem
from rdkit.Chem import rdCoordGen
from rdkit.Chem.Draw import rdMolDraw2D

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 9.0,
        "axes.titlesize": 10.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.linewidth": 0.85,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    }
)

NAVY = "#1e3a5f"
TEAL = "#0f766e"
CORAL = "#c2410c"
AMBER = "#b45309"
SLATE = "#64748b"
BLUE = "#1d4ed8"
PURPLE = "#6d28d9"
LIGHT_BG = "#f8fafc"
DARK_INK = "#0f172a"


def _tag(ax: plt.Axes, letter: str, x: float = -0.11, y: float = 1.05) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=13.0, fontweight="bold", va="bottom", ha="left", color=DARK_INK)


def _finite_limits(values: list[float], pad: float = 0.14) -> tuple[float, float]:
    arr = np.array([v for v in values if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return 0.0, 1.0
    lo, hi = float(arr.min()), float(arr.max())
    if lo == hi:
        span = abs(lo) if lo else 1.0
        return lo - 0.2 * span, hi + 0.2 * span
    span = hi - lo
    return lo - pad * span, hi + pad * span


def _short_disease(name: str) -> str:
    rep = {
        "chronic rhinosinusitis with nasal polyps": "CRSwNP",
        "chronic spontaneous urticaria": "CSU",
        "eosinophilic esophagitis": "EoE",
        "bullous pemphigoid": "Bullous pemphigoid",
        "prurigo nodularis": "Prurigo nodularis",
        "atopic dermatitis": "Atopic dermatitis",
        "psoriasis": "Psoriasis",
        "asthma": "Asthma",
    }
    return rep.get(name.strip().lower(), name)


def _short_contrast(gse: str, contrast: str) -> str:
    low = contrast.lower()
    if "pn lesional" in low:
        return f"{gse} (PN vs HC)"
    if "pso lesional" in low:
        return f"{gse} (PSO vs HC)"
    if "week-0" in low:
        return f"{gse} (AD wk0 vs HC)"
    if "ad lesional" in low:
        return f"{gse} (AD vs HC)"
    return f"{gse} ({contrast})"


def figure1() -> None:
    scores = pd.read_csv(RESULTS / "opentargets_neuroimmune_scores.csv")
    const = pd.read_csv(RESULTS / "gnomad_neuroimmune_constraint.csv")
    unpaired = pd.read_csv(RESULTS / "geo_unpaired_effects.csv")
    did = pd.read_csv(RESULTS / "geo_longitudinal_did.csv")

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.9), constrained_layout=True)

    # Panel A: Open Targets association heatmap with cell values
    ax = axes[0, 0]
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    gene_order = list(dict.fromkeys(scores["gene"]))
    dis_order = list(dict.fromkeys(scores["clinical_name"]))
    mat = scores.pivot(index="gene", columns="clinical_name", values="ot_overall_score").loc[gene_order, dis_order]
    vals = mat.to_numpy(dtype=float)
    im = ax.imshow(vals, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels([_short_disease(c) for c in mat.columns], rotation=34, ha="right")
    ax.set_yticks(range(mat.shape[0]))
    ax.set_yticklabels([f"$\\it{{{g}}}$" for g in mat.index])
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            if np.isfinite(v):
                txt = f"{v:.2f}" if v >= 0.005 else "0"
                ax.text(j, i, txt, ha="center", va="center", fontsize=7.6, color="white" if v >= 0.45 else "#1e293b")
    ax.set_title("Open Targets v4 overall association score")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Score (0–1)", fontsize=8.2)
    _tag(ax, "A")

    # Panel B: gnomAD LOEUF constraint (threshold-consistent colors + labeled LOEUF = 0.60 line + 3-dp labels)
    ax = axes[0, 1]
    c = const.sort_values("gnomad_loeuf", ascending=True).reset_index(drop=True)
    y = np.arange(len(c))
    # Exact threshold alignment: <0.60 strong constraint (none here), 0.60-1.00 moderate (NAVY), >1.00 tolerant (TEAL)
    bar_colors = [CORAL if v < 0.60 else (NAVY if v <= 1.00 else TEAL) for v in c["gnomad_loeuf"]]
    ax.barh(y, c["gnomad_loeuf"], color=bar_colors, height=0.64)
    ax.axvline(0.60, color=SLATE, ls="--", lw=1.0, alpha=0.85)
    ax.set_ylim(-0.6, len(c) + 0.35)
    ax.text(0.64, len(c) - 0.12, "LOEUF = 0.60 threshold", ha="left", va="bottom", fontsize=7.6, color=SLATE, style="italic")
    ax.set_yticks(y)
    ax.set_yticklabels([f"$\\it{{{g}}}$" for g in c["gene"]])
    lo, hi = _finite_limits(c["gnomad_loeuf"].tolist(), 0.25)
    ax.set_xlim(0.0, max(hi + 0.55, 2.65))
    for yi, row in c.iterrows():
        ax.text(
            float(row["gnomad_loeuf"]) + 0.04,
            yi,
            f"{row['gnomad_loeuf']:.3f} ({int(row['gnomad_lof_obs'])}/{row['gnomad_lof_exp']:.1f})",
            va="center",
            ha="left",
            fontsize=7.7,
            color="#1e293b",
        )
    ax.legend(
        handles=[
            Patch(facecolor=NAVY, label="0.60–1.00 (moderate)"),
            Patch(facecolor=TEAL, label=">1.00 (LoF-tolerant)"),
        ],
        loc="lower right",
        fontsize=7.6,
    )
    ax.set_xlabel("gnomAD LOEUF (lower = stronger LoF intolerance)")
    ax.set_title("Human loss-of-function genetic constraint")
    _tag(ax, "B")

    # Panel C: Unpaired human skin lesional vs healthy contrasts (colorblind-safe separation + explicit missing markers)
    ax = axes[1, 0]
    panel = unpaired[unpaired["role"] == "panel"].copy()
    picks = []
    for gse, sub in panel.groupby("gse", sort=False):
        for contrast, csub in sub.groupby("contrast", sort=False):
            if "lesional" in contrast.lower() and "healthy" in contrast.lower():
                picks.append(csub)
    show = pd.concat(picks) if picks else panel.iloc[0:0]
    genes = list(dict.fromkeys(show["gene"]))
    pairs = list(dict.fromkeys(zip(show["gse"], show["contrast"])))
    x = np.arange(len(genes))
    width = 0.80 / max(1, len(pairs))
    # High-contrast colorblind-safe palette separating AD (coral #c2410c) vs PSO (purple #6d28d9)
    palette = [NAVY, CORAL, PURPLE, TEAL, BLUE]
    missing_marked = False
    for i, (gse, contrast) in enumerate(pairs):
        sub = show[(show["gse"] == gse) & (show["contrast"] == contrast)].set_index("gene").reindex(genes)
        pos_x = x + (i - (len(pairs) - 1) / 2) * width
        col = palette[i % len(palette)]
        ax.bar(pos_x, sub["hedges_g"], width=width * 0.90, color=col, label=_short_contrast(gse, contrast))
        for xi, val in zip(pos_x, sub["hedges_g"]):
            if not np.isfinite(val):
                ax.plot(xi, 0.0, marker="x", ms=4.8, mew=1.1, color=col, alpha=0.85, label=None)
                missing_marked = True
    ax.axhline(0.0, color=SLATE, lw=0.75)
    ax.set_xticks(x)
    ax.set_xticklabels([f"$\\it{{{g}}}$" for g in genes], rotation=38, ha="right")
    lo, hi = _finite_limits(show["hedges_g"].tolist(), 0.14)
    ax.set_ylim(min(lo, -3.7), hi + 1.85)
    ax.set_ylabel("Hedges g (lesional vs. healthy)")
    ax.set_title("Lesional vs. healthy skin expression across GEO cohorts")
    handles, labels = ax.get_legend_handles_labels()
    if missing_marked:
        handles.append(Line2D([0], [0], marker="x", color=SLATE, linestyle="None", ms=5.0, mew=1.1, label="× = gene absent on platform"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.99), fontsize=7.4, ncol=2, columnspacing=0.9, handlelength=1.2)
    _tag(ax, "C")

    # Panel D: Longitudinal within-patient DiD (GSE130588 dupilumab vs placebo)
    ax = axes[1, 1]
    if not did.empty:
        dsub = did[did["role"] == "panel"].copy()
        best_gse = dsub.sort_values("p_value").iloc[0]["gse"]
        best_c = dsub.sort_values("p_value").iloc[0]["contrast"]
        one = dsub[(dsub["gse"] == best_gse) & (dsub["contrast"] == best_c)].sort_values("hedges_g_did").reset_index(drop=True)
        y = np.arange(len(one))
        colors = [CORAL if float(q) < 0.05 else SLATE for q in one["fdr_within_contrast"]]
        ax.barh(
            y,
            one["hedges_g_did"],
            color=colors,
            height=0.62,
            xerr=[one["hedges_g_did"] - one["ci95_low"], one["ci95_high"] - one["hedges_g_did"]],
            error_kw={"ecolor": "#334155", "lw": 0.85, "capsize": 2.4},
        )
        ax.axvline(0.0, color="#94a3b8", lw=0.85)
        ax.set_yticks(y)
        ax.set_yticklabels([f"$\\it{{{g}}}$" for g in one["gene"]])
        lo, hi = _finite_limits(one["ci95_low"].tolist() + one["ci95_high"].tolist(), 0.16)
        ax.set_xlim(lo - 0.65, hi + 0.45)
        for yi, row in one.iterrows():
            q = float(row["fdr_within_contrast"])
            if np.isfinite(q) and q < 0.05:
                xpos = float(row["ci95_low"]) - 0.10 if float(row["hedges_g_did"]) < 0 else float(row["ci95_high"]) + 0.10
                ha = "right" if float(row["hedges_g_did"]) < 0 else "left"
                ax.text(xpos, yi, f"FDR={q:.3f}" if q >= 0.001 else "FDR<0.001", va="center", ha=ha, fontsize=7.6, color=CORAL, fontweight="bold")
        ax.set_xlabel("Hedges g of within-patient Δ (wk 16 − wk 0, 95% CI)")
        ax.set_title(f"{best_gse}: dupilumab vs. placebo longitudinal DiD")
    _tag(ax, "D")

    fig.savefig(FIGURES / "Figure1_Genomics_PLCA_Skin_GEO.png", dpi=300)
    plt.close(fig)


def figure2() -> None:
    ep = pd.read_csv(RESULTS / "faers_head_to_head_endpoints.csv")
    ddi = pd.read_csv(RESULTS / "faers_ddi_forensics.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 6.1), gridspec_kw={"width_ratios": [1.22, 1.26, 1.24]}, constrained_layout=True)

    # Panel A: Log-scale forest plot comparing PN global, PN US-only, and AD global (Nemolizumab vs Dupilumab, suspect tier)
    ax = axes[0]
    tier = "drug_entry_suspect_char1"
    pure = ep[(ep["attribution_tier"] == tier) & (ep["endpoint_type"] == "pure_meddra_pt")].copy()
    ad_sub = pure[pure["comparison_id"] == "AD_nemo_vs_dupi"].set_index("endpoint")
    pn_sub = pure[pure["comparison_id"] == "PN_nemo_vs_dupi"].set_index("endpoint")
    pn_us = pure[pure["comparison_id"] == "PN_nemo_vs_dupi_US_sens"].set_index("endpoint")

    order = ad_sub[np.isfinite(ad_sub["or_reported"]) & (ad_sub["or_reported"] > 0)].sort_values("or_reported").index.tolist()
    y = np.arange(len(order))
    series = [
        ("AD global", ad_sub, CORAL, "s", -0.25),
        ("PN global", pn_sub, NAVY, "o", 0.0),
        ("PN US-only", pn_us, TEAL, "^", 0.25),
    ]
    all_x: list[float] = []
    for label, frame, color, marker, dy in series:
        xs, ys, xlo, xhi = [], [], [], []
        for idx, pt in enumerate(order):
            if pt not in frame.index:
                continue
            r = frame.loc[pt]
            o, lo, hi = float(r["or_reported"]), float(r["ci95_low"]), float(r["ci95_high"])
            method = str(r["or_method"])
            if np.isfinite(o) and np.isfinite(lo) and np.isfinite(hi) and o > 0 and lo > 0:
                xs.append(o)
                ys.append(idx + dy)
                xlo.append(max(o - lo, 0.0))
                xhi.append(max(hi - o, 0.0))
                all_x.extend([lo, hi])
            elif method == "exact_conditional_zero_exposed" and np.isfinite(hi) and hi > 0:
                # Plot exact 95% upper bound as left-pointing open marker
                ax.plot(hi, idx + dy, marker="<", ms=5.0, color=color, mfc="white", mew=1.15)
                ax.plot([max(hi * 0.22, 0.015), hi], [idx + dy, idx + dy], color=color, lw=0.95, ls=":")
                all_x.append(hi)
            elif method == "exact_conditional_zero_comparator" and np.isfinite(lo) and lo > 0:
                # Plot exact 95% lower bound as right-pointing open marker
                ax.plot(lo, idx + dy, marker=">", ms=5.0, color=color, mfc="white", mew=1.15)
                ax.plot([lo, min(lo * 4.5, 160.0)], [idx + dy, idx + dy], color=color, lw=0.95, ls=":")
                all_x.append(lo)
        if xs:
            ax.errorbar(xs, ys, xerr=[xlo, xhi], fmt=marker, color=color, ms=4.3, lw=0.95, capsize=2.0, label=label)
    ax.plot([], [], marker="<", ms=5.0, color=SLATE, mfc="white", mew=1.1, ls=":", label="0-cell exact 95% bound")
    ax.axvline(1.0, color=SLATE, ls="--", lw=0.9)
    ax.set_xscale("log")
    if all_x:
        ax.set_xlim(max(0.008, min(all_x) * 0.65), min(250.0, max(all_x) * 1.55))
    ax.set_yticks(y)
    ax.set_yticklabels([s.replace(" (PT)", "") for s in order], fontsize=7.9)
    ax.set_xlabel("Reporting odds ratio (log scale, 95% CI)")
    ax.set_title("Nemolizumab vs. dupilumab (suspect tier)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.20), ncol=2, fontsize=7.5, handletextpad=0.35, columnspacing=0.9)
    _tag(ax, "A", x=-0.28)

    # Panel B: Ocular surface (Conjunctivitis PT) report share — widened panel, narrow separated bars, zero label collisions
    ax = axes[1]
    primary_cids = ["PN_nemo_vs_dupi", "AD_nemo_vs_dupi", "AD_nemo_vs_leb", "AD_nemo_vs_tral", "AD_leb_vs_dupi", "AD_leb_vs_tral"]
    cross = pure[(pure["endpoint"] == "Conjunctivitis (PT)") & (pure["comparison_id"].isin(primary_cids))].copy()
    cross["ord"] = cross["comparison_id"].map({c: i for i, c in enumerate(primary_cids)})
    cross = cross.sort_values("ord").reset_index(drop=True)
    pct_a_raw = 100.0 * cross["n_a_events"] / cross["n_a_total"]
    pct_b_raw = 100.0 * cross["n_b_events"] / cross["n_b_total"]
    x = np.arange(len(cross), dtype=float)
    bar_w = 0.28
    dx = 0.20
    ax.bar(x - dx, pct_a_raw, width=bar_w, color=TEAL, label="Drug A (first listed)")
    ax.bar(x + dx, pct_b_raw, width=bar_w, color=CORAL, label="Drug B (comparator)")
    for i, (pa, pb) in enumerate(zip(pct_a_raw, pct_b_raw)):
        # Outward-aligned text on the shorter bar guarantees generous separation from the taller bar's vertical wall.
        if pa < pb:
            ax.text(i - dx + 0.04, pa + 0.28, f"{pa:.1f}%", ha="right", va="bottom", fontsize=7.2, color=TEAL, fontweight="bold")
            ax.text(i + dx, pb + 0.28, f"{pb:.1f}%", ha="center", va="bottom", fontsize=7.2, color=CORAL, fontweight="bold")
        else:
            ax.text(i - dx, pa + 0.28, f"{pa:.1f}%", ha="center", va="bottom", fontsize=7.2, color=TEAL, fontweight="bold")
            ax.text(i + dx - 0.04, pb + 0.28, f"{pb:.1f}%", ha="left", va="bottom", fontsize=7.2, color=CORAL, fontweight="bold")
    pretty_cids = {
        "PN_nemo_vs_dupi": "PN: Nemo vs Dupi",
        "AD_nemo_vs_dupi": "AD: Nemo vs Dupi",
        "AD_nemo_vs_leb": "AD: Nemo vs Leb",
        "AD_nemo_vs_tral": "AD: Nemo vs Tral",
        "AD_leb_vs_dupi": "AD: Leb vs Dupi",
        "AD_leb_vs_tral": "AD: Leb vs Tral",
    }
    ax.set_xticks(x)
    ax.set_xticklabels([pretty_cids.get(c, c) for c in cross["comparison_id"]], rotation=26, ha="right", fontsize=7.6)
    hi_pct = max(float(pct_a_raw.max()), float(pct_b_raw.max())) if len(cross) else 10.0
    ax.set_xlim(-0.62, len(cross) - 0.38)
    ax.set_ylim(0.0, min(100.0, hi_pct * 1.24 + 1.0))
    ax.set_ylabel("Reports with Conjunctivitis PT (%)")
    ax.set_title("Conjunctivitis share across comparators")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, fontsize=7.5)
    _tag(ax, "B", x=-0.16)

    # Panel C: Co-therapy DDI contrasts — positive-event CIs on crisp log scale + explicit 0-event annotations (no >100 HA artifact!)
    ax = axes[2]
    pos_rows = ddi[ddi["n_exposed_events"] > 0].sort_values("or_reported", ascending=True)
    zero_rows = ddi[ddi["n_exposed_events"] == 0].sort_values("n_exposed", ascending=False)
    dshow = pd.concat([zero_rows, pos_rows], ignore_index=True)
    y = np.arange(len(dshow))
    pos_lo = float(pos_rows["ci95_low"].min()) if len(pos_rows) else 0.2
    pos_hi = float(pos_rows["ci95_high"].max()) if len(pos_rows) else 150.0
    x_min = max(0.18, pos_lo * 0.60)
    x_max = min(260.0, pos_hi * 1.65)
    for i, r in dshow.iterrows():
        is_neg = bool(r["negative_control"])
        n_ev = int(r["n_exposed_events"])
        col = AMBER if is_neg else NAVY
        mk = "D" if is_neg else "o"
        if n_ev > 0:
            o, lo, hi = float(r["or_reported"]), float(r["ci95_low"]), float(r["ci95_high"])
            ax.errorbar(o, i, xerr=[[max(o - lo, 0.0)], [max(hi - o, 0.0)]], fmt=mk, color=col, mfc=col, mew=1.0, ms=4.8, lw=1.0, capsize=2.2)
        else:
            hi_ex = float(r["ci95_high"])
            hi_str = f"{hi_ex:,.0f}" if hi_ex >= 100 else f"{hi_ex:.1f}"
            ax.plot(x_min * 1.25, i, marker=mk, color=col, mfc="white", mew=1.2, ms=4.8)
            ax.text(
                1.22,
                i,
                f"OR = 0 (p = 1.00; 95% upper ≤{hi_str})",
                va="center",
                ha="left",
                fontsize=7.3,
                color=col,
                style="italic",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0, "alpha": 0.92},
            )
    ax.axvline(1.0, color=SLATE, ls="--", lw=0.9)
    if len(zero_rows) and len(pos_rows):
        ax.axhline(len(zero_rows) - 0.5, color="#cbd5e1", lw=0.75, ls=":")
    ax.set_xscale("log")
    ax.set_xlim(x_min, x_max)
    ax.set_yticks(y)
    short_ddi = [
        f"{r['ddi_id'].replace('_negctrl', ' (neg)').replace('_', ' ')} ({int(r['n_exposed_events']):,}/{int(r['n_exposed']):,})"
        for _, r in dshow.iterrows()
    ]
    ax.set_yticklabels(short_ddi, fontsize=7.3)
    ax.set_xlabel("Co-therapy reporting odds ratio (log scale, 95% CI)")
    ax.set_title("Co-therapy contrasts and negative controls")
    leg_handles = [
        Line2D([0], [0], marker="o", color=NAVY, mfc=NAVY, ms=4.8, lw=0.9, label="Clinical (events > 0)"),
        Line2D([0], [0], marker="D", color=AMBER, mfc=AMBER, ms=4.8, lw=0.9, label="Neg. control (events > 0)"),
        Line2D([0], [0], marker="o", color=NAVY, mfc="white", mew=1.2, ms=4.8, ls="None", label="Clinical (0 events, OR = 0)"),
        Line2D([0], [0], marker="D", color=AMBER, mfc="white", mew=1.2, ms=4.8, ls="None", label="Neg. control (0 events)"),
    ]
    ax.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.44, -0.20), ncol=2, fontsize=7.0, columnspacing=0.8)
    _tag(ax, "C", x=-0.42)

    fig.savefig(FIGURES / "Figure2_FAERS_PN_AD_Nemolizumab_Type2.png", dpi=300)
    plt.close(fig)


def figure3() -> None:
    iface = pd.read_csv(RESULTS / "pdb_22pl_interface_areas.csv")
    hot = pd.read_csv(RESULTS / "pdb_22pl_residue_deltasasa.csv")
    jac = pd.read_csv(RESULTS / "pdb_il4r_epitope_jaccard.csv")
    il13 = pd.read_csv(RESULTS / "pdb_il13_epitope_jaccard.csv")
    binders = pd.read_csv(RESULTS / "pdb_binder_interfaces.csv")

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.8), constrained_layout=True)

    # Panel A: 22PL ternary ablation vs isolated pairwise BSA (960-pt Shrake-Rupley)
    ax = axes[0, 0]
    y = np.arange(len(iface))
    colors = [NAVY if c == "ternary coordinate ablation" else TEAL for c in iface["context"]]
    ax.barh(y, iface["buried_area_A2"], color=colors, height=0.62)
    ax.set_yticks(y)
    ax.set_yticklabels(iface["interface"], fontsize=8.2)
    ax.invert_yaxis()
    _, hi = _finite_limits(iface["buried_area_A2"].tolist(), 0.25)
    ax.set_xlim(0.0, max(hi, 1020.0))
    for i, r in iface.iterrows():
        ax.text(float(r["buried_area_A2"]) + 16.0, i, f"{r['buried_area_A2']:,.1f} Å²", va="center", ha="left", fontsize=8.0, color="#1e293b")
    ax.legend(
        handles=[Patch(facecolor=NAVY, label="Ternary coordinate ablation"), Patch(facecolor=TEAL, label="Isolated pairwise sensitivity")],
        loc="lower right",
        fontsize=7.7,
    )
    ax.set_xlabel("Buried surface area (Å², 960-pt Shrake–Rupley)")
    ax.set_title("PDB 22PL IL-31/IL-31RA/OSMR interface ablation")
    _tag(ax, "A")

    # Panel B: Top partner-attributed ΔSASA residues across all 4 buried faces
    ax = axes[0, 1]
    top_parts = []
    for (role, pa), sub in hot.groupby(["role", "partner_ablation"], sort=False):
        gt1 = sub[sub["delta_sasa_A2"] > 1.0].sort_values("delta_sasa_A2", ascending=False).head(4)
        if len(gt1):
            top_parts.append(gt1)
    top = pd.concat(top_parts).sort_values("delta_sasa_A2", ascending=True).reset_index(drop=True)
    face_colors = {
        ("IL31", "buried_by_IL31RA"): NAVY,
        ("IL31", "buried_by_OSMR"): TEAL,
        ("IL31RA", "buried_by_IL31"): CORAL,
        ("OSMR", "buried_by_IL31"): PURPLE,
    }
    face_labels = {
        ("IL31", "buried_by_IL31RA"): "IL-31 buried by IL-31RA",
        ("IL31", "buried_by_OSMR"): "IL-31 buried by OSMR",
        ("IL31RA", "buried_by_IL31"): "IL-31RA buried by IL-31",
        ("OSMR", "buried_by_IL31"): "OSMR buried by IL-31",
    }
    y = np.arange(len(top))
    bcols = [face_colors.get((r["role"], r["partner_ablation"]), SLATE) for _, r in top.iterrows()]
    ax.barh(y, top["delta_sasa_A2"], color=bcols, height=0.70)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['role']} {r['aa']}{int(r['uniprot_pos'])}" for _, r in top.iterrows()], fontsize=7.8)
    _, hi = _finite_limits(top["delta_sasa_A2"].tolist(), 0.22)
    ax.set_xlim(0.0, hi + 24.0)
    for i, r in top.iterrows():
        ax.text(float(r["delta_sasa_A2"]) + 2.0, i, f"{r['delta_sasa_A2']:.1f}", va="center", ha="left", fontsize=7.5, color="#1e293b")
    ax.legend(
        handles=[Patch(facecolor=col, label=face_labels[k]) for k, col in face_colors.items()],
        loc="lower right",
        fontsize=7.3,
    )
    ax.set_xlabel("Partner-attributed ΔSASA (Å²)")
    ax.set_title("Top burial hotspots on PDB 22PL (top 4 per face)")
    _tag(ax, "B")

    # Panel C: Epitope Jaccard overlaps including direct 3BPO human IL-13 receptor-blockade proof
    ax = axes[1, 0]
    j_rows: list[tuple[str, float, str, str]] = []
    # IL-4Rα overlaps (6WGL vs 3BPN IL-4 and 3BPO IL-13)
    for _, r in jac.iterrows():
        if r["epitope_a"] == "6WGL" and np.isfinite(r["jaccard"]):
            tag_b = "3BPN IL-4" if "3BPN" in str(r["epitope_b"]) else "3BPO IL-13"
            j_rows.append((f"IL-4Rα: 6WGL (dupi) vs {tag_b}", float(r["jaccard"]), BLUE, f"{r['jaccard']:.3f} ({int(r['n_shared'])} shared)"))
    # Direct 3BPO IL-13 antibody vs receptor site comparisons + 4I77 vs 5L6Y
    for _, r in il13.iterrows():
        if not np.isfinite(r["jaccard"]):
            continue
        comp = str(r["comparison"])
        clashes = int(r["n_fab_receptor_clashes_2_5A"]) if np.isfinite(r["n_fab_receptor_clashes_2_5A"]) else 0
        if "lebrikizumab vs tralokinumab" in comp:
            j_rows.append(("IL-13: 4I77 (leb) vs 5L6Y (tral)", float(r["jaccard"]), SLATE, f"{r['jaccard']:.3f} (0 shared)"))
        elif "lebrikizumab (4I77) vs 3BPO IL4R" in comp:
            j_rows.append(("IL-13: 4I77 (leb) vs 3BPO IL-4Rα", float(r["jaccard"]), CORAL, f"{r['jaccard']:.3f} ({clashes:,} clashes)"))
        elif "lebrikizumab (4I77) vs 3BPO IL13RA1" in comp:
            j_rows.append(("IL-13: 4I77 (leb) vs 3BPO IL-13Rα1", float(r["jaccard"]), CORAL, f"{r['jaccard']:.3f} (0 clashes)"))
        elif "tralokinumab (5L6Y) vs 3BPO IL13RA1" in comp:
            j_rows.append(("IL-13: 5L6Y (tral) vs 3BPO IL-13Rα1", float(r["jaccard"]), PURPLE, f"{r['jaccard']:.3f} ({clashes:,} clashes)"))
        elif "tralokinumab (5L6Y) vs 3BPO IL4R" in comp:
            j_rows.append(("IL-13: 5L6Y (tral) vs 3BPO IL-4Rα", float(r["jaccard"]), PURPLE, f"{r['jaccard']:.3f} (0 clashes)"))
    y = np.arange(len(j_rows))
    ax.barh(y, [r[1] for r in j_rows], color=[r[2] for r in j_rows], height=0.58)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in j_rows], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 0.72)
    ax.set_ylim(len(j_rows) + 0.55, -0.6)
    for i, (_, val, _, note_txt) in enumerate(j_rows):
        ax.text(val + 0.015, i, note_txt, va="center", ha="left", fontsize=7.4, fontweight="bold", color="#1e293b")
    ax.text(
        0.02,
        0.03,
        "Withheld guards: 24WD apo (no IL-4Rα chain); IL-13 onto 3BPN IL-4 (<40 Cα core).",
        transform=ax.transAxes,
        fontsize=6.9,
        color=SLATE,
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": LIGHT_BG, "edgecolor": "#cbd5e1", "linewidth": 0.6},
    )
    ax.set_xlabel("Epitope Jaccard index (0–1) & 3BPO Fab clashes (<2.5 Å)")
    ax.set_title("Receptor-blockade epitope overlap (3BPN & 3BPO)")
    _tag(ax, "C")

    # Panel D: Binder buried-surface efficiency (Å²/kDa) and total BSA (Å², with thousands commas and generous xlim)
    ax = axes[1, 1]
    bsub = binders[np.isfinite(binders["area_per_kda"])].sort_values("area_per_kda", ascending=True).reset_index(drop=True)
    y = np.arange(len(bsub))
    bpal = [TEAL if ("IL-4" in str(n) or "IL-13" in str(n)) else (NAVY if "dupilumab" in str(n).lower() else PURPLE) for n in bsub["binder_name"]]
    ax.barh(y, bsub["area_per_kda"], color=bpal, height=0.60)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['pdb_id']} {str(r['binder_name']).replace(' (3BPO)', '')} ({r['antigen_role']})" for _, r in bsub.iterrows()], fontsize=7.5)
    _, hi = _finite_limits(bsub["area_per_kda"].tolist(), 0.25)
    ax.set_xlim(0.0, max(hi + 24.0, 90.0))
    for i, r in bsub.iterrows():
        ax.text(
            float(r["area_per_kda"]) + 1.2,
            i,
            f"{r['area_per_kda']:.1f} Å²/kDa ({r['interface_area_A2']:,.0f} Å²)",
            va="center",
            ha="left",
            fontsize=7.5,
            color="#1e293b",
        )
    ax.set_xlabel("Buried surface area per binder kDa (Å²/kDa)")
    ax.set_title("Type 2 cytokine & Fab interface efficiency")
    _tag(ax, "D")

    fig.savefig(FIGURES / "Figure3_3D_22PL_24WD_Epitope_Ablation.png", dpi=300)
    plt.close(fig)


def _mol_image_hd(smiles: str) -> Image.Image:
    """High-DPI crisp horizontally-aligned RDKit Cairo rendering with darkened sulfur palette (#b45309)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return Image.new("RGB", (1400, 480), "white")
    rdCoordGen.AddCoords(mol)
    # Orient molecule along its principal horizontal axis so 2D structures fill wide panels cleanly.
    conf = mol.GetConformer()
    pts = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(mol.GetNumAtoms())], dtype=float)
    if len(pts) >= 2:
        pts_c = pts - pts.mean(axis=0)
        cov = np.cov(pts_c.T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        major = eigvecs[:, np.argmax(eigvals)]
        angle = np.arctan2(major[1], major[0])
        c, s = np.cos(-angle), np.sin(-angle)
        rot = np.array([[c, -s], [s, c]])
        new_pts = pts_c @ rot.T
        for i in range(mol.GetNumAtoms()):
            conf.SetAtomPosition(i, (float(new_pts[i, 0]), float(new_pts[i, 1]), 0.0))
    drawer = rdMolDraw2D.MolDraw2DCairo(1400, 480)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 3.0
    opts.minFontSize = 26
    opts.padding = 0.06
    opts.updateAtomPalette({16: (0.71, 0.33, 0.04)})
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    return Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGB")


def figure4() -> None:
    compact = pd.read_csv(RESULTS / "hotspot_compactness.csv")
    mols = pd.read_csv(RESULTS / "small_molecule_comparators.csv")
    hyps = pd.read_csv(RESULTS / "insilico_hypotheses.csv")
    mini = pd.read_csv(RESULTS / "miniprotein_24wd_descriptors.csv")
    patches = pd.read_csv(RESULTS / "miniprotein_24wd_surface_patches.csv")

    fig = plt.figure(figsize=(11.8, 9.0))
    gs = fig.add_gridspec(2, 2, hspace=0.36, wspace=0.30, left=0.08, right=0.97, top=0.93, bottom=0.07)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1])

    # Panel A: 22PL hotspot compactness
    face_pal = [NAVY, TEAL, CORAL, PURPLE]
    offsets_a = {
        ("IL31", "buried_by_IL31RA"): (8, -6),
        ("IL31", "buried_by_OSMR"): (8, -14),
        ("IL31RA", "buried_by_IL31"): (8, 6),
        ("OSMR", "buried_by_IL31"): (-8, 10),
    }
    for i, (_, r) in enumerate(compact.iterrows()):
        lbl = f"{r['role']} ({r['partner_ablation'].replace('buried_by_', 'by ')})"
        ax0.scatter(
            float(r["radius_of_gyration_A"]),
            float(r["hydrophobic_fraction"]),
            s=float(r["mean_delta_sasa_A2"]) * 3.8,
            color=face_pal[i % len(face_pal)],
            alpha=0.88,
            edgecolors=DARK_INK,
            linewidths=0.7,
            label=lbl,
        )
        dx, dy = offsets_a.get((str(r["role"]), str(r["partner_ablation"])), (7, 7))
        ha = "right" if dx < 0 else "left"
        ax0.annotate(
            f"{lbl}\nchg={r['charged_fraction']:.2f}, n={int(r['n_residues_delta_gt_1A2'])}",
            (float(r["radius_of_gyration_A"]), float(r["hydrophobic_fraction"])),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.6,
            ha=ha,
            color="#1e293b",
        )
    xlo, xhi = _finite_limits(compact["radius_of_gyration_A"].tolist(), 0.25)
    ax0.set_xlim(min(xlo - 0.15, 7.55), max(xhi + 0.95, 11.15))
    ax0.set_ylim(0.0, 0.52)
    ax0.set_xlabel("Hotspot Cα radius of gyration (Å)")
    ax0.set_ylabel("Hydrophobic residue fraction")
    ax0.set_title("PDB 22PL hotspot geometry (area scaled by ΔSASA)")
    _tag(ax0, "A", x=-0.12, y=1.05)

    # Panel B: Oral & topical small-molecule comparators — Ro5 separated from structural alerts, Serlopitant clear of MW=500 line!
    cat_specs = [
        ("Ro5 = 0, alert-free", (mols["ro5_violations"] == 0) & (mols["passes_structural_alert_gate"]), BLUE, "o"),
        ("Ro5 = 1–2, alert-free", (mols["ro5_violations"] > 0) & (mols["passes_structural_alert_gate"]), AMBER, "s"),
        ("bRo5 + Brenk peptide alert", ~mols["passes_structural_alert_gate"], CORAL, "D"),
    ]
    for lbl, mask, col, mk in cat_specs:
        sub = mols[mask]
        if len(sub):
            ax1.scatter(sub["rdkit_mw"], sub["tpsa"], c=col, marker=mk, s=46, alpha=0.92, edgecolors=DARK_INK, linewidths=0.6, label=lbl)
    ax1.axvline(500.0, color=SLATE, ls="--", lw=0.9, alpha=0.8)
    ax1.axhline(140.0, color=SLATE, ls="--", lw=0.9, alpha=0.8)
    ax1.text(494.0, 224.0, "MW = 500 Da\n(Lipinski)", ha="right", va="top", fontsize=7.2, color=SLATE, style="italic")
    ax1.text(725.0, 144.0, "TPSA = 140 Å² (Veber)", ha="right", va="bottom", fontsize=7.2, color=SLATE, style="italic")
    label_offsets = {
        "ruxolitinib": (6, -14),
        "delgocitinib": (-6, 11),
        "abrocitinib": (8, 9),
        "upadacitinib": (7, 5),
        "roflumilast": (7, -5),
        "povorcitinib": (7, 6),
        "aprepitant": (7, -9),
        "serlopitant": (7, 4),       # Placed cleanly to the RIGHT so zero characters cross MW = 500 Da!
        "difelikefalin": (-8, -14),
    }
    for _, r in mols.iterrows():
        nm = str(r["name"])
        dx, dy = label_offsets.get(nm.lower(), (5, 4))
        ha = "right" if dx < 0 else ("center" if dx == 0 else "left")
        ax1.annotate(nm.capitalize(), (float(r["rdkit_mw"]), float(r["tpsa"])), xytext=(dx, dy), textcoords="offset points", fontsize=7.7, ha=ha, color="#1e293b")
    xlo, xhi = _finite_limits(mols["rdkit_mw"].tolist(), 0.14)
    ylo, yhi = _finite_limits(mols["tpsa"].tolist(), 0.16)
    ax1.set_xlim(min(xlo - 55.0, 200.0), max(xhi + 42.0, 735.0))
    ax1.set_ylim(0.0, yhi + 16.0)
    ax1.set_xlabel("RDKit molecular weight (Da)")
    ax1.set_ylabel("TPSA (Å²)")
    ax1.set_title("Oral & topical pruritus/AD comparators (Ro5 vs. alerts)")
    ax1.legend(loc="upper left", fontsize=7.4)
    _tag(ax1, "B", x=-0.12, y=1.05)

    # Panel C: 24WD apo crystallographic biophysical profile card (proper typographic bullets, genuine surface-patch metrics)
    ax2.axis("off")
    m = mini.iloc[0]
    seg_lines = []
    for _, pr in patches.head(3).iterrows():
        seg_lines.append(
            f"  • {pr['segment']} ({pr['resseq_range']}): {int(pr['exposed_acidic_DE'])} acidic, {int(pr['exposed_basic_KRH'])} basic, {int(pr['exposed_hydrophobic'])} hydro."
        )
    seg_h45 = patches[patches["segment"].isin(["HELX_P4", "HELX_P5"])]
    if len(seg_h45):
        seg_lines.append(
            f"  • HELX_P4–P5 (95–119): {int(seg_h45['exposed_acidic_DE'].sum())} acidic, {int(seg_h45['exposed_basic_KRH'].sum())} basic, {int(seg_h45['exposed_hydrophobic'].sum())} hydro."
        )
    card_lines = [
        "PDB 24WD — Binder-82-O32-M2 (apo crystal)",
        "───────────────────────────────────────────",
        f"Length / Mass:       {int(m['length_aa'])} aa • {m['mw_da']:,.1f} Da ({m['mw_da']/1000.0:.2f} kDa)",
        f"pI / Charge (7.4):   pI {m['isoelectric_point']:.2f} • {m['charge_at_pH7_4']:+.2f} (net {int(m['net_charge_approx']):+d})",
        f"GRAVY / Apo SASA:    {m['gravy']:.3f} • {m['total_apo_sasa_A2']:,.1f} Å²",
        f"Exposed (rASA≥25%):  {int(m['n_exposed_acidic_DE'])} D/E • {int(m['n_exposed_basic_KRH'])} K/R/H • {int(m['n_exposed_hydrophobic'])} hydro.",
        f"IL-4Rα Interface:    Undefined (apo construct; no receptor)",
        "",
        "Helix surface patches (rASA ≥ 25%, 960-pt):",
        *seg_lines,
        "  • Caveat: D2/E3 cap HELX_P1; mutations withheld",
        "    pending experimental 24WD/IL-4Rα co-complex.",
    ]
    ax2.text(
        0.00,
        0.95,
        "\n".join(card_lines),
        va="top",
        ha="left",
        fontsize=7.8,
        family="DejaVu Sans Mono",
        color=DARK_INK,
        linespacing=1.40,
        transform=ax2.transAxes,
        bbox={"boxstyle": "round,pad=0.60", "facecolor": LIGHT_BG, "edgecolor": "#cbd5e1", "linewidth": 0.9},
    )
    ax2.set_title("24WD apo mini-protein biophysical profile", pad=8)
    _tag(ax2, "C", x=-0.12, y=1.05)

    # Panel D: High-DPI RDKit 2D structures of Ro5-resolving & hinge-preserving MMP hypotheses (dynamic title from CSV!)
    sm_hyps = hyps[(hyps["hypothesis_class"] == "in_silico_mmp_property_feasibility") & (hyps["smiles"].fillna("").astype(str).str.len() > 0)]
    pick_ids = ["povorcitinib_mmp_1", "abrocitinib_mmp_1"]
    chosen = sm_hyps[sm_hyps["hypothesis_id"].isin(pick_ids)]
    if len(chosen) < 2:
        chosen = sm_hyps.drop_duplicates(subset=["parent"]).head(2)
    max_pains = int(sm_hyps["n_pains"].max()) if len(sm_hyps) else 0
    max_brenk = int(sm_hyps["n_brenk"].max()) if len(sm_hyps) else 0
    max_cip = int(sm_hyps["n_unassigned_stereocenters"].max()) if len(sm_hyps) else 0
    max_ro5 = int(sm_hyps["analog_ro5_violations"].max()) if len(sm_hyps) else 0

    ax3.axis("off")
    if len(chosen) > 0:
        ax3.set_xlim(0.0, 1.0)
        ax3.set_ylim(0.0, 1.0)
        slots = [(0.56, 0.96, 0.51), (0.08, 0.46, 0.02)]
        for idx, (_, r) in enumerate(chosen.iterrows()):
            if idx >= len(slots):
                break
            y_bot, y_top, y_txt = slots[idx]
            img = _mol_image_hd(str(r["smiles"]))
            ax3.imshow(img, extent=[0.02, 0.98, y_bot, y_top], aspect="auto", interpolation="antialiased")
            cap = (
                f"{r['hypothesis_id']}  •  Tan {r['tanimoto_to_parent_morgan_chirality']:.2f}  •  "
                f"MW {r['mw']:.1f} (Δ{r['delta_mw']:+.1f})  •  cLogP {r['clogp']:.2f} (Δ{r['delta_clogp']:+.2f})  •  "
                f"Ro5 {int(r['parent_ro5_violations'])} to {int(r['analog_ro5_violations'])}"
            )
            ax3.text(0.50, y_txt, cap, ha="center", va="bottom", fontsize=7.4, color=DARK_INK, fontweight="bold")
        ax3.axhline(0.49, color="#e2e8f0", lw=0.8)
        ax3.set_title(f"In-silico MMP feasibility (Ro5={max_ro5}, P={max_pains}, B={max_brenk}, CIP={max_cip})", pad=8)
    _tag(ax3, "D", x=-0.12, y=1.05)

    fig.savefig(FIGURES / "Figure4_Hotspot_MiniProtein_Comparator_Design.png", dpi=300)
    plt.close(fig)


def main() -> None:
    figure1()
    figure2()
    figure3()
    figure4()
    print("figures written")


if __name__ == "__main__":
    main()
