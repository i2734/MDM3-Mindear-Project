"""Heatmaps of reconstruction error for the 15 phone configurations (5 phone counts x 3 layouts).

The four dB models (IDW, OK, GPR, Diffusion LMS) give the "mean" column: an equal-weight
average of the four. The combined model has its own column but is NOT in the mean, because it
is built from GPR, IDW and Diffusion LMS and would count them twice. Every value is the mean
over the 5 phone placements (grid too when phones have noise; perfect grid is run once),
averaged over the venue's time frames.

Two phone settings: calibrated real phones (main results) and perfect phones (appendix).
Each metric uses one colour scale for both settings and all venues.

    python3 analysis/plot_heatmaps.py

Writes to analysis/results/:
    figures/heatmaps/mean_<metric>_heatmaps_<readings>        mean of the four models, per venue
    figures/heatmaps/<metric>_heatmap_<venue>_<readings>      every model, their mean, combined
    tables/heatmaps/<metric>_db_by_configuration_<readings>.csv
with <metric> = rmse or under_p95 and <readings> = real_calibrated or perfect.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.patches import FancyBboxPatch
from matplotlib.transforms import blended_transform_factory

from plot_comparison import STYLE, VENUES, add_metrics  # noqa: F401

RESULTS = Path(__file__).resolve().parent / "results"
FIGS, TABLES = RESULTS / "figures" / "heatmaps", RESULTS / "tables" / "heatmaps"
MODELS = ["idw_db", "kriging_db", "gp_tuned", "diffusion"]      # these four make the mean
COMBINED = "ensemble"
LAYOUTS = [("random", "Random"), ("grid", "Grid"), ("clustered", "Clustered")]
THRESHOLD_DB = 0.5        # threshold rule: fewest phones within this of the lowest mean RMSE

# green = low error (good) through yellow to red = high error (bad); values are printed in
# every cell, so colour never carries the information on its own
CMAP = LinearSegmentedColormap.from_list("green_red", [
    "#1a9850", "#66bd63", "#a6d96a", "#d9ef8b", "#fee08b", "#fdae61", "#f46d43", "#d73027",
    "#a50026"])
INK, MUTED = "#1f1f1f", "#6b6b6b"
CELL_W, CELL_H = 1.7, 1.0          # cell size in data units (aspect is equal, so corners are round)
GAP, ROUND = 0.07, 0.16            # space between cells and corner radius, in data units
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False})

READINGS = {"real_calibrated": "calibrated real phones", "perfect": "perfect phones"}
METRICS = {"rmse_db": ("RMSE (dB)", "Mean RMSE of the\nfour models (dB)"),
           "under_p95_db": ("95th-percentile under-prediction (dB)",
                            "Mean 95th-percentile\nunder-prediction (dB)")}
COMBINED_LABEL = {"rmse_db": "RMSE of the\ncombined model (dB)",
                  "under_p95_db": "95th-percentile under-\nprediction, combined (dB)"}
FILE_STEM = {"rmse_db": "rmse", "under_p95_db": "under_p95"}


def label(m):
    return "Combined" if m == COMBINED else STYLE[m][0]


def load(metric, readings):
    df = add_metrics(pd.read_csv(RESULTS / f"model_comparison_{readings}.csv"))
    df = df[df.model.isin(MODELS + [COMBINED])]
    t = df.groupby(["venue", "layout", "phone_count", "model"])[metric].mean().unstack("model")
    t["mean"] = t[MODELS].mean(axis=1)               # equal weight; combined model excluded
    return t[MODELS + ["mean", COMBINED]]


def ink_for(rgba):
    r, g, b = to_rgb(rgba)
    return INK if 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.5 else "white"


def draw_cells(ax, values, xs, ys, norm, fontsize=8):
    """Rounded cells centred at (xs[j], ys[i]) with the value printed in each."""
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            v = values[i, j]
            colour = CMAP(norm(v))
            ax.add_patch(FancyBboxPatch(
                (x - CELL_W / 2 + GAP, y - CELL_H / 2 + GAP), CELL_W - 2 * GAP, CELL_H - 2 * GAP,
                boxstyle=f"round,pad=0,rounding_size={ROUND}", facecolor=colour,
                edgecolor="none"))
            ax.text(x, y, f"{v:.2f}", ha="center", va="center", fontsize=fontsize,
                    color=ink_for(colour))
    ax.set_xlim(min(xs) - CELL_W / 2, max(xs) + CELL_W / 2)
    ax.set_ylim(max(ys) + CELL_H / 2, min(ys) - CELL_H / 2)        # first row at the top
    ax.set_aspect("equal")
    ax.tick_params(which="both", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)


def colourbar(fig, axes, norm, text):
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=CMAP), ax=axes, shrink=0.6,
                      aspect=22, pad=0.03)
    cb.set_label(text)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2)


def summary_figure(t, cbar_label, path, vmax, col="mean"):
    """All three venues side by side in one compact grid: phone counts down, and for each
    venue one column per layout (R, G, C)."""
    counts = sorted(t.index.get_level_values("phone_count").unique())
    venue_gap = 0.45                                  # space between the venue blocks
    block = len(LAYOUTS) * CELL_W + venue_gap
    norm = Normalize(0, vmax)
    fig, ax = plt.subplots(figsize=(6.3, 2.75), layout="constrained")
    xs_all = []
    for k, (venue, vtitle) in enumerate(VENUES):
        s = t.loc[venue, col].unstack("layout").loc[counts, [l for l, _ in LAYOUTS]]
        xs = [k * block + j * CELL_W for j in range(len(LAYOUTS))]
        xs_all += xs
        draw_cells(ax, s.values, xs, list(range(len(counts))), norm)
        ax.text(np.mean(xs), -1.05, vtitle, ha="center", va="bottom", fontsize=9,
                fontweight="bold", color=INK)
        for x, (l, _) in zip(xs, LAYOUTS):
            ax.text(x, -0.6, l[0].upper(), ha="center", va="bottom", fontsize=8, color=MUTED)
    ax.set_xlim(-CELL_W / 2, xs_all[-1] + CELL_W / 2)
    ax.set_ylim(len(counts) - 0.5, -1.5)                # room above for the labels
    ax.set_xticks([])
    ax.set_yticks(range(len(counts)), [str(c) for c in counts])
    ax.set_ylabel("Phones")
    ax.set_xlabel("R: random   G: grid   C: clustered", color=MUTED, labelpad=4)
    colourbar(fig, ax, norm, cbar_label)
    save(fig, path)


def detail_figure(t, venue, path, vmax, cbar_label):
    """Appendix: rows = 15 configurations; columns = four models, their mean, combined model."""
    counts = sorted(t.index.get_level_values("phone_count").unique())
    order = [(l, c) for l, _ in LAYOUTS for c in counts]
    d = t.loc[venue].loc[order]
    cols = MODELS + ["mean", COMBINED]
    gap_x = 0.35                                     # set the mean and combined columns apart
    xs = [j * CELL_W + (gap_x if j >= len(MODELS) else 0)
          + (gap_x if j > len(MODELS) else 0) for j in range(len(cols))]
    ys = [k + 0.3 * (k // len(counts)) for k in range(len(order))]  # gap between layouts
    norm = Normalize(0, vmax)
    fig, ax = plt.subplots(figsize=(5.6, 6.0), layout="constrained")
    draw_cells(ax, d[cols].values, xs, ys, norm)
    names = [label(m) for m in MODELS] + ["Mean of\nfour", "Combined"]
    ax.set_xticks(xs, names)
    ax.xaxis.tick_top()
    ax.set_yticks(ys, [str(c) for _, c in order])
    trans = blended_transform_factory(ax.transAxes, ax.transData)
    for k, (_, lt) in enumerate(LAYOUTS):
        mid = np.mean(ys[k * len(counts):(k + 1) * len(counts)])
        ax.text(-0.1, mid, lt, rotation=90, ha="center", va="center", fontsize=9, color=INK,
                transform=trans)
    ax.text(-0.012, ys[0] - CELL_H / 2 - 0.05, "Phones", ha="right", va="bottom", fontsize=8,
            color=MUTED, transform=trans)
    colourbar(fig, ax, norm, cbar_label)
    save(fig, path)


def choose(t):
    """Per venue: lowest mean RMSE (the plan) and the threshold rule."""
    rows = []
    for venue, _ in VENUES:
        s = t.loc[venue, "mean"]
        best = s.idxmin()
        ok = s[s <= s.min() + THRESHOLD_DB].reset_index().sort_values(["phone_count", "mean"]).iloc[0]
        rows.append(dict(venue=venue, rule="lowest_mean_rmse", layout=best[0],
                         phone_count=int(best[1]), mean_rmse_db=round(s.min(), 3)))
        rows.append(dict(venue=venue, rule=f"fewest_within_{THRESHOLD_DB:g}dB", layout=ok.layout,
                         phone_count=int(ok.phone_count), mean_rmse_db=round(ok["mean"], 3)))
    return pd.DataFrame(rows)


def write_tables(t, metric, readings):
    TABLES.mkdir(parents=True, exist_ok=True)
    out = t.rename(columns={**{m: label(m) for m in MODELS + [COMBINED]},
                            "mean": "Mean of four"}).round(3)
    out.to_csv(TABLES / f"{metric}_by_configuration_{readings}.csv")


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved", path.with_suffix(".png"))


def main():
    for metric, (single, summary) in METRICS.items():
        tables = {r: load(metric, r) for r in READINGS
                  if (RESULTS / f"model_comparison_{r}.csv").exists()}
        # one colour scale per metric, shared by perfect and calibrated phones and all venues
        vmax = float(np.ceil(max(t.values.max() for t in tables.values())))
        stem = FILE_STEM[metric]
        for readings, t in tables.items():
            write_tables(t, metric, readings)
            summary_figure(t, summary, FIGS / f"mean_{stem}_heatmaps_{readings}", vmax)
            summary_figure(t, COMBINED_LABEL[metric], FIGS / f"combined_{stem}_heatmaps_{readings}",
                           vmax, col=COMBINED)
            for venue, _ in VENUES:
                detail_figure(t, venue, FIGS / f"{stem}_heatmap_{venue}_{readings}", vmax, single)


if __name__ == "__main__":
    main()
