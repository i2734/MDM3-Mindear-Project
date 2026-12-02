"""Pareto-optimal phone configurations, weighing accuracy, safety and the number of phones.

For each venue, every one of the 15 configurations (5 phone counts x 3 layouts) is scored by
the mean over the four dB models (IDW, OK, GPR, Diffusion LMS) of
    - RMSE                                  (overall accuracy, lower is better)
    - 95th-percentile under-prediction      (hearing-safety risk, lower is better)
    - number of phones                      (cost / participation needed, lower is better)
A configuration is Pareto optimal if no other configuration is at least as good on all three
and strictly better on one. From the Pareto set, each objective is rescaled to 0-1 (0 = best value in the set) and the
configuration with the lowest equally weighted sum is selected. Phone count is scored on a
linear scale, so every extra phone costs the same.

"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from plot_comparison import VENUES
from plot_heatmaps import load

RESULTS = Path(__file__).resolve().parent / "results"
LAYOUTS = [("random", "Random", "o"), ("grid", "Grid", "s"), ("clustered", "Clustered", "^")]
OBJECTIVES = ["rmse_db", "under_p95_db", "phone_count"]
INSETS = False             # zoomed insets for crowded points (switched off: labels are nudged apart instead)
INK, MUTED, LIGHT, ACCENT = "#1f1f1f", "#6b6b6b", "#c9c9c9", "#2a78d6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})


BASIS = {"mean": ("mean", "Mean RMSE (dB)", "Mean 95th-percentile\nunder-prediction (dB)"),
         "combined": ("ensemble", "RMSE of combined model (dB)",
                      "95th-percentile under-prediction\nof combined model (dB)")}


def scores(readings, basis="mean"):
    col = BASIS[basis][0]
    rmse, p95 = load("rmse_db", readings)[col], load("under_p95_db", readings)[col]
    return pd.concat([rmse.rename("rmse_db"), p95.rename("under_p95_db")], axis=1).reset_index()


def seed_scores(readings, seed, basis="mean"):
    """The same scores from one phone placement only, to check the selection is stable."""
    from plot_heatmaps import MODELS, COMBINED
    models = MODELS if basis == "mean" else [COMBINED]
    df = pd.read_csv(RESULTS / f"model_comparison_{readings}.csv")
    df = df[df.model.isin(models) & (df.seed == seed)]
    return df.groupby(["venue", "layout", "phone_count"])[["rmse_db", "under_p95_db"]].mean().reset_index()


def pareto_mask(d):
    v = d[OBJECTIVES].to_numpy(float)
    keep = np.ones(len(v), bool)
    for i in range(len(v)):
        others = np.delete(v, i, axis=0)
        keep[i] = not np.any(np.all(others <= v[i], axis=1) & np.any(others < v[i], axis=1))
    return keep


def analyse(df, allow):
    out = []
    for venue, _ in VENUES:
        d = df[df.venue == venue].copy()
        if venue in allow:
            d = d[d.layout.isin(allow[venue])]
        d["pareto"] = pareto_mask(d)
        f = d[d.pareto]
        # equal weights: rescale each objective to 0-1 across the Pareto set (0 = best),
        # add them up and take the lowest total (phone count on a linear scale)
        x = f[OBJECTIVES].astype(float)
        span = (x.max() - x.min()).replace(0, 1)
        score = ((x - x.min()) / span).sum(axis=1)
        pick = score.sort_values(kind="stable").index[0]
        d["score"] = score.reindex(d.index)
        d["selected"] = d.index == pick
        out.append(d)
    return pd.concat(out)


def draw_points(ax, d, size=1.0):
    for layout, _, marker in LAYOUTS:
        dom = d[(d.layout == layout) & ~d.pareto]
        ax.scatter(dom.rmse_db, dom.under_p95_db, marker=marker, s=26 * size, facecolor="white",
                   edgecolor=LIGHT, linewidth=1.1, zorder=3)
        opt = d[(d.layout == layout) & d.pareto]
        ax.scatter(opt.rmse_db, opt.under_p95_db, marker=marker, s=30 * size, color=INK, zorder=4)


def label_points(ax, pts, d, fontsize=7):
    texts = [ax.text(r.rmse_db, r.under_p95_db, f"{r.layout[0].upper()}{r.phone_count}",
                     fontsize=fontsize, color=INK, zorder=6) for r in pts.itertuples()]
    try:                                      # nudge labels apart where points crowd
        from adjustText import adjust_text
        adjust_text(texts, ax=ax, x=d.rmse_db.to_numpy(), y=d.under_p95_db.to_numpy(),
                    expand=(1.7, 2.0), arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
    except ImportError:
        pass


def figure(res, path, basis="mean"):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), layout="constrained")
    for ax, (venue, vtitle) in zip(axes, VENUES):
        d = res[res.venue == venue]
        f = d[d.pareto].sort_values("phone_count")
        draw_points(ax, d)
        # zoom to the Pareto front; configurations far outside it are listed in a note
        xmax, ymax = 1.5 * f.rmse_db.max(), 1.5 * f.under_p95_db.max()
        shown = d[(d.rmse_db <= xmax) & (d.under_p95_db <= ymax)]
        hidden = d.drop(shown.index)
        xr = shown.rmse_db.max() - shown.rmse_db.min()
        yr = shown.under_p95_db.max() - shown.under_p95_db.min()
        x0, x1 = max(0, shown.rmse_db.min() - 0.12 * xr), shown.rmse_db.max() + 0.12 * xr
        y0, y1 = max(0, shown.under_p95_db.min() - 0.12 * yr), shown.under_p95_db.max() + 0.12 * yr
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        if len(hidden):
            names = sorted({l for l in hidden.layout})
            lo, hi = hidden.rmse_db.min(), hidden.rmse_db.max()
            rng_txt = f"{lo:.1f}" if f"{lo:.1f}" == f"{hi:.1f}" else f"{lo:.1f}–{hi:.1f}"
            n = len(hidden)
            ax.text(0.98, 0.03, f"{n} off scale: {', '.join(names)}\n(RMSE {rng_txt} dB)",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color=MUTED)
        # Pareto points crowded round the selected one get a zoomed inset of their own
        s = d[d.selected].iloc[0]
        fx = (f.rmse_db - s.rmse_db) / (x1 - x0)
        fy = (f.under_p95_db - s.under_p95_db) / (y1 - y0)
        crowd = f[np.hypot(fx, fy) < 0.1]
        if INSETS and len(crowd) >= 2:
            cx0, cx1 = crowd.rmse_db.min(), crowd.rmse_db.max()
            cy0, cy1 = crowd.under_p95_db.min(), crowd.under_p95_db.max()
            px, py = max(0.5 * (cx1 - cx0), 0.05), max(0.5 * (cy1 - cy0), 0.05)
            # put the inset where it hides the fewest points and not over the zoomed region
            ax_x = lambda v: (v - x0) / (x1 - x0)
            ax_y = lambda v: (v - y0) / (y1 - y0)
            pts = np.column_stack([ax_x(d.rmse_db), ax_y(d.under_p95_db)])
            weight = np.where(d.pareto, 10, 1)        # never hide a labelled Pareto point
            zoom = (ax_x(cx0 - px), ax_x(cx1 + px), ax_y(cy0 - py), ax_y(cy1 + py))
            best = None
            spots = [(bx, by, size) for size in (0.38, 0.3)
                     for bx in (0.22, 0.4, 0.6) for by in (0.12, 0.62)
                     if bx + size <= 0.99 and by + size <= 0.99]
            for bx, by, size in spots:
                bw = bh = size
                covered = np.sum(weight * ((pts[:, 0] > bx - 0.12) & (pts[:, 0] < bx + bw + 0.05) &
                                           (pts[:, 1] > by - 0.12) & (pts[:, 1] < by + bh + 0.05)))
                overlap = not (zoom[1] < bx - 0.12 or zoom[0] > bx + bw or
                               zoom[3] < by - 0.12 or zoom[2] > by + bh)
                note = len(hidden) and bx > 0.5 and by < 0.3      # corner note lives here
                cost = covered + 100 * overlap + 50 * bool(note) + (0.5 if size < 0.38 else 0)
                if best is None or cost < best[0]:
                    best = (cost, bx, by, size)
            ins = ax.inset_axes([best[1], best[2], best[3], best[3]])
            draw_points(ins, d, size=0.9)
            ins.set_xlim(cx0 - px, cx1 + px)
            ins.set_ylim(cy0 - py, cy1 + py)
            ins.tick_params(labelsize=6, length=2)
            for sp in ins.spines.values():
                sp.set_visible(True)
                sp.set_color(MUTED)
            ax.indicate_inset_zoom(ins, edgecolor=MUTED, alpha=0.8)
            inside = d[d.rmse_db.between(cx0 - px, cx1 + px) & d.under_p95_db.between(cy0 - py, cy1 + py)]
            label_points(ins, inside[inside.pareto], inside, fontsize=6.5)
            label_points(ax, f.drop(crowd.index), d)
        else:
            label_points(ax, f, d)
        ax.set_title(vtitle, fontsize=9, color=INK)
        ax.set_xlabel(BASIS[basis][1])
        ax.grid(color="#ececec", lw=0.7)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(BASIS[basis][2])
    handles = [Line2D([0], [0], marker=m, ls="none", color=INK, markersize=5, label=lt)
               for _, lt, m in LAYOUTS]
    handles += [Line2D([0], [0], marker="o", ls="none", markerfacecolor="white",
                       markeredgecolor=LIGHT, markersize=5, label="Not Pareto optimal")]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False,
               handletextpad=0.3, columnspacing=1.4)
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved", path.with_suffix(".png"))


def tables(res, stem):
    stem.parent.mkdir(parents=True, exist_ok=True)
    res.round(3).to_csv(stem.with_suffix(".csv"), index=False)
    names = {l: lt for l, lt, _ in LAYOUTS}
    lines = [r"\begin{tabular}{llccc}", r"\toprule",
             r"Venue & Configuration & Phones & Mean RMSE (dB) & Mean 95th pct.\ under-prediction (dB) \\",
             r"\midrule"]
    for venue, vtitle in VENUES:
        f = res[(res.venue == venue) & res.pareto].sort_values("phone_count")
        for k, r in enumerate(f.itertuples()):
            cells = [names[r.layout], str(r.phone_count), f"{r.rmse_db:.2f}", f"{r.under_p95_db:.2f}"]
            if r.selected:
                cells = [rf"\textbf{{{c}}}" for c in cells]
            lines.append((vtitle if k == 0 else "") + " & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if venue != VENUES[-1][0] else r"\bottomrule")
    lines.append(r"\end{tabular}")
    stem.with_suffix(".tex").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow", nargs="*", default=[],
                    help="venue=layout,layout to keep only realistic layouts at that venue")
    ap.add_argument("--tag", default="all_layouts")
    ap.add_argument("--readings", default="real_calibrated", choices=["real_calibrated", "perfect"])
    args = ap.parse_args()
    allow = {a.split("=")[0]: a.split("=")[1].split(",") for a in args.allow}
    selected = {}
    for basis in BASIS:                      # mean of the four models, then the combined model
        res = analyse(scores(args.readings, basis), allow)
        cols = ["venue", "layout", "phone_count", "rmse_db", "under_p95_db"]
        print(basis); print(res[res.pareto][cols + ["selected"]].round(2).to_string(index=False))
        name = f"pareto_{args.tag}_{args.readings}" + ("" if basis == "mean" else "_combined")
        figure(res, RESULTS / "figures" / "pareto" / name, basis)
        tables(res, RESULTS / "tables" / "pareto" / name)
        selected[basis] = res[res.selected].set_index("venue")
        # stability: repeat the selection using each phone placement on its own
        rows = []
        for seed in sorted(pd.read_csv(RESULTS / f"model_comparison_{args.readings}.csv").seed.unique()):
            r = analyse(seed_scores(args.readings, seed, basis), allow)
            for x in r[r.selected].itertuples():
                rows.append(dict(seed=seed, venue=x.venue, layout=x.layout, phone_count=x.phone_count))
        stab = pd.DataFrame(rows)
        stab.to_csv(RESULTS / "tables" / "pareto" / f"{name}_by_seed.csv", index=False)
        print(stab.pivot(index="seed", columns="venue", values="phone_count").astype(str)
              + " " + stab.pivot(index="seed", columns="venue", values="layout"))
    comparison_table(selected, RESULTS / "tables" / "pareto" /
                     f"pareto_selection_comparison_{args.tag}_{args.readings}.tex")


def comparison_table(selected, path):
    """Selected configuration per venue, mean of the four models vs the combined model,
    with its RMSE and 95th-percentile under-prediction."""
    names = {l: lt.lower() for l, lt, _ in LAYOUTS}
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r" & \multicolumn{3}{c}{Mean of four models} & \multicolumn{3}{c}{Combined model} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Venue & Configuration & RMSE & 95th pct. & Configuration & RMSE & 95th pct. \\",
             r" & & (dB) & (dB) & & (dB) & (dB) \\", r"\midrule"]
    for venue, vtitle in VENUES:
        cells = []
        for basis in BASIS:
            r = selected[basis].loc[venue]
            cells += [f"{r.phone_count} {names[r.layout]}", f"{r.rmse_db:.2f}", f"{r.under_p95_db:.2f}"]
        lines.append(f"{vtitle} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")

if __name__ == "__main__":
    main()
