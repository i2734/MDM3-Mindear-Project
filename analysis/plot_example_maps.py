"""Maps of each model's prediction against the simulated ground truth.

Every model is given exactly the same phones and readings at the same time step, so
the maps can be compared directly. For each phone setting it draws:
  - one figure per model: a row per venue, showing prediction | error
  - one figure per venue: all models side by side (maps on top, errors below)
The simulated truth is not drawn; it is in the group's ground-truth figure.

    python3 analysis/plot_example_maps.py --optimal   # each venue at its lowest-mean-RMSE setup

    python3 analysis/plot_example_maps.py                                   # the dB models
    python3 analysis/plot_example_maps.py --models ensemble --tag part3_ensemble --no-venue-figures

Phone settings (default: all three), each with 50 phones and seed 0:
    random_perfect, clustered_perfect, random_real_phones
Writes analysis/results/figures/<tag>/maps_<model or venue>_<layout>_<readings>.pdf/.png
"""

import argparse
import importlib
import inspect
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import compare_models as cm                      # noqa: E402  (also sets up import paths)
from plot_comparison import STYLE               # noqa: E402

FIGS = ROOT / "analysis" / "results" / "figures"
VENUES = [("concert", "Concert"), ("stadium", "Stadium"), ("f1", "F1 racetrack")]
SETTINGS = {"random_perfect": ("random", "perfect"),
            "clustered_perfect": ("clustered", "perfect"),
            "random_real_phones": ("random", "real_phones")}
DB_MODELS = ["idw_db", "kriging_db", "gp_tuned", "diffusion"]
# Styled to match the group's sound-map figures (visualise_sound_maps_for_report.py):
# inferno maps, green phone markers, metre axes, legends for the venue features.
MAP_CMAP, ERR_CMAP = "inferno", "RdBu_r"        # error keeps a diverging map (red over, blue under)
PHONE_COLOUR = "#39FF14"
STADIUM_FRAME, F1_FRAME = 60, 80                 # same frames as the group's ground-truth figure
LETTERS = "abcdefghijklmnopqrstuvwxyz"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    # sized so text matches the group's ground-truth figure once scaled to \textwidth
    "font.size": 22,
    "axes.titlesize": 22,
    "axes.labelsize": 22,
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
    "legend.fontsize": 22,
    "figure.titlesize": 27,
})


def label(model):
    return STYLE[model][0] if model in STYLE else model


def pick_frame(maps, venue):
    """Same time steps as the group's ground-truth figure."""
    if maps.shape[0] == 1:
        return 0
    return min(F1_FRAME if venue == "f1" else STADIUM_FRAME, maps.shape[0] - 1)


def time_text(module, venue, frame):
    if venue == "concert":
        return "Static sound field"
    if venue == "stadium":
        return (f"Simulation time: {frame * module.TIME_STEP_SECONDS:.0f} s / "
                f"{module.DURATION_SECONDS:.0f} s")
    times = module.get_map()[7]
    return f"Simulation time: {times[frame]:.1f} s / {times[-1]:.0f} s"


def to_grid(values, mask):
    img = np.full(mask.shape, np.nan)
    img[mask] = values
    return img


def draw_outline(module, ax, frame):
    """Venue outline drawn the same way as the group's configuration figures."""
    if not hasattr(module, "draw_venue"):
        return
    params = inspect.signature(module.draw_venue).parameters
    kwargs = {}
    if "treated" in params:
        kwargs["treated"] = True
    if "show_cars" in params:
        kwargs["show_cars"] = True
    if "frame" in params:
        kwargs["frame"] = frame
    try:
        module.draw_venue(ax, **kwargs)
    except Exception:
        return                                    # the outline is only decoration
    for txt in ax.texts:
        if getattr(txt, "arrow_patch", None) is not None:      # longer speaker arrows
            (x0, y0), (x1, y1) = txt.get_position(), txt.xy
            txt.xy = (x0 + 1.5 * (x1 - x0), y0 + 1.5 * (y1 - y0))
        name = txt.get_text().strip().lower()
        if "speaker" in name or name in ("stage", "atyeo", "lansdown", "dolman", "south"):
            txt.set_visible(False)                 # too small to read in multi-panel figures


def show(ax, r, values, cmap, vmin, vmax, phones=False, title="", xlabel=False, ylabel=False):
    grid = values if np.ndim(values) == 2 else to_grid(values, r["mask"])
    im = ax.pcolormesh(r["x"], r["y"], grid, cmap=cmap, vmin=vmin,
                       vmax=vmax, shading="auto", rasterized=True)
    if cmap == ERR_CMAP:
        im.set_zorder(1.5)       # error above the F1 viewing-area shading, so its colours stay true
    draw_outline(r["module"], ax, r["frame"])
    if phones:
        size = 22 * min(1.0, 50 / len(r["phones"])) ** 0.6     # smaller dots for dense layouts
        ax.scatter(r["phones"][:, 0], r["phones"][:, 1], c=PHONE_COLOUR, s=size,
                   edgecolors="black", linewidths=0.8 if size > 15 else 0.5, zorder=10)
    ax.set_xlim(r["x"].min(), r["x"].max())
    ax.set_ylim(r["y"].min(), r["y"].max())
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.set_xlabel("x (m)" if xlabel else "")
    ax.set_ylabel("y (m)" if ylabel else "")
    ax.set_title(title, pad=8)
    return im


def legend_handles(venue):
    """Same legend entries as the group's figures, plus the phones."""
    phone = Line2D([0], [0], marker="o", linestyle="None", markerfacecolor=PHONE_COLOUR,
                   markeredgecolor="black", markersize=11, label="Phone positions")
    walls = Line2D([0], [0], color="#A9A9A9", lw=3, label="Concrete walls")
    if venue == "concert":
        return [phone, Line2D([0], [0], color="#00FFFF", lw=4, label="Acoustic panels"), walls]
    if venue == "stadium":
        return [phone, walls]
    return [phone,
            Line2D([0], [0], color="#A9A9A9", lw=3, label="Race track"),
            Line2D([0], [0], marker="s", linestyle="None", markerfacecolor="#777777",
                   markeredgecolor="black", markersize=10, label="Race cars"),
            Patch(facecolor="#705039", edgecolor="#B69A53", linewidth=0.8, label="Viewing areas")]


def compute_case(venue, layout, readings, count, seed, models):
    """Every model's prediction for one venue and phone setting (same phones for all)."""
    prepare = importlib.import_module(
        "bias_and_variance_extract_sound_venues").prepare_interpolation_data
    module = importlib.import_module(cm.VENUES[venue][0])
    maps, x, y, mask = module.load_sound_map()
    maps = np.asarray(maps)
    maps = maps[None] if maps.ndim == 2 else maps
    mask = np.asarray(mask, dtype=bool)
    frame = pick_frame(maps, venue)
    d = prepare(maps[frame:frame + 1], x, y, [count], [layout], seed=seed,
                allowed_mask=mask, phone_error=readings)[(count, layout)]
    preds = {}
    for m in models:
        p, _ = cm.MODELS[m](d["phone_positions"], d["phone_levels"], d["query_positions"])
        preds[m] = np.asarray(p)[0]
        print(f"{venue:8s} {layout}/{count}/{readings}/seed {seed} {m}", flush=True)
    return dict(module=module, venue=venue, x=np.asarray(x), y=np.asarray(y), mask=mask,
                frame=frame, truth=d["true_levels"][0], field=np.asarray(maps[frame], dtype=float),
                phones=d["phone_positions"], ev=d["evaluation_mask"], preds=preds,
                when=time_text(module, venue, frame))


def compute(models, count, seed):
    """Predictions of every model for every venue and phone setting (same phones)."""
    return {(venue, key): compute_case(venue, layout, readings, count, seed, models)
            for venue, _ in VENUES for key, (layout, readings) in SETTINGS.items()}


def typical_seed(venue, layout, count, models, readings="perfect"):
    """The phone placement whose RMSE is closest to the 5-seed average, over the models."""
    import pandas as pd
    df = pd.read_csv(FIGS.parent / f"model_comparison_{readings}.csv")
    d = df[(df.venue == venue) & (df.layout == layout) & (df.phone_count == count)
           & df.model.isin(models)].pivot_table(index="seed", columns="model", values="rmse_db")
    return int((d - d.mean()).abs().sum(axis=1).idxmin())


def scales(r, models):
    """Shared colour range for truth and predictions, and a symmetric error range."""
    # map colours: quietest to loudest point of the whole simulated grid, exactly as in the
    # group's ground-truth figure (visualise_sound_maps_for_report.py)
    lo, hi = float(np.nanmin(r["field"])), float(np.nanmax(r["field"]))
    errs = np.concatenate([r["preds"][m] - r["truth"] for m in models])
    lim = max(3.0, np.nanpercentile(np.abs(errs), 98))
    return lo, hi, lim


def rmse(r, m):
    e = (r["preds"][m] - r["truth"])[r["ev"]]
    return np.sqrt(np.mean(e ** 2))


def describe(key, count):
    layout, readings = SETTINGS[key]
    return f"{count} phones, {layout} layout, {'perfect' if readings == 'perfect' else 'real'} phones"


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved", path.with_suffix(".png"))


def extend_for(r, models, lo, hi):
    """Arrow ends on the colour bar when a model predicts outside the truth's range."""
    vals = np.concatenate([r["preds"][m] for m in models])
    below, above = np.nanmin(vals) < lo - 0.05, np.nanmax(vals) > hi + 0.05
    return {(True, True): "both", (True, False): "min", (False, True): "max"}.get(
        (below, above), "neither")


def add_colourbar(fig, im, axes, text, extend="neither", shrink=1.0):
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.015, aspect=18 * shrink, extend=extend,
                      shrink=shrink)
    cb.locator = MaxNLocator(nbins=5)
    cb.update_ticks()
    cb.ax.tick_params(labelsize=20)
    cb.set_label(text, labelpad=8)
    return cb


ERR_LABEL = "Prediction − truth (dB)"


def model_figure(results, model, key, count, folder):
    """Rows = venues; columns = prediction | error (truth is in the ground-truth figure)."""
    first = [results[(v, key)] for v, _ in VENUES]
    ratios = [np.ptp(r["y"]) / np.ptp(r["x"]) for r in first]
    fig, axes = plt.subplots(3, 2, figsize=(12, 0.8 + sum(4.4 * q + 1.3 for q in ratios)),
                             gridspec_kw=dict(height_ratios=[q + 0.3 for q in ratios]),
                             layout="constrained")
    k = 0
    for row, (venue, title) in enumerate(VENUES):
        r = results[(venue, key)]
        lo, hi, lim = scales(r, [model])
        err = r["preds"][model] - r["truth"]
        im_map = show(axes[row, 0], r, r["preds"][model], MAP_CMAP, lo, hi, True,
                      f"({LETTERS[k]}) {label(model)}", xlabel=True, ylabel=True)
        im_err = show(axes[row, 1], r, err, ERR_CMAP, -lim, lim, True,
                      f"({LETTERS[k + 1]}) RMSE {rmse(r, model):.2f} dB", xlabel=True)
        k += 2
        axes[row, 0].set_ylabel(f"{title}\ny (m)")
        add_colourbar(fig, im_map, axes[row, 0], "SPL (dB)", extend_for(r, [model], lo, hi))
        add_colourbar(fig, im_err, axes[row, 1], "Prediction −\ntruth (dB)")   # fits the short concert row
    phone = legend_handles("stadium")[0]
    fig.legend(handles=[phone], loc="outside lower center", frameon=False)
    # no figure title: venue, phones and time go in the LaTeX caption instead
    print(f"  caption info: {label(model)} — {describe(key, count)}")
    layout, readings = SETTINGS[key]
    save(fig, folder / f"maps_{model}_{layout}_{readings}")


F1_BACKGROUND = "#9a9a9a"     # ground outside the viewing areas on the F1 maps


def venue_figure(r, models, title, path, caption, phones=True, compact=False):
    """Top row: every model's map. Bottom row: every model's error.
    compact: shorter figure with shorter colour bars (for five or more models)."""
    ratio = np.ptp(r["y"]) / np.ptp(r["x"])
    n = len(models)
    height = 2 * 3.6 * ratio + (2.2 if compact else 3.2)
    fig, axes = plt.subplots(2, n, figsize=(3.6 * n + 1.6, height), layout="constrained")
    lo, hi, lim = scales(r, models)
    letter = iter(LETTERS)
    for j, m in enumerate(models):
        im_map = show(axes[0, j], r, r["preds"][m], MAP_CMAP, lo, hi, phones,
                      f"({next(letter)}) {label(m)}", ylabel=(j == 0))
    for j, m in enumerate(models):
        im_err = show(axes[1, j], r, r["preds"][m] - r["truth"], ERR_CMAP, -lim, lim,
                      phones and not compact,      # compact figures: phones on the map row only
                      f"({next(letter)}) RMSE {rmse(r, m):.2f} dB",
                      xlabel=(j == 0 or not compact), ylabel=(j == 0))
    if r["venue"] == "f1":
        for ax in axes.flat:
            ax.set_facecolor(F1_BACKGROUND)
    shrink = 0.8 if compact else 1.0
    add_colourbar(fig, im_map, list(axes[0]), "SPL (dB)", extend_for(r, models, lo, hi), shrink)
    add_colourbar(fig, im_err, list(axes[1]), ERR_LABEL, shrink=shrink)
    handles = legend_handles(r["venue"])
    if not phones:
        handles = handles[1:]                    # first entry is the phone marker
    if handles:
        fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False,
                   handlelength=1.6, columnspacing=1.5)
    # no figure title: venue, phones and time go in the LaTeX caption instead
    print(f"  caption info: {title} — {caption}; {r['when']}")
    save(fig, path)


def selected_figures(models, readings, pareto_tag, tag):
    """Each venue at the configuration selected by the Pareto analysis (plot_pareto.py),
    using the phone placement whose RMSE is closest to the 5-placement average."""
    import pandas as pd
    sel = pd.read_csv(FIGS.parent / "tables" / "pareto" / f"pareto_{pareto_tag}_{readings}.csv")
    sel = sel[sel.selected].set_index("venue")
    for venue, title in VENUES:
        layout, count = sel.loc[venue, "layout"], int(sel.loc[venue, "phone_count"])
        seed = 0 if (layout == "grid" and readings == "perfect") else \
            typical_seed(venue, layout, count, models, readings)
        r = compute_case(venue, layout, readings, count, seed, models)
        venue_figure(r, models, title, FIGS / tag / f"maps_{venue}_{layout}_{count}_{readings}",
                     f"{count} phones, {layout} layout, {readings}, seed {seed}",
                     phones=True, compact=True)


def combined_selected_figure(readings="real_calibrated", pareto_tag="all_layouts", tag="reconstructed_maps"):
    """One compact figure: the combined model at its Pareto-selected configuration at each venue.
    Top row: predicted map (phones marked). Bottom row: error map with RMSE."""
    import pandas as pd
    sel = pd.read_csv(FIGS.parent / "tables" / "pareto" / f"pareto_{pareto_tag}_{readings}_combined.csv")
    sel = sel[sel.selected].set_index("venue")
    model = "ensemble"
    results = []
    for venue, title in VENUES:
        layout, count = sel.loc[venue, "layout"], int(sel.loc[venue, "phone_count"])
        seed = 0 if (layout == "grid" and readings == "perfect") else \
            typical_seed(venue, layout, count, [model], readings)
        r = compute_case(venue, layout, readings, count, seed, [model])
        results.append((title, layout, count, seed, r))
    widths = [np.ptp(r["x"]) / np.ptp(r["y"]) for *_, r in results]
    with plt.rc_context({"font.size": 18, "axes.titlesize": 19, "axes.labelsize": 18,
                         "xtick.labelsize": 16, "ytick.labelsize": 16, "legend.fontsize": 18,
                         "text.color": "black", "axes.labelcolor": "black", "axes.titlecolor": "black",
                         "xtick.color": "black", "ytick.color": "black"}):
        fig, axes = plt.subplots(2, 3, figsize=(4.6 * sum(widths) / max(widths) + 4.0, 6.6),
                                 gridspec_kw=dict(width_ratios=widths), layout="constrained")
        fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.015, hspace=0.0)   # tight gaps
        for j, (title, layout, count, seed, r) in enumerate(results):
            lo, hi, lim = scales(r, [model])
            im_map = show(axes[0, j], r, r["preds"][model], MAP_CMAP, lo, hi, True,
                          f"({LETTERS[j]}) {title.replace(' racetrack', '')}, {count} {layout}",
                          ylabel=(j == 0))
            im_err = show(axes[1, j], r, r["preds"][model] - r["truth"], ERR_CMAP, -lim, lim, False,
                          f"({LETTERS[j + 3]}) RMSE {rmse(r, model):.2f} dB", xlabel=True, ylabel=(j == 0))
            if r["venue"] == "f1":
                for ax in axes[:, j]:
                    ax.set_facecolor(F1_BACKGROUND)
            axes[0, j].tick_params(labelbottom=False)    # same x axis as the error map below it
            for im, ax, text in [(im_map, axes[0, j], "SPL (dB)"), (im_err, axes[1, j], "Error (dB)")]:
                cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.012, shrink=0.9)
                cb.ax.tick_params(labelsize=15, colors="black")
                cb.set_label(text, fontsize=17, color="black")
            print(f"  caption info: {title} — {count} phones, {layout}, {readings}, seed {seed}; {r['when']}")
        phone = legend_handles("stadium")[0]     # legend in the empty corner of the F1 map
        phone.set_label("Phones")
        axes[0, 2].legend(handles=[phone], loc="upper right", fontsize=14, markerscale=0.8, frameon=True,
                          framealpha=0.9, borderpad=0.3, handletextpad=0.3, borderaxespad=0.3)
        save(fig, FIGS / tag / f"maps_combined_selected_{pareto_tag}_{readings}")


def optimal_figures(models, tag):
    """Each venue at its lowest-mean-RMSE configuration with perfect phones (earlier plan)."""
    import pandas as pd
    opt = pd.read_csv(FIGS.parent / "tables" / "heatmaps" / "optimal_configurations_perfect.csv")
    opt = opt[opt.rule == "lowest_mean_rmse"].set_index("venue")
    for venue, title in VENUES:
        layout, count = opt.loc[venue, "layout"], int(opt.loc[venue, "phone_count"])
        seed = 0 if layout == "grid" else typical_seed(venue, layout, count, models)
        r = compute_case(venue, layout, "perfect", count, seed, models)
        venue_figure(r, models, title, FIGS / tag / f"maps_{venue}_{layout}_{count}_perfect",
                     f"{count} phones, {layout} layout, perfect phones, seed {seed}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=DB_MODELS, choices=cm.MODELS)
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=SETTINGS)
    ap.add_argument("--count", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="part1_model_maps", help="subfolder of figures/")
    ap.add_argument("--no-venue-figures", action="store_true")
    ap.add_argument("--optimal", action="store_true",
                    help="only draw each venue at its lowest-mean-RMSE configuration")
    ap.add_argument("--selected", default=None, metavar="PARETO_TAG",
                    help="only draw each venue at its Pareto-selected configuration, e.g. realistic")
    ap.add_argument("--readings", default="real_calibrated",
                    help="phone setting for --selected (real_calibrated or perfect)")
    ap.add_argument("--pareto-tag", default="all_layouts",
                    help="which Pareto selection --combined-selected uses: all_layouts or realistic")
    ap.add_argument("--combined-selected", action="store_true",
                    help="one compact figure: combined model at its Pareto selection (all layouts)")
    args = ap.parse_args()
    if args.combined_selected:
        combined_selected_figure(args.readings, args.pareto_tag)
        return
    if args.selected:
        selected_figures(args.models, args.readings, args.selected, "reconstructed_maps")
        return
    if args.optimal:
        optimal_figures(args.models, "example_maps_optimal")
        return

    for key in list(SETTINGS):
        if key not in args.settings:
            del SETTINGS[key]
    results = compute(args.models, args.count, args.seed)
    folder = FIGS / args.tag
    for key in SETTINGS:
        for m in args.models:
            model_figure(results, m, key, args.count, folder)
        if not args.no_venue_figures:
            layout, readings = SETTINGS[key]
            for venue, title in VENUES:
                venue_figure(results[(venue, key)], args.models, title,
                             folder / f"maps_{venue}_{layout}_{readings}", describe(key, args.count))


if __name__ == "__main__":
    main()
