#!/usr/bin/env python3
"""
plot_band_power_grid.py — one figure per painted region with the four bands B3, B4, B5
and B6 side by side: for each band, a left-hemisphere and a right-hemisphere panel, one
coloured line per subject against gestational age. Same layout as the whole-hemisphere
summary figure ("Band power plots for each hemisphere of each subject").

Band titles in the band colours (B3 yellow, B4 blue, B5 green, B6 red); subjects in their
own colours (Bibi purple, Borgne orange, Filoutte teal, Fabienne dark grey).

Usage (cluster: `export NEED_FREESURFER=0; source env_setup.sh`, then $PYTHON):
    $PYTHON plot_band_power_grid.py --texture dpfstar            # every region
    $PYTHON plot_band_power_grid.py --texture dpfstar --rois STS CS
    $PYTHON plot_band_power_grid.py --whole                      # whole hemisphere too
    $PYTHON plot_band_power_grid.py --texture dpfstar --measure density   # power per mm²

Reads analysis_pooled/roi_<ROI>_<texture>_native_values.csv (values from propagate_roi.py,
read on the original meshes) and, with --whole, all_subjects_spangy_pymesh_results.csv.
Writes into analysis_pooled/figures_ga/grid/:
    roi_<ROI>_band_power_grid_<measure>.png              the four bands together
    per_band/roi_<ROI>_B<k>_<measure>.png                each band on its own (left and
                                                         right panels), unless --no-per-band
    whole_hemisphere_band_power_grid_<measure>.png       (with --whole)
    per_band/whole_hemisphere_B<k>_<measure>.png         (with --whole)
"""
import argparse
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import babofet_ga as ga   # noqa: E402

MEASURES = {   # whole-hemisphere prefix, ROI prefix, y label
    "power":   ("band_power_B", "band_power_B", "band power"),
    "prop":    ("band_prop_B", "band_power_rel_B", "share of folding power"),
    "density": (None, "band_power_density_B", "band power per mm²"),
}
BAND_TEXT = {3: "#B8860B", 4: ga.BAND_COLOURS[4], 5: ga.BAND_COLOURS[5], 6: ga.BAND_COLOURS[6]}


def draw_band(axes, df, col, log=False):
    """One left and one right panel for one band, one line per subject. Returns handles."""
    handles = {}
    for ax, hemi in zip(axes, ("L", "R")):
        d = df[df[ga.hemi_column(df)] == hemi]
        for subject in ga.SUBJECTS:
            ds = d[d["subject_name"] == subject]
            if ds.empty or col not in ds or ds[col].notna().sum() == 0:
                continue
            ds = ds.groupby("ga_weeks", as_index=False)[col].mean().sort_values("ga_weeks")
            (h,) = ax.plot(ds["ga_weeks"], ds[col], color=ga.SUBJECT_COLOURS[subject],
                           lw=1.8, marker="o", ms=4, label=subject)
            handles[subject] = h
        ax.set_title(ga.HEMI_NAMES[hemi], loc="left", fontsize=11)
        ax.set_xlabel("gestational age (weeks)", fontsize=10)
        if log:
            ax.set_yscale("log")
    return handles


def subject_legend(fig, handles, fontsize=13):
    order = [s for s in ga.SUBJECTS if s in handles]
    fig.legend([handles[s] for s in order], order, loc="upper center",
               bbox_to_anchor=(0.5, -0.005), ncol=len(order) + 1, fontsize=fontsize,
               title="Subject", title_fontsize=fontsize, handlelength=2.4, columnspacing=2.0)


def band_figure(plt, df, col_prefix, ylabel, title, b, log=False):
    """One band on its own: left and right panels, shared y axis."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), sharey=True, layout="constrained")
    handles = draw_band(axes, df, f"{col_prefix}{b}", log)
    axes[0].set_ylabel(f"B{b} {ylabel}", fontsize=10)
    fig.suptitle(f"{title}: B{b} band power", x=0.005, ha="left", fontsize=15,
                 fontweight="bold", color=BAND_TEXT[b])
    subject_legend(fig, handles, fontsize=11)
    return fig


def grid_figure(plt, df, col_prefix, ylabel, title, bands, log=False):
    """2 x 2 blocks (one per band), each with a left and a right hemisphere panel."""
    fig = plt.figure(figsize=(19, 10.5), layout="constrained")
    subfigs = fig.subfigures(2, 2, wspace=0.04, hspace=0.05)
    handles = {}
    for sf, b in zip(subfigs.flat, bands):
        axes = sf.subplots(1, 2, sharey=True)
        handles.update(draw_band(axes, df, f"{col_prefix}{b}", log))
        axes[0].set_ylabel(f"B{b} {ylabel}", fontsize=10)
        sf.suptitle(f"B{b} band power", color=BAND_TEXT[b], fontsize=15, fontweight="bold")
    fig.suptitle(title, x=0.005, ha="left", fontsize=18, fontweight="bold")
    subject_legend(fig, handles)       # one row under the panels, clear of the band titles
    return fig


def save_all(plt, df, prefix, ylabel, name, label, args):
    """The grid figure and, unless --no-per-band, one figure per band."""
    fig = grid_figure(plt, df, prefix, ylabel,
                      f"{label}: band power of each subject and hemisphere across "
                      "gestational age", args.bands, args.log)
    out = f"{args.out}/{name}_band_power_grid_{args.measure}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  {out}")
    if args.per_band:
        os.makedirs(f"{args.out}/per_band", exist_ok=True)
        for b in args.bands:
            fig = band_figure(plt, df, prefix, ylabel, label, b, args.log)
            out = f"{args.out}/per_band/{name}_B{b}_{args.measure}.png"
            fig.savefig(out, dpi=170, bbox_inches="tight")
            plt.close(fig)
            print(f"  {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--texture", default="sulc", help="registrations that carried the regions")
    p.add_argument("--rois", nargs="*", default=None, help="regions to plot (default: all)")
    p.add_argument("--whole", action="store_true", help="also the whole-hemisphere figure")
    p.add_argument("--csv", default=ga.POOLED_CSV, help="whole-hemisphere table (with --whole)")
    p.add_argument("--bands", nargs=4, type=int, default=[3, 4, 5, 6],
                   help="the four bands, in reading order")
    p.add_argument("--measure", choices=list(MEASURES), default="power")
    p.add_argument("--log", action="store_true")
    p.add_argument("--no-per-band", dest="per_band", action="store_false",
                   help="only the grid figures, not one figure per band")
    p.add_argument("--exclude", nargs="*", default=[],
                   help='leave out a subject or subject:hemisphere, e.g. "Filoutte:R"')
    p.add_argument("--out", default=f"{ga.POOLED}/figures_ga/grid")
    args = p.parse_args()

    plt = ga.plot_style()
    whole_prefix, roi_prefix, ylabel = MEASURES[args.measure]
    os.makedirs(args.out, exist_ok=True)

    files = sorted(glob.glob(f"{ga.POOLED}/roi_*_{args.texture}_native_values.csv"))
    if files:
        rdf = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        rdf = rdf.drop_duplicates(subset=["subject", "hemi", "session", "region"], keep="last")
        if args.rois:
            rdf = rdf[rdf["region"].isin(args.rois)]
        rdf = ga.exclude_rows(ga.add_ga(rdf), args.exclude)
        for r in sorted(rdf["region"].unique()):
            save_all(plt, rdf[rdf["region"] == r], roi_prefix, ylabel, f"roi_{r}", r, args)
    else:
        print(f"  no analysis_pooled/roi_*_{args.texture}_native_values.csv (run propagate_roi.py)")

    if args.whole:
        if whole_prefix is None:
            print("  --measure density exists only for regions; whole-hemisphere figure skipped")
        else:
            wdf = ga.exclude_rows(ga.add_ga(pd.read_csv(args.csv)), args.exclude)
            save_all(plt, wdf, whole_prefix, ylabel, "whole_hemisphere", "Whole hemisphere",
                     args)


if __name__ == "__main__":
    main()
