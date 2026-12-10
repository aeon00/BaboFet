#!/usr/bin/env python3
"""
plot_roi_band_power_vs_ga.py — SPANGY band power (B3 to B6) inside each painted
region, against gestational age, all four animals together.

Values are those of propagate_roi.py: read on each session's original mesh inside the
region (no band value interpolated). Each dot is one session of one animal; the line
is the mean over the animals in each one-week GA bin, with a light band of +/- 1 SD.
Colours: B3 yellow, B4 blue, B5 green, B6 red.

Usage (cluster: `export NEED_FREESURFER=0; source env_setup.sh`, then $PYTHON):
    $PYTHON plot_roi_band_power_vs_ga.py                    # every region, sulc chains
    $PYTHON plot_roi_band_power_vs_ga.py --texture dpfstar
    $PYTHON plot_roi_band_power_vs_ga.py --rois STS CS
    $PYTHON plot_roi_band_power_vs_ga.py --measure density  # power per mm² of region
    $PYTHON plot_roi_band_power_vs_ga.py --measure rel      # share of the region's folding power

Reads analysis_pooled/roi_<ROI>_<texture>_native_values.csv. Writes into
analysis_pooled/figures_ga/roi/:
    roi_<ROI>_band_power_vs_ga_<measure>.png        one figure per region
    roi_all_band_power_vs_ga_<measure>.png          all regions in one grid
    roi_band_power_vs_ga_<measure>_mean_curves.csv
"""
import argparse
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import babofet_ga as ga   # noqa: E402

MEASURES = {
    "power":   ("band_power_B", "band power inside the region"),
    "density": ("band_power_density_B", "band power per mm² of region"),
    "rel":     ("band_power_rel_B", "share of the region's folding power"),
}


def load(texture, rois):
    files = sorted(glob.glob(f"{ga.POOLED}/roi_*_{texture}_native_values.csv"))
    if not files:
        sys.exit(f"no analysis_pooled/roi_*_{texture}_native_values.csv (run propagate_roi.py)")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.drop_duplicates(subset=["subject", "hemi", "session", "region"], keep="last")
    if rois:
        df = df[df["region"].isin(rois)]
    return ga.add_ga(df)


def draw(ax, d, prefix, bands):
    curves = []
    for b in bands:
        c = ga.scatter_with_mean(ax, d, f"{prefix}{b}", ga.BAND_COLOURS[b], ga.BAND_NAMES[b])
        if c is not None:
            curves.append(c.assign(band=f"B{b}"))
    return curves


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--texture", default="sulc", help="registrations that carried the regions")
    p.add_argument("--rois", nargs="*", default=None, help="regions to plot (default: all)")
    p.add_argument("--bands", nargs="+", type=int, default=[3, 4, 5, 6])
    p.add_argument("--measure", choices=list(MEASURES), default="power")
    p.add_argument("--pool-hemis", action="store_true", help="one panel with both hemispheres")
    p.add_argument("--log", action="store_true")
    p.add_argument("--out", default=f"{ga.POOLED}/figures_ga/roi")
    args = p.parse_args()

    plt = ga.plot_style()
    df = load(args.texture, args.rois)
    prefix, ylabel = MEASURES[args.measure]
    regions = sorted(df["region"].unique())
    os.makedirs(args.out, exist_ok=True)
    note = ("Dots: one session of one animal. Line: mean over the animals in each one-week "
            "bin of gestational age; shaded: ± 1 SD. Values read on the original meshes.")
    curves = []

    # one figure per region
    for r in regions:
        dr = df[df["region"] == r]
        fig, panels = ga.hemi_panels(plt, args.pool_hemis)
        for key, title, ax in panels:
            d = ga.select_hemi(dr, key)
            curves += [c.assign(region=r, hemisphere=key) for c in draw(ax, d, prefix, args.bands)]
            ax.set_title(f"{title} ({d['animal'].nunique()} animals)", loc="left")
            ax.set_xlabel("gestational age (weeks)")
            if args.log:
                ax.set_yscale("log")
        panels[0][2].set_ylabel(ylabel)
        panels[0][2].legend(loc="upper left")
        fig.suptitle(f"{r}: SPANGY band power against gestational age", x=0.01, ha="left",
                     fontsize=14, fontweight="bold")
        fig.text(0.01, -0.02, note, ha="left", va="top", fontsize=9.5, color="#55534F")
        fig.tight_layout()
        out = f"{args.out}/roi_{r}_band_power_vs_ga_{args.measure}.png"
        fig.savefig(out, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(f"  {out}")

    # all regions in one grid: one row per region, one column per hemisphere
    keys = [("both", "Both hemispheres")] if args.pool_hemis else [("L", "Left"), ("R", "Right")]
    fig, axes = plt.subplots(len(regions), len(keys), figsize=(5.4 * len(keys), 3.3 * len(regions)),
                             sharex=True, squeeze=False)
    for i, r in enumerate(regions):
        for j, (key, title) in enumerate(keys):
            ax = axes[i][j]
            draw(ax, ga.select_hemi(df[df["region"] == r], key), prefix, args.bands)
            ax.set_title(f"{r}, {title.lower()}", loc="left")
            if args.log:
                ax.set_yscale("log")
            if j == 0:
                ax.set_ylabel(ylabel, fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("gestational age (weeks)")
    axes[0][0].legend(loc="upper left", fontsize=9)
    fig.suptitle("SPANGY band power in each region against gestational age", x=0.01, ha="left",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    out = f"{args.out}/roi_all_band_power_vs_ga_{args.measure}.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print(f"  {out}")

    if curves:
        cpath = f"{args.out}/roi_band_power_vs_ga_{args.measure}_mean_curves.csv"
        pd.concat(curves, ignore_index=True).to_csv(cpath, index=False)
        print(f"  {cpath}")


if __name__ == "__main__":
    main()
