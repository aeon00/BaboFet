#!/usr/bin/env python3
"""
plot_roi_band_power_vs_ga.py — SPANGY band power (B3 to B6) inside each painted
region, against gestational age, all four subjects together.

Values are those of propagate_roi.py: read on each session's original mesh inside the
region (no band value interpolated). Each dot is one session of one subject.
The line is the mean of the subjects' own trajectories (each joined linearly between
its sessions), from the first session to the last; light band: +/- 1 SD where at least
two subjects overlap.
Before plotting, each subject/hemisphere is checked against the others: a region whose
area is far smaller or larger than in the other subjects, or whose round-trip Dice is low,
is reported (usually a painting problem). Leave it out with --exclude SUBJECT:HEMI.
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

import numpy as np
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


def check_regions(df):
    """Flag subject/hemisphere regions that do not look like the others."""
    if "roi_area_mm2" not in df:
        return
    for r, dr in df.groupby("region"):
        last = (dr.sort_values("ga_weeks").groupby(["subject_name", "hemi"]).tail(1)
                .set_index(["subject_name", "hemi"])["roi_area_mm2"])
        med = last.median()
        for (subj, hemi), area in last.items():
            sel = (dr["subject_name"] == subj) & (dr["hemi"] == hemi)
            dice = dr.loc[sel, "roundtrip_dice"].min() if "roundtrip_dice" in dr else np.nan
            msgs = []
            if med > 0 and not (0.33 < area / med < 3):
                msgs.append(f"area at the last session {area:.0f} mm² vs median {med:.0f} mm² "
                            "over subjects")
            if np.isfinite(dice) and dice < 0.9:
                msgs.append(f"round-trip Dice down to {dice:.2f}")
            if msgs:
                print(f"  CHECK {r} {subj} {hemi}: " + "; ".join(msgs)
                      + f" -> look at the painting, or --exclude {subj}:{hemi}")


def draw(ax, d, prefix, bands, curve="trajectories"):
    curves = []
    for b in bands:
        c = ga.scatter_with_mean(ax, d, f"{prefix}{b}", ga.BAND_COLOURS[b], ga.BAND_NAMES[b],
                                 curve)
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
    p.add_argument("--curve", choices=["trajectories", "smooth"], default="trajectories",
                   help="trajectories: mean of the subjects' joined series, through the first "
                        "and last dots (default); smooth: Gaussian-weighted mean, no steps "
                        "where a subject's series ends")
    p.add_argument("--exclude", nargs="*", default=[],
                   help='leave out a subject or subject:hemisphere, e.g. "Filoutte:R"')
    p.add_argument("--out", default=f"{ga.POOLED}/figures_ga/roi")
    args = p.parse_args()

    plt = ga.plot_style()
    df = load(args.texture, args.rois)
    check_regions(df)
    df = ga.exclude_rows(df, args.exclude)
    prefix, ylabel = MEASURES[args.measure]
    regions = sorted(df["region"].unique())
    os.makedirs(args.out, exist_ok=True)
    note = ("Dots: one session of one subject. " + ga.CURVE_NOTES[args.curve]
            + " Values read on the original meshes.")
    curves = []

    # one figure per region
    for r in regions:
        dr = df[df["region"] == r]
        fig, panels = ga.hemi_panels(plt, args.pool_hemis)
        for key, title, ax in panels:
            d = ga.select_hemi(dr, key)
            curves += [c.assign(region=r, hemisphere=key) for c in draw(ax, d, prefix, args.bands, args.curve)]
            ax.set_title(f"{title} ({d['subject_name'].nunique()} subjects)", loc="left")
            ax.set_xlabel("gestational age (weeks)")
            if args.log:
                ax.set_yscale("log")
        panels[0][2].set_ylabel(ylabel)
        panels[0][2].legend(loc="upper left")
        fig.suptitle(f"{r}: SPANGY band power against gestational age", x=0.01, ha="left",
                     fontsize=14, fontweight="bold")
        fig.text(0.01, -0.02, ga.wrap(note, fig), ha="left", va="top", fontsize=9.5, color="#55534F")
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
            draw(ax, ga.select_hemi(df[df["region"] == r], key), prefix, args.bands, args.curve)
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