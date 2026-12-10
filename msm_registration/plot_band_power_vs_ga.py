#!/usr/bin/env python3
"""
plot_band_power_vs_ga.py — whole-hemisphere SPANGY band power (B3 to B6) against
gestational age, all four subjects together.

Each dot is one session of one subject. The line is the mean of the subjects' own trajectories (each joined linearly between
its sessions), from the first session to the last; light band: +/- 1 SD where at least
two subjects overlap.
Colours: B3 yellow, B4 blue, B5 green, B6 red.

Usage (cluster: `export NEED_FREESURFER=0; source env_setup.sh`, then $PYTHON):
    $PYTHON plot_band_power_vs_ga.py                 # one panel per hemisphere
    $PYTHON plot_band_power_vs_ga.py --pool-hemis    # both hemispheres in one panel
    $PYTHON plot_band_power_vs_ga.py --measure prop  # share of folding power instead
    $PYTHON plot_band_power_vs_ga.py --log           # log scale for band power

Reads analysis_pooled/all_subjects_spangy_pymesh_results.csv (GA added on the fly,
see babofet_ga.py). Writes into analysis_pooled/figures_ga/:
    band_power_vs_ga_<measure>.png
    band_power_vs_ga_<measure>_mean_curves.csv   the mean curves, for checking
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import babofet_ga as ga   # noqa: E402

MEASURES = {   # column prefix, y label
    "power": ("band_power_B", "band power (sum of squared coefficients)"),
    "prop":  ("band_prop_B", "share of folding power (B1 to B6)"),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=ga.POOLED_CSV)
    p.add_argument("--bands", nargs="+", type=int, default=[3, 4, 5, 6])
    p.add_argument("--measure", choices=list(MEASURES), default="power")
    p.add_argument("--pool-hemis", action="store_true", help="one panel with both hemispheres")
    p.add_argument("--log", action="store_true", help="log scale on the y axis")
    p.add_argument("--curve", choices=["trajectories", "smooth"], default="trajectories",
                   help="trajectories: mean of the subjects' joined series, through the first "
                        "and last dots (default); smooth: Gaussian-weighted mean, no steps "
                        "where a subject's series ends")
    p.add_argument("--exclude", nargs="*", default=[],
                   help='leave out a subject or subject:hemisphere, e.g. "Filoutte:R"')
    p.add_argument("--out", default=f"{ga.POOLED}/figures_ga")
    args = p.parse_args()

    plt = ga.plot_style()
    df = ga.exclude_rows(ga.add_ga(pd.read_csv(args.csv)), args.exclude)
    prefix, ylabel = MEASURES[args.measure]
    os.makedirs(args.out, exist_ok=True)

    fig, panels = ga.hemi_panels(plt, args.pool_hemis)
    curves = []
    for key, title, ax in panels:
        d = ga.select_hemi(df, key)
        for b in args.bands:
            c = ga.scatter_with_mean(ax, d, f"{prefix}{b}", ga.BAND_COLOURS[b], ga.BAND_NAMES[b],
                                     args.curve)
            if c is not None:
                curves.append(c.assign(hemisphere=key, band=f"B{b}"))
        ax.set_title(f"{title} ({d['subject_name'].nunique()} subjects, {len(d)} sessions)", loc="left")
        ax.set_xlabel("gestational age (weeks)")
        if args.log:
            ax.set_yscale("log")
    panels[0][2].set_ylabel(ylabel)
    panels[0][2].legend(loc="upper left")
    fig.suptitle(f"SPANGY {'band power' if args.measure == 'power' else 'band share'} "
                 "against gestational age", x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.text(0.01, -0.02, ga.wrap("Dots: one session of one subject. " + ga.CURVE_NOTES[args.curve]
             + " Subjects: "
             + ", ".join(sorted(df["subject_name"].unique())) + ".", fig),
             ha="left", va="top", fontsize=9.5, color="#55534F")
    fig.tight_layout()
    out = f"{args.out}/band_power_vs_ga_{args.measure}{'_pooled' if args.pool_hemis else ''}.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print(f"  {out}")
    if curves:
        cpath = out[:-4] + "_mean_curves.csv"
        pd.concat(curves, ignore_index=True).to_csv(cpath, index=False)
        print(f"  {cpath}")


if __name__ == "__main__":
    main()