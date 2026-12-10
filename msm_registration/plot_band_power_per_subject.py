#!/usr/bin/env python3
"""
plot_band_power_per_subject.py — one figure per SPANGY band (B3, B4, B5, B6), with
each of the four subjects as its own coloured line against gestational age.

Subject colours: Bibi purple, Borgne orange, Filoutte teal, Fabienne dark grey (chosen
apart from the band colours, so a line is never read as a band).

Usage (cluster: `export NEED_FREESURFER=0; source env_setup.sh`, then $PYTHON):
    $PYTHON plot_band_power_per_subject.py                  # whole hemisphere
    $PYTHON plot_band_power_per_subject.py --pool-hemis     # mean of left and right
    $PYTHON plot_band_power_per_subject.py --roi STS        # inside one painted region
    $PYTHON plot_band_power_per_subject.py --measure prop   # share of folding power

Writes into analysis_pooled/figures_ga/per_subject/:
    band_B<k>_per_subject_<measure>.png         (whole hemisphere)
    roi_<ROI>_band_B<k>_per_subject_<measure>.png   (with --roi)
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import babofet_ga as ga   # noqa: E402

MEASURES = {   # whole-hemisphere column prefix, ROI column prefix, y label
    "power":   ("band_power_B", "band_power_B", "band power"),
    "prop":    ("band_prop_B", "band_power_rel_B", "share of folding power"),
    "density": (None, "band_power_density_B", "band power per mm² of region"),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=ga.POOLED_CSV, help="whole-hemisphere pooled table")
    p.add_argument("--roi", default=None, help="use the values inside this painted region")
    p.add_argument("--texture", default="sulc", help="with --roi: registrations that carried it")
    p.add_argument("--bands", nargs="+", type=int, default=[3, 4, 5, 6])
    p.add_argument("--measure", choices=list(MEASURES), default="power")
    p.add_argument("--pool-hemis", action="store_true", help="mean of left and right per session")
    p.add_argument("--log", action="store_true")
    p.add_argument("--exclude", nargs="*", default=[],
                   help='leave out a subject or subject:hemisphere, e.g. "Filoutte:R"')
    p.add_argument("--out", default=f"{ga.POOLED}/figures_ga/per_subject")
    args = p.parse_args()

    plt = ga.plot_style()
    whole_prefix, roi_prefix, ylabel = MEASURES[args.measure]
    if args.roi:
        files = sorted(glob.glob(f"{ga.POOLED}/roi_*_{args.texture}_native_values.csv"))
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()
        if df.empty or args.roi not in set(df["region"]):
            sys.exit(f"no values for region {args.roi} (run propagate_roi.py --name ... first)")
        df = df[df["region"] == args.roi].drop_duplicates(subset=["subject", "hemi", "session"],
                                                          keep="last")
        prefix, tag, where = roi_prefix, f"roi_{args.roi}_", f"inside {args.roi}"
    else:
        if whole_prefix is None:
            sys.exit("--measure density needs --roi")
        df = pd.read_csv(args.csv)
        prefix, tag, where = whole_prefix, "", "whole hemisphere"
    df = ga.exclude_rows(ga.add_ga(df), args.exclude)
    os.makedirs(args.out, exist_ok=True)

    for b in args.bands:
        col = f"{prefix}{b}"
        if col not in df:
            print(f"  no column {col}, B{b} skipped")
            continue
        fig, panels = ga.hemi_panels(plt, args.pool_hemis)
        for key, title, ax in panels:
            d = ga.select_hemi(df, key)
            for subject in ga.SUBJECTS:
                da = d[d["subject_name"] == subject]
                if da.empty:
                    continue
                # with --pool-hemis: one value per session, the mean of left and right
                da = (da.groupby("ga_weeks", as_index=False)[col].mean()
                      .sort_values("ga_weeks"))
                ax.plot(da["ga_weeks"], da[col], color=ga.SUBJECT_COLOURS[subject], lw=2,
                        marker="o", ms=5, label=subject)
            ax.set_title(title, loc="left")
            ax.set_xlabel("gestational age (weeks)")
            if args.log:
                ax.set_yscale("log")
        panels[0][2].set_ylabel(f"B{b} {ylabel}")
        panels[0][2].legend(loc="upper left", title="Subject")
        fig.suptitle(f"Band B{b} for each subject ({where})", x=0.01, ha="left",
                     fontsize=14, fontweight="bold", color=ga.BAND_COLOURS[b])
        fig.text(0.01, -0.02, ga.wrap("One line per subject, one point per session. "
                 + ("Left and right averaged per session. " if args.pool_hemis else "")
                 + "Missing points are sessions not acquired or not processed.", fig),
                 ha="left", va="top", fontsize=9.5, color="#55534F")
        fig.tight_layout()
        out = f"{args.out}/{tag}band_B{b}_per_subject_{args.measure}.png"
        fig.savefig(out, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(f"  {out}")


if __name__ == "__main__":
    main()