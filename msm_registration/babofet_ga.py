#!/usr/bin/env python3
"""
babofet_ga.py — gestational age (GA) of every BaboFet session, added to the pooled
SPANGY tables. Also holds the shared colours used by the band-power plots.

GA comes from the acquisition sheet ("13w1d=92d"), in days; ga_weeks = ga_days / 7.
Only the four animals below are kept; every other animal is dropped from the output.

    Bibi      ses-01..10, ses-08 not acquired
    Borgne    ses-01..10, ses-02 not acquired
    Filoutte  ses-01..10
    Fabienne  ses-01..10, ses-06 not acquired. The sheet gives whole weeks only (13w,
              14w, ...), so GA = weeks x 7 days. Its scan dates do not match whole
              weeks (10/3 -> 10/7 is 4 days) and ses-09 is dated 12/25/2019, after
              ses-10 (12/4/2019; probably 11/25). Check these before relying on
              day-level precision for Fabienne.

Usage (cluster: `export NEED_FREESURFER=0; source env_setup.sh`, then $PYTHON):
    $PYTHON babofet_ga.py                      # whole-hemisphere SPANGY table
    $PYTHON babofet_ga.py --rois               # also every ROI table (roi_*_native_values.csv)

Writes, next to each input, a copy with _GA added to the name (the input is not
changed, because --merge of spangy_babofet_pymesh.py rewrites it):
    analysis_pooled/all_subjects_spangy_pymesh_results_GA.csv
    analysis_pooled/roi_<ROI>_<texture>_native_values_GA.csv
New columns: ga_days, ga_weeks (inserted after the session column).
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

BASE = "/envau/work/meca/users/dienye.h/python_files/Babofet"
POOLED = f"{BASE}/analysis_pooled"
POOLED_CSV = f"{POOLED}/all_subjects_spangy_pymesh_results.csv"

# Gestational age in days, per session. None = session not acquired.
GA_DAYS = {
    "Bibi":     {1: 92, 2: 99, 3: 106, 4: 112, 5: 120, 6: 126, 7: 134, 8: None,
                 9: 148, 10: 155},
    "Borgne":   {1: 88, 2: None, 3: 102, 4: 109, 5: 117, 6: 123, 7: 130, 8: 137,
                 9: 144, 10: 150},
    "Filoutte": {1: 94, 2: 101, 3: 107, 4: 114, 5: 122, 6: 130, 7: 135, 8: 143,
                 9: 151, 10: 157},
    "Fabienne": {s: (None if w is None else 7 * w) for s, w in
                 {1: 13, 2: 14, 3: 15, 4: 16, 5: 17, 6: None, 7: 19, 8: 20,
                  9: 21, 10: 22}.items()},
}
SUBJECTS = list(GA_DAYS)

# Band colours (same convention as the viewer)
BAND_COLOURS = {3: "#D9A400", 4: "#1F5FBF", 5: "#2E8B3E", 6: "#C8322B"}
BAND_NAMES = {3: "B3 (yellow)", 4: "B4 (blue)", 5: "B5 (green)", 6: "B6 (red)"}
# Subject colours: deliberately not yellow/blue/green/red, so they are never read as bands
SUBJECT_COLOURS = {"Bibi": "#7B3294", "Borgne": "#E66101", "Filoutte": "#008B8B",
                   "Fabienne": "#4D4D4D"}
HEMI_NAMES = {"L": "Left hemisphere", "R": "Right hemisphere"}


def short_name(subject):
    return str(subject).replace("sub-", "")


def session_number(session):
    digits = "".join(ch for ch in str(session) if ch.isdigit())
    return int(digits) if digits else None


def add_ga(df, subject_col="subject", session_col="session", verbose=True):
    """Keep the four animals, add ga_days and ga_weeks; drop sessions without a GA."""
    df = df.copy()
    df["animal"] = df[subject_col].map(short_name)
    keep = df["animal"].isin(SUBJECTS)
    dropped = sorted(set(df.loc[~keep, "animal"]))
    df = df[keep].copy()
    df["ga_days"] = [GA_DAYS[a].get(session_number(s)) for a, s in
                     zip(df["animal"], df[session_col])]
    no_ga = df["ga_days"].isna()
    if verbose:
        if dropped:
            print(f"  dropped animals (not in the GA table): {', '.join(dropped)}")
        if no_ga.any():
            bad = df.loc[no_ga, ["animal", session_col]].drop_duplicates()
            print("  WARNING: rows for sessions marked as not acquired, dropped: "
                  + ", ".join(f"{a} {s}" for a, s in bad.itertuples(index=False)))
        missing = sorted(set(SUBJECTS) - set(df["animal"]))
        if missing:
            print(f"  not in this table: {', '.join(missing)}")
    df = df[~no_ga].copy()
    df["ga_days"] = df["ga_days"].astype(float)
    df["ga_weeks"] = df["ga_days"] / 7.0
    # put the GA columns right after the session column
    cols = [c for c in df.columns if c not in ("ga_days", "ga_weeks")]
    i = cols.index(session_col) + 1
    return df[cols[:i] + ["ga_days", "ga_weeks"] + cols[i:]]


def hemi_column(df):
    return "hemisphere" if "hemisphere" in df else "hemi"


def mean_curve(ga_weeks, values, width=1.0):
    """Mean (and SD) of the values in GA bins of `width` weeks, centred on whole weeks.
    Returns arrays x (mean GA of the points in the bin), mean, sd, n."""
    ga = np.asarray(ga_weeks, float)
    v = np.asarray(values, float)
    ok = np.isfinite(ga) & np.isfinite(v)
    ga, v = ga[ok], v[ok]
    if not len(v):
        return (np.array([]),) * 4
    bins = np.round(ga / width) * width
    xs, ms, sds, ns = [], [], [], []
    for b in np.unique(bins):
        sel = bins == b
        xs.append(ga[sel].mean())
        ms.append(v[sel].mean())
        sds.append(v[sel].std(ddof=1) if sel.sum() > 1 else np.nan)
        ns.append(int(sel.sum()))
    return np.array(xs), np.array(ms), np.array(sds), np.array(ns)


# --------------------------------------------------------------------------- #
# plotting helpers shared by the plot_*_ga.py scripts
# --------------------------------------------------------------------------- #
def plot_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": "#FCFCFB", "axes.facecolor": "#FCFCFB", "savefig.facecolor": "#FCFCFB",
        "axes.edgecolor": "#C9C7C1", "axes.labelcolor": "#3D3B37", "xtick.color": "#3D3B37",
        "ytick.color": "#3D3B37", "text.color": "#1B1B1A", "axes.titlesize": 12,
        "axes.labelsize": 11, "legend.fontsize": 10, "legend.frameon": False,
        "axes.grid": True, "grid.color": "#E4E3DF", "grid.linewidth": 0.7,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    return plt


def scatter_with_mean(ax, df, col, colour, label, bin_weeks=1.0):
    """Every row as a dot, and the mean over the animals in each GA bin as a line,
    with a light band of +/- 1 SD. Returns the mean-curve table."""
    if col not in df or df[col].notna().sum() == 0:
        return None
    ax.scatter(df["ga_weeks"], df[col], s=22, color=colour, alpha=0.45, linewidths=0, zorder=2)
    x, m, sd, n = mean_curve(df["ga_weeks"], df[col], bin_weeks)
    ax.fill_between(x, m - sd, m + sd, color=colour, alpha=0.12, linewidth=0, zorder=1)
    ax.plot(x, m, color=colour, lw=2.4, marker="o", ms=4.5, label=label, zorder=3)
    return pd.DataFrame({"ga_weeks_mean": x, "mean": m, "sd": sd, "n": n})


def hemi_panels(plt, pool_hemis, ncols_extra=0, width=6.2, height=4.6):
    """One panel per hemisphere (or one pooled panel). Returns fig, list of (key, title, ax)."""
    keys = [("both", "Both hemispheres")] if pool_hemis else [("L", HEMI_NAMES["L"]),
                                                              ("R", HEMI_NAMES["R"])]
    fig, axes = plt.subplots(1, len(keys), figsize=(width * len(keys), height), sharey=True,
                             squeeze=False)
    return fig, [(k, t, ax) for (k, t), ax in zip(keys, axes[0])]


def select_hemi(df, key):
    if key == "both":
        return df
    return df[df[hemi_column(df)] == key]


def write_with_ga(path):
    df = pd.read_csv(path)
    print(f"{os.path.basename(path)}: {len(df)} rows")
    out_df = add_ga(df)
    out = path[:-4] + "_GA.csv"
    out_df.to_csv(out, index=False)
    print(f"  {len(out_df)} rows, {out_df['animal'].nunique()} animals -> {out}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--csv", default=POOLED_CSV, help="pooled whole-hemisphere SPANGY table")
    p.add_argument("--rois", action="store_true",
                   help="also add GA to every analysis_pooled/roi_*_native_values.csv")
    args = p.parse_args()
    write_with_ga(args.csv)
    if args.rois:
        for f in sorted(glob.glob(f"{POOLED}/roi_*_native_values.csv")):
            write_with_ga(f)


if __name__ == "__main__":
    main()
