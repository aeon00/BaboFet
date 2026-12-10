#!/usr/bin/env python3
"""
babofet_ga.py — gestational age (GA) of every BaboFet session, added to the pooled
SPANGY tables. Also holds the shared colours used by the band-power plots.

GA comes from the acquisition sheet ("13w1d=92d"), in days; ga_weeks = ga_days / 7.
Only the four subjects below are kept; every other subject is dropped from the output.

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
import warnings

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
    """Keep the four subjects, add ga_days and ga_weeks; drop sessions without a GA."""
    df = df.copy()
    df["subject_name"] = df[subject_col].map(short_name)
    keep = df["subject_name"].isin(SUBJECTS)
    dropped = sorted(set(df.loc[~keep, "subject_name"]))
    df = df[keep].copy()
    df["ga_days"] = [GA_DAYS[a].get(session_number(s)) for a, s in
                     zip(df["subject_name"], df[session_col])]
    no_ga = df["ga_days"].isna()
    if verbose:
        if dropped:
            print(f"  dropped subjects (not in the GA table): {', '.join(dropped)}")
        if no_ga.any():
            bad = df.loc[no_ga, ["subject_name", session_col]].drop_duplicates()
            print("  WARNING: rows for sessions marked as not acquired, dropped: "
                  + ", ".join(f"{a} {s}" for a, s in bad.itertuples(index=False)))
        missing = sorted(set(SUBJECTS) - set(df["subject_name"]))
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


def _end_slope(x, y, k=3):
    """Slope of a straight-line fit through up to k points (0 if a single point)."""
    if len(x) < 2:
        return 0.0
    return float(np.polyfit(x[:k], y[:k], 1)[0])


def mean_curve(df, col, step=0.1, extend=True):
    """Mean trajectory over subjects, from the earliest to the latest session.

    Each subject's series (one per subject and hemisphere) is joined linearly between its
    sessions and read on a common grid of gestational ages (step in weeks). With extend
    (default), a series that starts later or stops earlier than the others is continued
    to the ends of the grid along a straight line fitted to its first / last three
    sessions (at most about a week here), never below 0. Every subject then contributes
    at every age, so the mean does not jump where one subject's series ends, and the
    line still reaches the first and last ages. Without extend, the mean at each age
    uses only the subjects that cover it.
    Returns a DataFrame: ga_weeks, mean, sd, n (series averaged), n_measured (series
    with real data at that age, i.e. not extended)."""
    keys = [c for c in ("subject_name", hemi_column(df)) if c in df]
    d = df[["ga_weeks", col] + keys]
    d = d[np.isfinite(d["ga_weeks"]) & np.isfinite(d[col])]
    if d.empty:
        return pd.DataFrame(columns=["ga_weeks", "mean", "sd", "n", "n_measured"])
    lo, hi = d["ga_weeks"].min(), d["ga_weeks"].max()
    grid = np.unique(np.concatenate([np.arange(lo, hi, step), [hi], d["ga_weeks"].unique()]))
    curves, measured = [], []
    for _, g in d.groupby(keys):
        g = g.groupby("ga_weeks", as_index=False)[col].mean().sort_values("ga_weeks")
        x, y = g["ga_weeks"].to_numpy(), g[col].to_numpy()
        c = np.full(len(grid), np.nan)
        inside = (grid >= x[0]) & (grid <= x[-1])
        c[inside] = np.interp(grid[inside], x, y)
        measured.append(inside)
        if extend:
            before, after = grid < x[0], grid > x[-1]
            c[before] = y[0] + _end_slope(x, y) * (grid[before] - x[0])
            c[after] = y[-1] + _end_slope(x[::-1], y[::-1]) * (grid[after] - x[-1])
            c[before | after] = np.maximum(c[before | after], 0.0)
        curves.append(c)
    curves = np.vstack(curves)
    n = np.isfinite(curves).sum(axis=0)
    with warnings.catch_warnings():               # ages covered by one series: no SD
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(curves, axis=0)
        sd = np.where(n >= 2, np.nanstd(curves, axis=0, ddof=1), np.nan)
    return pd.DataFrame({"ga_weeks": grid, "mean": mean, "sd": sd, "n": n,
                         "n_measured": np.vstack(measured).sum(axis=0)})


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


def wrap(text, fig=None, width=150):
    """Caption text broken into lines, so it never runs past the figure
    (about 14 characters of 9.5 pt text per inch of figure width)."""
    import textwrap
    if fig is not None:
        width = max(60, int(fig.get_figwidth() * 14))
    return textwrap.fill(text, width)


CURVE_NOTES = {
    "trajectories": "Line: mean of the subjects' trajectories (each joined between its sessions; "
                    "a series that starts later or ends earlier is continued along its nearest three sessions), "
                    "from the first to the last session; shaded: ± 1 SD.",
    "smooth": "Line: Gaussian-weighted mean of all sessions (bandwidth 0.7 week); "
              "shaded: weighted ± 1 SD.",
}


def smooth_curve(df, col, bandwidth=0.7, step=0.1):
    """Gaussian-weighted mean of all points (bandwidth in weeks), from the first to the
    last session. No steps where a subject's series starts or stops, but the ends are
    pulled towards the neighbouring sessions instead of passing through the end dots."""
    d = df[np.isfinite(df["ga_weeks"]) & np.isfinite(df[col])]
    if d.empty:
        return pd.DataFrame(columns=["ga_weeks", "mean", "sd", "n"])
    x, y = d["ga_weeks"].to_numpy(), d[col].to_numpy()
    grid = np.append(np.arange(x.min(), x.max(), step), x.max())
    w = np.exp(-0.5 * ((grid[:, None] - x[None, :]) / bandwidth) ** 2)
    m = (w * y).sum(1) / w.sum(1)
    sd = np.sqrt((w * (y - m[:, None]) ** 2).sum(1) / w.sum(1))
    return pd.DataFrame({"ga_weeks": grid, "mean": m, "sd": sd, "n": w.sum(1)})


def scatter_with_mean(ax, df, col, colour, label, curve="trajectories"):
    """Every row as a dot; the mean of the subjects' trajectories as a line from the first
    to the last session, with a light band of +/- 1 SD. Returns the mean-curve table."""
    if col not in df or df[col].notna().sum() == 0:
        return None
    ax.scatter(df["ga_weeks"], df[col], s=22, color=colour, alpha=0.45, linewidths=0, zorder=2)
    c = smooth_curve(df, col) if curve == "smooth" else mean_curve(df, col)
    ax.fill_between(c["ga_weeks"], c["mean"] - c["sd"], c["mean"] + c["sd"], color=colour,
                    alpha=0.12, linewidth=0, zorder=1)
    ax.plot(c["ga_weeks"], c["mean"], color=colour, lw=2.4, label=label, zorder=3)
    return c


def exclude_rows(df, specs):
    """Drop SUBJECT or SUBJECT:HEMI pairs, e.g. ["Filoutte:R"]."""
    for spec in specs or []:
        name, _, hemi = spec.partition(":")
        sel = df["subject_name"].str.lower() == name.replace("sub-", "").lower()
        if hemi:
            sel &= df[hemi_column(df)].str.upper() == hemi.upper()
        print(f"  excluded {spec}: {int(sel.sum())} rows")
        df = df[~sel]
    return df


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
    print(f"  {len(out_df)} rows, {out_df['subject_name'].nunique()} subjects -> {out}")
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