#!/usr/bin/env python3
"""
Between-subject variability of each sulcus, per band (B3 to B6) and for the AFP.

Two figures, each made for two measures:
    power   absolute band power in the sulcus (AFP: folding_power_B1_Bn)
    share   the sulcus's share of the hemisphere's power in that band
            (band_power_share_of_hemi_B<k>; AFP: folding_power_B1_Bn / hemisphere AFP),
            which removes differences in overall hemisphere size and folding

1. Deviation from the group mean. For each sulcus, every session of every subject is
   compared with the group mean trajectory at the same age (mean of the subjects'
   trajectories, as in the other GA figures), as a percentage difference:
   100 * (value / mean - 1), so 0 = at the mean, +20 % = 20 % above it.
   One line per subject, sulci in rows, hemispheres in columns, the same y axis
   everywhere so sulci compare directly.
2. Summary. Each subject's average percentage difference over its sessions, one dot per
   subject per sulcus, with the range between subjects; the "spread" is the SD across
   subjects of those averages, in percentage points. A heatmap gives the spread for
   every sulcus and band at once.

--scale log uses log2(value / mean) instead (averages and SD taken on that scale, then
written back as %), which treats x2 and x0.5 as the same distance from the mean.

Sessions where the group mean power of that band in the sulcus is below --min-frac
(default 10 %) of its maximum are left out: early on B5 and B6 are close to zero and
ratios of near-zero values say nothing.

Usage:
    $PYTHON plot_sulcus_variability.py --texture dpfstar
    $PYTHON plot_sulcus_variability.py --texture dpfstar --measure share --rois STS CS
    $PYTHON plot_sulcus_variability.py --texture dpfstar --exclude Filoutte:R
    $PYTHON plot_sulcus_variability.py --texture dpfstar --scale log

Output, in <out>/<scale>/<measure>/ (default out: analysis_pooled/figures_ga/sulcus_variability):
    deviation_B<k>_<measure>.png, deviation_AFP_<measure>.png   figure 1, one per band
    summary_<measure>.png                                        figure 2, all bands
    per_band/summary_B<k>_<measure>.png                          figure 2, one per band
    spread_heatmap_<measure>.png                                 spread, sulcus x band
    deviations_<measure>.csv, summary_<measure>.csv              the numbers
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

import babofet_ga as ga

BAND_TEXT = {3: "#B8860B", 4: ga.BAND_COLOURS[4], 5: ga.BAND_COLOURS[5], 6: ga.BAND_COLOURS[6]}
DARK = "#3D3B37"
GREY = "#55534F"
SCALE = "pct"          # set from --scale in main(): "pct" or "log"
MEASURES = {"power": "absolute band power", "share": "share of the hemisphere's band power"}
PCT_TICKS = [-90, -75, -50, -33, -20, -10, 0, 10, 25, 50, 100, 200, 400]


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_rois(texture, rois, exclude):
    files = sorted(glob.glob(f"{ga.POOLED}/roi_*_{texture}_native_values.csv"))
    if not files:
        raise SystemExit(f"no {ga.POOLED}/roi_*_{texture}_native_values.csv (run propagate_roi.py)")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.drop_duplicates(subset=["subject", "hemi", "session", "region"], keep="last")
    if rois:
        df = df[df["region"].isin(rois)]
    df = ga.exclude_rows(ga.add_ga(df), exclude)
    # hemisphere AFP from the ROI table: hemisphere power per band = ROI power / share
    hemi_afp = pd.Series(0.0, index=df.index)
    for b in range(1, 8):
        p, s = f"band_power_B{b}", f"band_power_share_of_hemi_B{b}"
        if p in df and s in df:
            hemi_afp += (df[p] / df[s].where(df[s] > 0)).fillna(0)
    df["afp_share_of_hemi"] = df["folding_power_B1_Bn"] / hemi_afp.where(hemi_afp > 0)
    return df


def items(bands):
    """(key, title, title colour, power column, share column) for each band and the AFP."""
    out = [(f"B{b}", f"B{b} band power", BAND_TEXT.get(b, DARK), f"band_power_B{b}",
            f"band_power_share_of_hemi_B{b}") for b in bands]
    out.append(("AFP", "AFP (analysed folding power)", DARK, "folding_power_B1_Bn",
                "afp_share_of_hemi"))
    return out


def deviations(df, value_col, power_col, min_frac):
    """Difference from the group mean at the same age, per sulcus and hemisphere:
    pct_dev = 100 * (value / mean - 1) and log2_dev = log2(value / mean); `dev` is the
    one used for the figures (--scale)."""
    hcol = ga.hemi_column(df)
    parts = []
    for (region, hemi), d in df.groupby(["region", hcol]):
        d = d[np.isfinite(d[value_col]) & np.isfinite(d[power_col])]
        if d["subject_name"].nunique() < 2:
            continue
        c = ga.mean_curve(d, value_col)
        cp = ga.mean_curve(d, power_col)
        x = d["ga_weeks"].to_numpy()
        v = d[value_col].to_numpy()
        m = np.interp(x, c["ga_weeks"], c["mean"])
        mp = np.interp(x, cp["ga_weeks"], cp["mean"])
        ok = (m > 0) & (v > 0) & (mp >= min_frac * np.nanmax(cp["mean"]))
        log2_dev = np.full(len(v), np.nan)
        log2_dev[ok] = np.log2(v[ok] / m[ok])
        pct_dev = 100 * (np.exp2(log2_dev) - 1)          # = 100 * (value / mean - 1)
        parts.append(pd.DataFrame({
            "region": region, "hemi": hemi, "subject_name": d["subject_name"].to_numpy(),
            "session": d["session"].to_numpy(), "ga_weeks": x, "value": v,
            "group_mean": m, "pct_dev": pct_dev, "log2_dev": log2_dev,
            "dev": pct_dev if SCALE == "pct" else log2_dev}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def to_pct(x):
    """A value on the plotting scale, as a percentage."""
    return x if SCALE == "pct" else 100 * (np.exp2(x) - 1)


def summarise(dev):
    """Each subject's average difference over its sessions, and the spread between
    subjects (SD of those averages, n - 1). With --scale pct: plain averages of the
    percentage differences, spread in percentage points."""
    per = (dev.groupby(["region", "hemi", "subject_name"])["dev"]
           .agg(mean_dev="mean", n_sessions="count").reset_index())
    per = per[per["n_sessions"] > 0]
    per["mean_pct_dev"] = to_pct(per["mean_dev"])
    spread = (per.groupby(["region", "hemi"])["mean_dev"]
              .agg(sd_dev=lambda s: s.std(ddof=1), lo="min", hi="max", n_subjects="count")
              .reset_index())
    spread["spread_pct"] = to_pct(spread["sd_dev"])
    spread["range_pct"] = to_pct(spread["hi"] - spread["lo"])
    spread["scale"] = SCALE
    return per, spread


# --------------------------------------------------------------------------- #
# plotting helpers
# --------------------------------------------------------------------------- #
def pct_axis(ax, lim, axis="y", gap=0.2):
    if SCALE == "pct":
        from matplotlib.ticker import FuncFormatter, MaxNLocator
        setlim = ax.set_ylim if axis == "y" else ax.set_xlim
        a = ax.yaxis if axis == "y" else ax.xaxis
        setlim(-lim, lim)
        a.set_major_locator(MaxNLocator(nbins=5 if axis == "y" else 4, symmetric=True,
                                        steps=[1, 2, 2.5, 5, 10]))
        a.set_major_formatter(FuncFormatter(lambda v, _: "0" if abs(v) < 1e-9 else f"{v:+.0f} %"))
        return
    # keep 0, then add ticks outward on each side, never closer than a fifth of the range
    ticks = [0]
    for side in (1, -1):
        last = 0.0
        for p in sorted((p for p in PCT_TICKS if p * side > 0), key=abs):
            q = np.log2(1 + p / 100)
            if abs(q) <= lim * 1.001 and abs(q - last) >= gap * lim:
                ticks.append(p)
                last = q
    ticks.sort()
    pos = [np.log2(1 + p / 100) for p in ticks]
    labels = ["0" if p == 0 else f"{p:+d} %" for p in ticks]
    if axis == "y":
        ax.set_ylim(-lim, lim)
        ax.set_yticks(pos, labels)
    else:
        ax.set_xlim(-lim, lim)
        ax.set_xticks(pos, labels)


def limit(values, floor=None):
    if floor is None:
        floor = 25.0 if SCALE == "pct" else np.log2(1.25)
    v = np.abs(np.asarray(values, float))
    v = v[np.isfinite(v)]
    return max(floor, 1.1 * v.max()) if v.size else floor


def footer(fig, sub, handles, labels, note, legend_title="Subject"):
    if handles:
        sub.legend(handles, labels, loc="upper center", ncol=len(handles), title=legend_title,
                   fontsize=11, title_fontsize=11, markerscale=1.6)
    sub.text(0.01, 0.5, ga.wrap(note, fig), ha="left", va="top", fontsize=10, color=GREY)


def subject_handles(axes):
    seen = {}
    for ax in np.ravel(axes):
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    labels = [s for s in ga.SUBJECTS if s in seen]
    return [seen[s] for s in labels], labels


def spread_text(spread, region, hemi):
    row = spread[(spread["region"] == region) & (spread["hemi"] == hemi)]
    if row.empty or not np.isfinite(row["spread_pct"].iloc[0]):
        return None
    return f"spread ±{row['spread_pct'].iloc[0]:.0f} %"


# --------------------------------------------------------------------------- #
# figure 1: deviation from the group mean
# --------------------------------------------------------------------------- #
def fig_deviation(plt, dev, spread, regions, item, measure, note):
    key, title, colour = item[:3]
    n = len(regions)
    fig = plt.figure(figsize=(12, 1.85 * n + 3.0), layout="constrained")
    top, foot = fig.subfigures(2, 1, height_ratios=[1.85 * n + 1.2, 1.45])
    axes = top.subplots(n, 2, sharex=True, sharey=True, squeeze=False)
    lim = limit(dev["dev"])
    for i, r in enumerate(regions):
        for j, h in enumerate(("L", "R")):
            ax = axes[i, j]
            ax.axhline(0, color=DARK, lw=1.3, zorder=1)
            d = dev[(dev["region"] == r) & (dev["hemi"] == h)]
            for s in ga.SUBJECTS:
                g = d[(d["subject_name"] == s) & d["dev"].notna()].sort_values("ga_weeks")
                if not g.empty:
                    ax.plot(g["ga_weeks"], g["dev"], "-o", color=ga.SUBJECT_COLOURS[s],
                            lw=1.8, ms=4.5, label=s, zorder=3)
            t = spread_text(spread, r, h)
            if t:
                ax.text(0.99, 0.94, t, transform=ax.transAxes, ha="right", va="top",
                        fontsize=9.5, color=GREY)
            if i == 0:
                ax.set_title(ga.HEMI_NAMES[h], loc="left", fontsize=12)
            if j == 0:
                ax.set_ylabel(r, fontsize=12, fontweight="bold", color=DARK)
            if i == n - 1:
                ax.set_xlabel("gestational age (weeks)")
            pct_axis(ax, lim)
    top.suptitle(f"{title} ({MEASURES[measure]}): each subject's difference from the "
                 "group mean, per sulcus", x=0.01, ha="left", fontsize=14,
                 fontweight="bold", color=colour)
    footer(fig, foot, *subject_handles(axes), note)
    return fig


# --------------------------------------------------------------------------- #
# figure 2: summary per subject and sulcus
# --------------------------------------------------------------------------- #
def draw_summary(ax, per, spread, regions, hemi, lim):
    offsets = dict(zip(ga.SUBJECTS, np.linspace(-0.2, 0.2, len(ga.SUBJECTS))))
    ax.axvline(0, color=DARK, lw=1.2, zorder=1)
    for y, r in enumerate(regions):
        p = per[(per["region"] == r) & (per["hemi"] == hemi)]
        if p.empty:
            continue
        ax.plot([p["mean_dev"].min(), p["mean_dev"].max()], [y, y],
                color="#D3D0C8", lw=9, solid_capstyle="round", zorder=2)
        for s, v in zip(p["subject_name"], p["mean_dev"]):
            ax.scatter(v, y + offsets[s], s=55, color=ga.SUBJECT_COLOURS[s],
                       edgecolor="#FCFCFB", linewidth=1.5, zorder=3, label=s)
        t = spread_text(spread, r, hemi)
        if t:
            ax.text(0.98, y - 0.3, t, transform=ax.get_yaxis_transform(),
                    va="bottom", ha="right", fontsize=9, color=GREY)
    ax.set_yticks(range(len(regions)), regions)
    ax.set_ylim(len(regions) - 0.45, -0.75)
    ax.grid(axis="y", visible=False)
    pct_axis(ax, lim, axis="x", gap=0.32)
    ax.tick_params(axis="x", labelsize=9.5)


def scale_words():
    return "" if SCALE == "pct" else " (log scale)"


def summary_note():
    how = ("the plain average of its percentage differences" if SCALE == "pct" else
           "the average of log2(value / mean), written back as %")
    unit = "percentage points" if SCALE == "pct" else "%, from the SD of the log2 averages"
    return (f"Dots: each subject's average difference from the group mean over its sessions "
            f"({how}; 0 = the mean). Grey bar: range between subjects. 'spread': the SD "
            f"across subjects of those averages, in {unit} (a subject typically sits that "
            "far from the mean). A subject that is far from 0 in every band and sulcus "
            "differs overall; one far from 0 in a single sulcus differs in that sulcus.")


def fig_summary(plt, per, spread, regions, its, measure, note):
    ncol = len(its)
    nr = len(regions)
    h_panel = 0.5 * nr + 1.3
    fig = plt.figure(figsize=(3.2 * ncol + 1.5, 2 * h_panel + 2.9), layout="constrained")
    top, foot = fig.subfigures(2, 1, height_ratios=[2 * h_panel + 0.6, 1.9])
    axes = top.subplots(2, ncol, sharey=True, squeeze=False)
    lim = limit(pd.concat([p["mean_dev"] for p in per.values()]))
    for j, it in enumerate(its):
        key, title, colour = it[:3]
        for i, h in enumerate(("L", "R")):
            ax = axes[i, j]
            draw_summary(ax, per[key], spread[key], regions, h, lim)
            ax.set_title((f"{title}\n" if i == 0 else "") + ga.HEMI_NAMES[h], loc="left",
                         fontsize=11, color=colour if i == 0 else DARK)
        axes[1, j].set_xlabel("difference from the group mean", fontsize=10)
    top.suptitle(f"How far each subject sits from the group mean, per sulcus "
                 f"({MEASURES[measure]})", x=0.01, ha="left", fontsize=14, fontweight="bold")
    footer(fig, foot, *subject_handles(axes), summary_note() + " " + note)
    return fig


def fig_summary_band(plt, per, spread, regions, it, measure, note):
    key, title, colour = it[:3]
    nr = len(regions)
    fig = plt.figure(figsize=(11, 0.55 * nr + 4.4), layout="constrained")
    top, foot = fig.subfigures(2, 1, height_ratios=[0.55 * nr + 2.0, 2.0])
    axes = top.subplots(1, 2, sharey=True, squeeze=False)
    lim = limit(per["mean_dev"])
    for j, h in enumerate(("L", "R")):
        draw_summary(axes[0, j], per, spread, regions, h, lim)
        axes[0, j].set_title(ga.HEMI_NAMES[h], loc="left", fontsize=12)
        axes[0, j].set_xlabel(f"difference from the group mean{scale_words()}")
    top.suptitle(f"{title} ({MEASURES[measure]}): each subject's average difference from "
                 "the group mean", x=0.01, ha="left", fontsize=13, fontweight="bold",
                 color=colour)
    footer(fig, foot, *subject_handles(axes), summary_note() + " " + note)
    return fig


def fig_heatmap(plt, spread, regions, its, measure):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("spread", ["#F4F3EF", "#2F3E57"])
    keys = [it[0] for it in its]
    mats = {}
    for h in ("L", "R"):
        m = np.full((len(regions), len(keys)), np.nan)
        for j, k in enumerate(keys):
            s = spread[k].set_index(["region", "hemi"])["spread_pct"]
            for i, r in enumerate(regions):
                m[i, j] = s.get((r, h), np.nan)
        mats[h] = m
    vmax = np.nanmax([np.nanmax(m) for m in mats.values()]) if regions else 1
    fig = plt.figure(figsize=(1.25 * len(keys) * 2 + 3, 0.6 * len(regions) + 3.6),
                     layout="constrained")
    top, foot = fig.subfigures(2, 1, height_ratios=[0.6 * len(regions) + 2.0, 1.3])
    axes = top.subplots(1, 2, sharey=True)
    for ax, h in zip(axes, ("L", "R")):
        m = mats[h]
        im = ax.imshow(m, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
        ax.grid(False)
        for (i, j), v in np.ndenumerate(m):
            if np.isfinite(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=10,
                        color="#FCFCFB" if v > 0.55 * vmax else DARK)
        ax.set_xticks(range(len(keys)), keys)
        ax.set_yticks(range(len(regions)), regions)
        ax.set_title(ga.HEMI_NAMES[h], loc="left", fontsize=12)
        for lab, k in zip(ax.get_xticklabels(), keys):
            lab.set_color(BAND_TEXT.get(int(k[1:]), DARK) if k.startswith("B") else DARK)
    top.colorbar(im, ax=axes, label="spread between subjects (%)", shrink=0.9)
    top.suptitle(f"Spread between subjects, per sulcus and band ({MEASURES[measure]})",
                 x=0.01, ha="left", fontsize=14, fontweight="bold")
    foot.text(0.01, 0.85, ga.wrap(
        "Each cell: SD across subjects of their average difference from the group mean, in "
        + ("percentage points. " if SCALE == "pct" else "% (from the log2 scale). ") +
        "Higher = the subjects differ more in that sulcus and band. With 4 subjects these are "
        "descriptive values, not estimates with tight bounds.", fig),
        ha="left", va="top", fontsize=10, color=GREY)
    return fig


# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--texture", default="sulc", help="registrations that carried the regions")
    p.add_argument("--rois", nargs="*", default=None, help="regions to plot (default: all)")
    p.add_argument("--measure", nargs="+", choices=list(MEASURES), default=["power", "share"])
    p.add_argument("--bands", nargs="+", type=int, default=[3, 4, 5, 6])
    p.add_argument("--min-frac", type=float, default=0.10,
                   help="leave out sessions where the mean band power in the sulcus is below "
                        "this fraction of its maximum (default 0.10)")
    p.add_argument("--scale", choices=["pct", "log"], default="pct",
                   help="pct: plain percentage differences and their averages (default); "
                        "log: log2(value / mean)")
    p.add_argument("--exclude", nargs="*", default=[],
                   help='leave out a subject or subject:hemisphere, e.g. "Filoutte:R"')
    p.add_argument("--out", default=f"{ga.POOLED}/figures_ga/sulcus_variability")
    args = p.parse_args()
    global SCALE
    SCALE = args.scale

    plt = ga.plot_style()
    df = load_rois(args.texture, args.rois, args.exclude)
    regions = sorted(df["region"].unique())
    its = items(args.bands)
    n_subj = df["subject_name"].nunique()

    for measure in args.measure:
        out = f"{args.out}/{args.scale}/{measure}"
        os.makedirs(f"{out}/per_band", exist_ok=True)
        note = (f"{n_subj} subjects. Sessions where the mean power of the band in the sulcus "
                f"is below {100 * args.min_frac:.0f} % of its maximum are left out.")
        if measure == "share":
            note += (" Share: the sulcus's power in that band divided by the hemisphere's power "
                     "in the same band (AFP: sulcus AFP / hemisphere AFP), so differences in "
                     "overall hemisphere size or folding are removed.")
        devs, pers, spreads = [], {}, {}
        for it in its:
            key, _, _, pcol, scol = it
            vcol = pcol if measure == "power" else scol
            if vcol not in df:
                print(f"  {vcol} not in the ROI tables: {key} skipped")
                continue
            dev = deviations(df, vcol, pcol, args.min_frac)
            if dev.empty:
                continue
            per, spread = summarise(dev)
            pers[key], spreads[key] = per, spread
            devs.append(dev.assign(item=key))
            how = ("its percentage difference from the mean of the subjects' trajectories at "
                   "the same age, 100 x (value / mean - 1)" if SCALE == "pct" else
                   "its value divided by the mean of the subjects' trajectories at the same "
                   "age, on a log scale (+100 % = twice the mean, -50 % = half)")
            dev_note = (f"Each line is one subject: {how}. A line that stays on one side of 0 is a "
                        "subject with consistently more or less in that sulcus; lines crossing 0 "
                        "back and forth are differences in timing or noise. 'spread': SD across "
                        "subjects of their average difference. " + note)
            fig = fig_deviation(plt, dev, spread, regions, it, measure, dev_note)
            fig.savefig(f"{out}/deviation_{key}_{measure}.png", dpi=170, bbox_inches="tight")
            plt.close(fig)
            fig = fig_summary_band(plt, per, spread, regions, it, measure, note)
            fig.savefig(f"{out}/per_band/summary_{key}_{measure}.png", dpi=170,
                        bbox_inches="tight")
            plt.close(fig)
        if not devs:
            continue
        done = [it for it in its if it[0] in pers]
        fig = fig_summary(plt, pers, spreads, regions, done, measure, note)
        fig.savefig(f"{out}/summary_{measure}.png", dpi=170, bbox_inches="tight")
        plt.close(fig)
        fig = fig_heatmap(plt, spreads, regions, done, measure)
        fig.savefig(f"{out}/spread_heatmap_{measure}.png", dpi=170, bbox_inches="tight")
        plt.close(fig)
        pd.concat(devs, ignore_index=True).to_csv(f"{out}/deviations_{measure}.csv", index=False)
        summary = pd.concat([pers[k].merge(spreads[k], on=["region", "hemi"]).assign(item=k)
                             for k in pers], ignore_index=True)
        summary.to_csv(f"{out}/summary_{measure}.csv", index=False)
        print(f"  {measure}: figures and tables in {out}")


if __name__ == "__main__":
    main()