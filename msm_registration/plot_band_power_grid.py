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
    by_sulcus/sulci_mean_band_power_grid_<measure>.png   sulci compared: one line per sulcus,
    by_sulcus/per_band/sulci_mean_B<k>_<measure>.png     the mean over subjects (+/- 1 SD)
    by_sulcus/sulci_<Subject>_...                        one subject's sulci (--each-subject)
    roi_<ROI>_AFP_<measure>.png, by_sulcus/sulci_mean_AFP_<measure>.png, ...
                                                         analysed folding power (AFP): the
                                                         SPANGY's AFP column (--afp-bands to sum bands)
    by_sulcus/variability/variability_cv_<measure>.png   between-subject variability of each
    by_sulcus/variability/per_band/variability_cv_B<k>_<measure>.png   sulcus, per band and AFP,
                                                         across age (CV = SD / mean; --variability sd)

--by subject | sulcus | both (default both) chooses which of the two kinds is drawn.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import babofet_ga as ga   # noqa: E402

MEASURES = {   # whole-hemisphere prefix, ROI prefix, y label
    "power":   ("band_power_B", "band_power_B", "band power"),
    "prop":    ("band_prop_B", "band_power_rel_B", "share of folding power"),
    "density": (None, "band_power_density_B", "band power per mm²"),
}
BAND_TEXT = {3: "#B8860B", 4: ga.BAND_COLOURS[4], 5: ga.BAND_COLOURS[5], 6: ga.BAND_COLOURS[6]}


# sulcus colours: kept apart from the subject colours (purple, orange, teal, grey), so a
# sulcus line is not read as a subject in the other figures
REGION_PALETTE = ["#C51B7D", "#8C510A", "#3F4FA8", "#E08214", "#1B7837", "#6A6A6A",
                  "#B2182B", "#01665E"]


def region_colours(regions):
    return {r: REGION_PALETTE[i % len(REGION_PALETTE)] for i, r in enumerate(sorted(regions))}


def draw_band(axes, df, col, log=False, by="subject", colours=None):
    """One left and one right panel for one band. by="subject": one line per subject (its
    sessions joined). by="region": one line per sulcus, the mean over subjects (as in the
    mean-curve plots), with its sessions as faint dots and a light +/- 1 SD band."""
    handles = {}
    groups = ga.SUBJECTS if by == "subject" else sorted(df["region"].unique())
    key = "subject_name" if by == "subject" else "region"
    colours = colours or (ga.SUBJECT_COLOURS if by == "subject" else region_colours(groups))
    for ax, hemi in zip(axes, ("L", "R")):
        d = df[df[ga.hemi_column(df)] == hemi]
        for g in groups:
            ds = d[d[key] == g]
            if ds.empty or col not in ds or ds[col].notna().sum() == 0:
                continue
            if by == "subject":
                ds = ds.groupby("ga_weeks", as_index=False)[col].mean().sort_values("ga_weeks")
                (h,) = ax.plot(ds["ga_weeks"], ds[col], color=colours[g], lw=1.8, marker="o",
                               ms=4, label=g)
            else:
                ax.scatter(ds["ga_weeks"], ds[col], s=12, color=colours[g], alpha=0.3,
                           linewidths=0, zorder=2)
                c = ga.mean_curve(ds, col)
                ax.fill_between(c["ga_weeks"], c["mean"] - c["sd"], c["mean"] + c["sd"],
                                color=colours[g], alpha=0.10, linewidth=0, zorder=1)
                (h,) = ax.plot(c["ga_weeks"], c["mean"], color=colours[g], lw=2.2, label=g,
                               zorder=3)
            handles[g] = h
        ax.set_title(ga.HEMI_NAMES[hemi], loc="left", fontsize=11)
        ax.set_xlabel("gestational age (weeks)", fontsize=10)
        if log:
            ax.set_yscale("log")
    return handles


def legend_below(fig, handles, title, fontsize=13):
    names = list(handles)
    fig.legend([handles[n] for n in names], names, loc="upper center",
               bbox_to_anchor=(0.5, -0.005), ncol=min(len(names), 6), fontsize=fontsize,
               title=title, title_fontsize=fontsize, handlelength=2.4, columnspacing=2.0)


def band_figure(plt, df, col_prefix, ylabel, title, b, log=False, by="subject", note=None):
    """One band on its own: left and right panels, shared y axis."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), sharey=True, layout="constrained")
    handles = draw_band(axes, df, f"{col_prefix}{b}", log, by)
    axes[0].set_ylabel(f"B{b} {ylabel}", fontsize=10)
    fig.suptitle(f"{title}: B{b} band power", x=0.005, ha="left", fontsize=15,
                 fontweight="bold", color=BAND_TEXT[b])
    legend_below(fig, handles, "Subject" if by == "subject" else "Sulcus", fontsize=11)
    if note:
        fig.text(0.005, -0.16, ga.wrap(note, fig), ha="left", va="top", fontsize=9.5,
                 color="#55534F")
    return fig


def grid_figure(plt, df, col_prefix, ylabel, title, bands, log=False, by="subject", note=None):
    """2 x 2 blocks (one per band), each with a left and a right hemisphere panel."""
    fig = plt.figure(figsize=(19, 10.5), layout="constrained")
    subfigs = fig.subfigures(2, 2, wspace=0.04, hspace=0.05)
    handles = {}
    for sf, b in zip(subfigs.flat, bands):
        axes = sf.subplots(1, 2, sharey=True)
        handles.update(draw_band(axes, df, f"{col_prefix}{b}", log, by))
        axes[0].set_ylabel(f"B{b} {ylabel}", fontsize=10)
        sf.suptitle(f"B{b} band power", color=BAND_TEXT[b], fontsize=15, fontweight="bold")
    fig.suptitle(title, x=0.005, ha="left", fontsize=18, fontweight="bold")
    legend_below(fig, handles, "Subject" if by == "subject" else "Sulcus")
    if note:
        fig.text(0.005, -0.075, ga.wrap(note, fig), ha="left", va="top", fontsize=10.5,
                 color="#55534F")
    return fig


AFP_TEXT = "#3D3B37"


AFP_COLUMNS = ("analyze_folding_power", "folding_power_B1_Bn")   # whole hemisphere, ROI


def add_afp(df, prefix, bands=None, measure="power"):
    """Analysed folding power (AFP). By default the AFP column SPANGY already wrote:
    analyze_folding_power in the whole-hemisphere CSV, folding_power_B1_Bn in the ROI
    tables (power of B1 to the last band, B7 included where the mesh has one; B7 is
    below 0.5 % of the AFP in this dataset). For --measure density it is divided by the
    ROI area. With `bands` (--afp-bands) the listed bands are summed instead."""
    df = df.copy()
    if bands:
        cols = [f"{prefix}{b}" for b in bands if f"{prefix}{b}" in df]
        df["afp"] = df[cols].sum(axis=1, min_count=len(cols)) if cols else float("nan")
        return df
    col = next((c for c in AFP_COLUMNS if c in df), None)
    if col is None:
        print("  no AFP column in the table: summing B1 to B6 instead")
        return add_afp(df, prefix, [1, 2, 3, 4, 5, 6], measure)
    df["afp"] = df[col]
    if measure == "density":
        df["afp"] = df["afp"] / df["roi_area_mm2"]
    return df


def afp_label(bands=None):
    if not bands:
        return "AFP"
    return f"AFP (B{bands[0]} to B{bands[-1]})" if list(bands) == list(
        range(bands[0], bands[-1] + 1)) else "AFP (" + " + ".join(f"B{b}" for b in bands) + ")"


def single_figure(plt, df, col, ylabel, title, colour, log=False, by="subject", note=None):
    """One measure (here the AFP): left and right panels, shared y axis."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), sharey=True, layout="constrained")
    handles = draw_band(axes, df, col, log, by)
    axes[0].set_ylabel(ylabel, fontsize=10)
    fig.suptitle(title, x=0.005, ha="left", fontsize=15, fontweight="bold", color=colour)
    legend_below(fig, handles, "Subject" if by == "subject" else "Sulcus", fontsize=11)
    if note:
        fig.text(0.005, -0.16, ga.wrap(note, fig), ha="left", va="top", fontsize=9.5,
                 color="#55534F")
    return fig


def gaussian_smooth(x, y, bandwidth):
    """Gaussian-weighted running mean of y over x (bandwidth in weeks), ignoring NaN."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if bandwidth <= 0 or len(x) < 3:
        return y
    ok = np.isfinite(y)
    w = np.exp(-0.5 * ((x[:, None] - x[None, ok]) / bandwidth) ** 2)
    return (w * y[ok]).sum(1) / w.sum(1)


def variability_curve(d, col, stat, bandwidth=0.5, min_subjects=2):
    """Between-subject variability of one sulcus at each age: SD, or CV = SD / mean (in %).
    SD and mean are taken across the subjects' trajectories (as in the mean curves),
    lightly smoothed over age (Gaussian, `bandwidth` weeks) so the kinks where the joined
    series change direction do not show as noise. Only ages where at least `min_subjects`
    subjects have real sessions (no continued series)."""
    c = ga.mean_curve(d, col)
    c = c[c["n_measured"] >= min_subjects]
    if c.empty:
        return c["ga_weeks"], c["sd"]
    sd = gaussian_smooth(c["ga_weeks"], c["sd"], bandwidth)
    if stat == "sd":
        return c["ga_weeks"], sd
    mean = gaussian_smooth(c["ga_weeks"], c["mean"], bandwidth)
    return c["ga_weeks"], np.where(mean > 0, 100 * sd / mean, np.nan)


def draw_variability(axes, df, col, stat, colours, bandwidth=0.5):
    handles = {}
    for ax, hemi in zip(axes, ("L", "R")):
        d = df[df[ga.hemi_column(df)] == hemi]
        for r in sorted(df["region"].unique()):
            x, v = variability_curve(d[d["region"] == r], col, stat, bandwidth)
            if len(x):
                (h,) = ax.plot(x, v, color=colours[r], lw=2.2, label=r)
                handles[r] = h
        ax.set_title(ga.HEMI_NAMES[hemi], loc="left", fontsize=11)
        ax.set_xlabel("gestational age (weeks)", fontsize=10)
    return handles


def save_variability(plt, rdf, prefix, ylabel, args):
    """How much the subjects differ, per sulcus and band, across gestational age."""
    out_dir = f"{args.out}/by_sulcus/variability"
    os.makedirs(f"{out_dir}/per_band", exist_ok=True)
    stat = args.variability
    ytxt = ("SD across subjects" if stat == "sd" else
            "coefficient of variation across subjects (%)")
    colours = region_colours(rdf["region"].unique())
    cols = [(f"{prefix}{b}", f"B{b} band power", BAND_TEXT[b], f"B{b}") for b in args.bands]
    if args.afp:
        cols.append(("afp", afp_label(args.afp_bands), AFP_TEXT, "AFP"))
    n = rdf["subject_name"].nunique()
    note = (f"Spread of the {n} subjects around the sulcus mean at each age: "
            + ("standard deviation, in the units of the measure. " if stat == "sd" else
               "coefficient of variation = SD / mean, so sulci of different size compare "
               "directly; 20 % means the subjects typically differ by a fifth of the mean. ")
            + "Shown only where at least 2 subjects have real sessions (no continued series); "
            f"smoothed over {args.var_smooth:g} week. "
            "Early ages, where power is close to 0, give unstable CVs.")

    # all bands together: one column per band, rows = hemispheres
    fig, axes = plt.subplots(2, len(cols), figsize=(4.6 * len(cols), 8.2), sharex=True,
                             squeeze=False, layout="constrained")
    handles = {}
    for j, (col, name, colour, _) in enumerate(cols):
        handles.update(draw_variability(axes[:, j], rdf, col, stat, colours,
                                        args.var_smooth))
        axes[0, j].set_title(f"{name}\n{ga.HEMI_NAMES['L']}", loc="left", fontsize=11,
                             color=colour)
        axes[1, j].set_title(ga.HEMI_NAMES["R"], loc="left", fontsize=11)
        if stat == "cv":
            for ax in axes[:, j]:
                ax.set_ylim(bottom=0)
    for i in range(2):
        axes[i, 0].set_ylabel(ytxt, fontsize=10)
    for ax in axes[0]:
        ax.set_xlabel("")
    fig.suptitle(f"Variability between subjects, per sulcus and band ({n} subjects)", x=0.005,
                 ha="left", fontsize=17, fontweight="bold")
    legend_below(fig, handles, "Sulcus")
    fig.text(0.005, -0.135, ga.wrap(note, fig), ha="left", va="top", fontsize=10.5,
             color="#55534F")
    out = f"{out_dir}/variability_{stat}_{args.measure}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  {out}")

    # each band (and AFP) on its own
    if args.per_band:
        for col, name, colour, tag in cols:
            fig, axes = plt.subplots(1, 2, figsize=(12.5, 5), sharey=True, layout="constrained")
            h = draw_variability(axes, rdf, col, stat, colours, args.var_smooth)
            axes[0].set_ylabel(ytxt, fontsize=10)
            if stat == "cv":
                axes[0].set_ylim(bottom=0)
            fig.suptitle(f"Variability between subjects: {name}", x=0.005, ha="left",
                         fontsize=15, fontweight="bold", color=colour)
            legend_below(fig, h, "Sulcus", fontsize=11)
            fig.text(0.005, -0.2, ga.wrap(note, fig), ha="left", va="top", fontsize=9.5,
                     color="#55534F")
            out = f"{out_dir}/per_band/variability_{stat}_{tag}_{args.measure}.png"
            fig.savefig(out, dpi=170, bbox_inches="tight")
            plt.close(fig)
            print(f"  {out}")


def save_all(plt, df, prefix, ylabel, name, label, args, out_dir=None, by="subject",
             title=None, note=None):
    """The grid figure and, unless --no-per-band, one figure per band."""
    out_dir = out_dir or args.out
    os.makedirs(out_dir, exist_ok=True)
    title = title or (f"{label}: band power of each subject and hemisphere across "
                      "gestational age")
    fig = grid_figure(plt, df, prefix, ylabel, title, args.bands, args.log, by, note)
    out = f"{out_dir}/{name}_band_power_grid_{args.measure}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  {out}")
    if args.per_band:
        os.makedirs(f"{out_dir}/per_band", exist_ok=True)
        for b in args.bands:
            fig = band_figure(plt, df, prefix, ylabel, label, b, args.log, by, note)
            out = f"{out_dir}/per_band/{name}_B{b}_{args.measure}.png"
            fig.savefig(out, dpi=170, bbox_inches="tight")
            plt.close(fig)
            print(f"  {out}")
    if args.afp:
        what = ("the summed power of those bands" if args.afp_bands else
                "SPANGY's analysed folding power, the power of B1 to the last band")
        afp_note = (f"{afp_label(args.afp_bands)}: {what}"
                    + (" inside the region. " if "region" in df else ". ") + (note or ""))
        fig = single_figure(plt, df, "afp", f"{afp_label(args.afp_bands)}, {ylabel}",
                            f"{label}: analysed folding power", AFP_TEXT, args.log, by,
                            afp_note)
        out = f"{out_dir}/{name}_AFP_{args.measure}.png"
        fig.savefig(out, dpi=170, bbox_inches="tight")
        plt.close(fig)
        print(f"  {out}")


def save_by_sulcus(plt, rdf, prefix, ylabel, args):
    """Sulci compared: one line per sulcus, mean over subjects, and one set per subject."""
    out_dir = f"{args.out}/by_sulcus"
    n = rdf["subject_name"].nunique()
    note = (f"Line: mean of the {n} subjects' trajectories for that sulcus (each joined between "
            "its sessions; a series that starts later or ends earlier is continued along its "
            "nearest three sessions); dots: sessions; shaded: ± 1 SD across subjects. "
            "Absolute band power grows with the size of the sulcus as well as with its folding; "
            "--measure density gives power per mm².")
    save_all(plt, rdf, prefix, ylabel, "sulci_mean", f"All sulci, mean of {n} subjects", args,
             out_dir, by="region",
             title=f"Band power of each sulcus across gestational age (mean of {n} subjects)",
             note=note)
    if args.each_subject:
        for subj in ga.SUBJECTS:
            ds = rdf[rdf["subject_name"] == subj]
            if ds.empty:
                continue
            save_all(plt, ds, prefix, ylabel, f"sulci_{subj}", f"All sulci, {subj}", args,
                     out_dir, by="region",
                     title=f"Band power of each sulcus across gestational age: {subj}",
                     note="Line: this subject's sessions, joined; dots: its sessions.")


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
    p.add_argument("--by", choices=["subject", "sulcus", "both"], default="both",
                   help="subject: one figure set per sulcus, a line per subject; sulcus: "
                        "sulci compared, a line per sulcus (mean over subjects); both (default)")
    p.add_argument("--no-afp", dest="afp", action="store_false",
                   help="leave out the analysed folding power (AFP) figures")
    p.add_argument("--afp-bands", nargs="+", type=int, default=None,
                   help="sum these bands instead of reading SPANGY's AFP column "
                        "(e.g. 4 5 6 for the fold bands only)")
    p.add_argument("--variability", choices=["cv", "sd"], default="cv",
                   help="between-subject variability curves per sulcus: cv (SD / mean, %%; "
                        "default) or sd")
    p.add_argument("--var-smooth", type=float, default=0.5,
                   help="smoothing of the variability curves, in weeks (0 = none)")
    p.add_argument("--each-subject", action="store_true",
                   help="with sulcus: also one figure set per subject, a line per sulcus")
    p.add_argument("--exclude", nargs="*", default=[],
                   help='leave out a subject or subject:hemisphere, e.g. "Filoutte:R"')
    p.add_argument("--out", default=f"{ga.POOLED}/figures_ga/grid")
    args = p.parse_args()

    plt = ga.plot_style()
    whole_prefix, roi_prefix, ylabel = MEASURES[args.measure]
    os.makedirs(args.out, exist_ok=True)
    if args.measure == "prop" and args.afp:
        print("  --measure prop: band shares add up to 1, so no AFP figure")
        args.afp = False

    files = sorted(glob.glob(f"{ga.POOLED}/roi_*_{args.texture}_native_values.csv"))
    if files:
        rdf = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        rdf = rdf.drop_duplicates(subset=["subject", "hemi", "session", "region"], keep="last")
        if args.rois:
            rdf = rdf[rdf["region"].isin(args.rois)]
        rdf = ga.exclude_rows(ga.add_ga(rdf), args.exclude)
        rdf = add_afp(rdf, roi_prefix, args.afp_bands, args.measure)
        if args.by in ("subject", "both"):
            for r in sorted(rdf["region"].unique()):
                save_all(plt, rdf[rdf["region"] == r], roi_prefix, ylabel, f"roi_{r}", r, args)
        if args.by in ("sulcus", "both"):
            save_by_sulcus(plt, rdf, roi_prefix, ylabel, args)
            save_variability(plt, rdf, roi_prefix, ylabel, args)
    else:
        print(f"  no analysis_pooled/roi_*_{args.texture}_native_values.csv (run propagate_roi.py)")

    if args.whole:
        if whole_prefix is None:
            print("  --measure density exists only for regions; whole-hemisphere figure skipped")
        else:
            wdf = ga.exclude_rows(ga.add_ga(pd.read_csv(args.csv)), args.exclude)
            wdf = add_afp(wdf, whole_prefix, args.afp_bands, args.measure)
            save_all(plt, wdf, whole_prefix, ylabel, "whole_hemisphere", "Whole hemisphere",
                     args)


if __name__ == "__main__":
    main()