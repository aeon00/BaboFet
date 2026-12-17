#!/usr/bin/env python3
"""
sweep_figures.py - figures of the MSM configuration sweep.

    summary   from results/: alignment vs distortion per configuration (the trade-off),
              every score per configuration, distortion tails per configuration
    pair      one registration (younger session onto the next): sulc and DPF-star of the
              younger session next to the older session's maps carried onto it, with the
              older session's deepest sulci drawn as lines; areal, shape distortion and
              relative expansion maps; distortion histograms and scores
    configs   one pair, every configuration in rows: older texture on the younger
              surface, younger texture with the older sulci, distortions, expansion
    timeline  one subject and hemisphere, one configuration: the OLDEST session's deepest
              sulci carried back through the chain of registrations onto every younger
              session (needs the MSM tools: run with env_setup.sh loaded)

Usage:
    sweep_figures.py summary  --root $SWEEP_ROOT
    sweep_figures.py pair     --root $SWEEP_ROOT --config proposed_aMSM_baboon --texture sulc \
                              --subject sub-Bibi --hemi L --ses-in ses-05 --ses-ref ses-06
    sweep_figures.py configs  --root $SWEEP_ROOT --subject sub-Bibi --hemi L --ses-in ses-05 \
                              --ses-ref ses-06 [--texture dpfstar] [--view lateral]
    sweep_figures.py timeline --root $SWEEP_ROOT --config proposed_aMSM_baboon --texture dpfstar \
                              --subject sub-Bibi --hemi L [--feature dpfstar]

Surfaces: the inflated surface of the younger session by default (--surface anat for the
white-matter mesh). Views assume RAS-like coordinates; --lateral-axis changes that
(direction out of the LEFT hemisphere's lateral surface, default -x).
Depth maps are shown as z-scores (each map divided by its own SD) with sulci positive, so
sessions of different depth compare by pattern; DPF-star's sign is matched to sulc.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import matplotlib                                           # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                             # noqa: E402
from matplotlib.cm import ScalarMappable                    # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb  # noqa: E402
from matplotlib.ticker import MaxNLocator                   # noqa: E402

import nibabel as nib                                       # noqa: E402
from surface_render import render, view_direction          # noqa: E402

INPUTS = "/envau/work/meca/users/dienye.h/python_files/Babofet/msm_inputs"
SURFACE, INK, INK2, GRID = "#FCFCFB", "#1B1B1A", "#55534F", "#E4E3DF"
DEPTH = LinearSegmentedColormap.from_list("depth", ["#F2E9D8", "#B9BEC4", "#22355C"])
SHAPE = LinearSegmentedColormap.from_list("shape", ["#F7F4FB", "#B9A7D8", "#4B2A86"])
OLDER_LINE, YOUNGER_LINE = "#E8590C", "#111111"
TEX_COLOURS = {"sulc": "#2A78D6", "dpfstar": "#EB6834"}
TEX_NAMES = {"sulc": "sulc", "dpfstar": "DPF-star"}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": "#C9C7C1", "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.titlesize": 11, "axes.labelsize": 10,
    "legend.fontsize": 9, "legend.frameon": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
})


# --------------------------------------------------------------------------- #
# files
# --------------------------------------------------------------------------- #
def in_prefix(inputs, sub, ses, hemi):
    return f"{inputs}/{sub}/{ses}/{sub}_{ses}_hemi-{hemi}"


def run_prefix(root, cfg, tex, sub, hemi, sa, sb):
    return f"{root}/runs/{cfg}/{tex}/{sub}/hemi-{hemi}/{sub}_hemi-{hemi}_{sa}_to_{sb}"


def load_surf(path):
    img = nib.load(path)
    return (np.asarray(img.agg_data("pointset"), float),
            np.asarray(img.agg_data("triangle"), int))


def load_cols(path):
    """{name: values} for a metric file (unnamed columns get their index)."""
    img = nib.load(path)
    out = {}
    for k, d in enumerate(img.darrays):
        name = d.meta.get("Name", str(k)) if d.meta is not None else str(k)
        out[name] = np.asarray(d.data, float).ravel()
    return out


def load1(path):
    return next(iter(load_cols(path).values()))


def zscore(x):
    x = np.asarray(x, float)
    s = np.nanstd(x)
    return (x - np.nanmean(x)) / (s if s > 0 else 1)


def oriented(x, ref):
    """x with its sign chosen so that it correlates positively with ref (sulc: + in sulci)."""
    ok = np.isfinite(x) & np.isfinite(ref)
    if ok.sum() > 10 and np.corrcoef(x[ok], ref[ok])[0, 1] < 0:
        return -x
    return x


def ga_label(sub, ses):
    try:
        import babofet_ga as ga
        d = ga.GA_DAYS.get(ga.short_name(sub), {}).get(ga.session_number(ses))
        return f"{ses} ({d / 7:.1f} wk)" if d else ses
    except Exception:
        return ses


def vertex_area(xyz, tri):
    a, b, c = xyz[tri[:, 0]], xyz[tri[:, 1]], xyz[tri[:, 2]]
    fa = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    return np.bincount(tri.ravel(), np.repeat(fa / 3, 3), minlength=len(xyz))


def fig_legend(fig, handles, labels, ncol, fontsize=9):
    """Legend under the panels ('outside' needs matplotlib >= 3.7; older: just below)."""
    try:
        return fig.legend(handles, labels, loc="outside lower center", ncol=ncol, fontsize=fontsize)
    except (ValueError, TypeError):
        return fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0),
                          ncol=ncol, fontsize=fontsize)


def colorbar(fig, cmap, vmin, vmax, ax, label, ticks=None, ticklabels=None, location="right"):
    sm = ScalarMappable(norm=Normalize(vmin, vmax), cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, location=location, shrink=0.75, pad=0.01, aspect=25)
    cb.set_label(label, fontsize=9)
    if ticks is not None:
        cb.set_ticks(ticks)
        if ticklabels is not None:
            cb.set_ticklabels(ticklabels)
    cb.outline.set_visible(False)
    return cb


LOG2_TICKS = ([-1, -0.585, 0, 0.585, 1], ["÷2", "÷1.5", "0", "×1.5", "×2"])


def views(args, hemi):
    return [(v, view_direction(hemi, v, args.lateral_axis)) for v in ("lateral", "medial")]


# --------------------------------------------------------------------------- #
# pair
# --------------------------------------------------------------------------- #
def pair_data(args, cfg, tex):
    a_in = in_prefix(args.inputs, args.subject, args.ses_in, args.hemi)
    run = run_prefix(args.root, cfg, tex, args.subject, args.hemi, args.ses_in, args.ses_ref)
    if not os.path.isfile(f"{run}.ref_on_in.func.gii"):
        return None
    surf = f"{a_in}.{'inflated' if args.surface == 'inflated' else 'anat'}.surf.gii"
    xyz, tri = load_surf(surf)
    own = {f: load1(f"{a_in}.{f}.func.gii") for f in ("sulc", "dpfstar")}
    own["dpfstar"] = oriented(own["dpfstar"], own["sulc"])
    mapped = load_cols(f"{run}.ref_on_in.func.gii")
    mapped["dpfstar"] = oriented(mapped["dpfstar"], mapped["sulc"])
    d = {"xyz": xyz, "tri": tri, "run": run,
         "own": {f: zscore(v) for f, v in own.items()},
         "mapped": {f: zscore(mapped[f]) for f in ("sulc", "dpfstar")},
         "areal": load1(f"{run}.areal.func.gii"),
         "shape": load1(f"{run}.shape.func.gii"),
         "expansion": load1(f"{run}.expansion.func.gii"),
         "metrics": json.load(open(f"{run}.metrics.json")),
         "w": vertex_area(*load_surf(f"{a_in}.anat.surf.gii"))}
    return d


def cmd_pair(args):
    d = pair_data(args, args.config, args.texture)
    if d is None:
        sys.exit("no results for this pair / config / texture")
    m = d["metrics"]
    young, old = ga_label(args.subject, args.ses_in), ga_label(args.subject, args.ses_ref)
    vw = views(args, args.hemi)
    fig = plt.figure(figsize=(17, 16.5), layout="constrained")
    rows = fig.subfigures(4, 1, height_ratios=[1, 1, 1, 1.05])
    pct = args.deep_pct

    for r, feat in enumerate(("sulc", "dpfstar")):
        sf = rows[r]
        axs = sf.subplots(1, 4)
        own, mp = d["own"][feat], d["mapped"][feat]
        lvl_old, lvl_young = np.nanpercentile(mp, pct), np.nanpercentile(own, pct)
        for k, (vname, view) in enumerate(vw):
            render(axs[k], d["xyz"], d["tri"], own, DEPTH, -2, 2, view, contour=mp, level=lvl_old)
            axs[k].set_title(f"{young} own, {vname}", fontsize=10)
            render(axs[2 + k], d["xyz"], d["tri"], mp, DEPTH, -2, 2, view,
                   contour2=own, level2=lvl_young)
            axs[2 + k].set_title(f"{old} carried onto {args.ses_in}, {vname}", fontsize=10)
        colorbar(sf, DEPTH, -2, 2, axs, "depth (z-score)", [-2, 0, 2], ["gyri −2", "0", "sulci +2"])
        sf.suptitle(f"{TEX_NAMES[feat]}: orange lines = deepest {100 - pct:g}% of {old}'s "
                    f"{TEX_NAMES[feat]} carried onto {args.ses_in}; black = deepest "
                    f"{100 - pct:g}% of {args.ses_in}'s own", fontsize=10.5, x=0.01, ha="left",
                    color=INK2)

    sf = rows[2]
    axs = sf.subplots(1, 4)
    for k, (vname, view) in enumerate(vw):
        render(axs[k], d["xyz"], d["tri"], d["areal"], "RdBu_r", -1, 1, view)
        axs[k].set_title(f"areal distortion log2 J, {vname}", fontsize=10)
        render(axs[2 + k], d["xyz"], d["tri"], d["shape"], SHAPE, 0, 1, view)
        axs[2 + k].set_title(f"shape distortion log2 R, {vname}", fontsize=10)
    colorbar(sf, "RdBu_r", -1, 1, axs[:2], "log2 J (area change of the registration)", *LOG2_TICKS)
    colorbar(sf, SHAPE, 0, 1, axs[2:], "log2 R (anisotropy: 1 = one direction stretched ×2 more)")
    sf.suptitle("Distortion of the registration on the sphere (blue: area shrunk, red: area "
                "stretched; shape: stretched more in one direction)", fontsize=10.5, x=0.01,
                ha="left", color=INK2)

    sf = rows[3]
    axs = sf.subplots(1, 4, gridspec_kw={"width_ratios": [1, 1, 1.15, 1.0]})
    for k, (vname, view) in enumerate(vw):
        render(axs[k], d["xyz"], d["tri"], d["expansion"], "RdBu_r", -1, 1, view)
        axs[k].set_title(f"relative expansion {args.ses_in} → {args.ses_ref}, {vname}",
                         fontsize=10)
    colorbar(sf, "RdBu_r", -1, 1, axs[:2], "log2 relative growth", *LOG2_TICKS)
    ax = axs[2]
    w = d["w"] / d["w"].sum()
    for key, col, lab in (("areal", "#2A78D6", "areal log2 J"), ("shape", "#6A3FA0", "shape log2 R"),
                          ("expansion", "#B3261E", "relative expansion")):
        x = d[key]
        ok = np.isfinite(x)
        ax.hist(np.clip(x[ok], -2, 2), bins=80, range=(-2, 2), weights=w[ok], histtype="step",
                color=col, lw=1.6, label=lab)
    ax.set_yscale("log")
    ax.set_xlabel("log2 value")
    ax.set_ylabel("fraction of cortex")
    ax.legend(loc="upper right")
    ax.set_title("distributions (weighted by cortical area)", fontsize=10)
    ax = axs[3]
    ax.axis("off")
    other = m.get("other_texture", "")
    lines = [f"config: {args.config}", f"driven by: {TEX_NAMES[args.texture]}", "",
             f"r {TEX_NAMES[args.texture]}  {m['corr_tex_before']:.3f} → {m['corr_tex_after']:.3f}",
             f"r curvature (held out)  {m.get('corr_curv_before', np.nan):.3f} → "
             f"{m.get('corr_curv_after', np.nan):.3f}"]
    if other:
        lines.append(f"r {TEX_NAMES[other]} (other)  {m.get('corr_other_before', np.nan):.3f} → "
                     f"{m.get('corr_other_after', np.nan):.3f}")
    lines += [f"Dice curvature sign  {m.get('dice_curv_before', np.nan):.3f} → "
              f"{m.get('dice_curv_after', np.nan):.3f}", "",
              f"areal |log2 J|: p95 {m['areal_p95']:.3f}, max {m['areal_max']:.2f}",
              f"cortex with area ×2 or ÷2: {100 * m['areal_frac_gt1']:.2f}%",
              f"shape log2 R: p95 {m['shape_p95']:.3f}",
              f"folded triangles: {m['folded_triangles']}",
              f"expansion roughness: {m['expansion_roughness']:.4f}",
              f"global growth (area): ×{m['global_area_ratio']:.2f}",
              f"MSM run time: {m['runtime_s'] / 60:.1f} min"]
    ax.text(0, 1, "\n".join(lines), va="top", ha="left", fontsize=10, family="monospace",
            color=INK, transform=ax.transAxes)
    sf.suptitle("Relative expansion: area of the older session mapped onto the younger one, "
                "global growth removed (red: grew more than average)", fontsize=10.5, x=0.01,
                ha="left", color=INK2)

    fig.suptitle(f"{args.subject} hemi-{args.hemi}: {young} registered onto {old} "
                 f"({args.config}, driven by {TEX_NAMES[args.texture]})", fontsize=14,
                 x=0.01, ha="left", fontweight="bold")
    out = args.out or os.path.join(args.root, "results", "figures", "pairs",
                                   f"{os.path.basename(d['run'])}_{args.config}_{args.texture}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=args.dpi)
    plt.close(fig)
    print("  ->", out)


# --------------------------------------------------------------------------- #
# configs
# --------------------------------------------------------------------------- #
def manifest_order(root, cfgs):
    man = sorted(glob.glob(os.path.join(root, "..", "*", "manifest.tsv")))
    order = []
    for path in [os.path.join(HERE, "configs", "manifest.tsv")] + man:
        if os.path.isfile(path):
            order = [l.split("\t")[0] for l in open(path).read().splitlines()[1:]]
            break
    rank = {c: i for i, c in enumerate(order)}
    return sorted(cfgs, key=lambda c: rank.get(c, 999))


def cmd_configs(args):
    textures = [args.texture] if args.texture else ["sulc", "dpfstar"]
    for tex in textures:
        cfgs = sorted({p.split(os.sep)[-5] for p in glob.glob(os.path.join(
            args.root, "runs", "*", tex, args.subject, f"hemi-{args.hemi}",
            f"{args.subject}_hemi-{args.hemi}_{args.ses_in}_to_{args.ses_ref}.ref_on_in.func.gii"))})
        cfgs = manifest_order(args.root, cfgs)
        if args.configs:
            cfgs = [c for c in cfgs if c in args.configs]
        if not cfgs:
            print(f"  no results for {tex}")
            continue
        view = view_direction(args.hemi, args.view, args.lateral_axis)
        n = len(cfgs)
        fig, axes = plt.subplots(n, 5, figsize=(17, 2.55 * n + 1.6), layout="constrained",
                                 squeeze=False)
        for i, cfg in enumerate(cfgs):
            d = pair_data(args, cfg, tex)
            mp, own = d["mapped"][tex], d["own"][tex]
            lvl = np.nanpercentile(mp, args.deep_pct)
            render(axes[i, 0], d["xyz"], d["tri"], mp, DEPTH, -2, 2, view)
            render(axes[i, 1], d["xyz"], d["tri"], own, DEPTH, -2, 2, view, contour=mp, level=lvl)
            render(axes[i, 2], d["xyz"], d["tri"], d["areal"], "RdBu_r", -1, 1, view)
            render(axes[i, 3], d["xyz"], d["tri"], d["shape"], SHAPE, 0, 1, view)
            render(axes[i, 4], d["xyz"], d["tri"], d["expansion"], "RdBu_r", -1, 1, view)
            m = d["metrics"]
            axes[i, 0].text(-0.04, 0.5, f"{cfg}\nr {TEX_NAMES[tex]} {m['corr_tex_after']:.3f}\n"
                            f"r curv {m.get('corr_curv_after', np.nan):.3f}\n"
                            f"areal p95 {m['areal_p95']:.2f}\nmax {m['areal_max']:.2f}",
                            transform=axes[i, 0].transAxes, ha="right", va="center", fontsize=9,
                            family="monospace")
        titles = [f"{args.ses_ref} carried onto {args.ses_in}",
                  f"{args.ses_in} own + {args.ses_ref} deepest {100 - args.deep_pct:g}% (orange)",
                  "areal distortion log2 J", "shape distortion log2 R", "relative expansion"]
        for j, t in enumerate(titles):
            axes[0, j].set_title(t, fontsize=10)
        colorbar(fig, DEPTH, -2, 2, axes[:, :2], "depth z-score (sulci +)", location="bottom")
        colorbar(fig, "RdBu_r", -1, 1, axes[:, 2], "log2 J", *LOG2_TICKS, location="bottom")
        colorbar(fig, SHAPE, 0, 1, axes[:, 3], "log2 R", location="bottom")
        colorbar(fig, "RdBu_r", -1, 1, axes[:, 4], "log2 growth", *LOG2_TICKS, location="bottom")
        fig.suptitle(f"{args.subject} hemi-{args.hemi}, {ga_label(args.subject, args.ses_in)} → "
                     f"{ga_label(args.subject, args.ses_ref)}: every configuration, driven by "
                     f"{TEX_NAMES[tex]} ({args.view} view)", fontsize=13, x=0.01, ha="left",
                     fontweight="bold")
        out = os.path.join(args.root, "results", "figures", "pairs",
                           f"{args.subject}_hemi-{args.hemi}_{args.ses_in}_to_{args.ses_ref}"
                           f"_all_configs_{tex}_{args.view}.png")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        fig.savefig(out, dpi=args.dpi)
        plt.close(fig)
        print("  ->", out)


# --------------------------------------------------------------------------- #
# timeline (chain back from the oldest session)
# --------------------------------------------------------------------------- #
def cmd_timeline(args):
    import msm_tools as mt
    feat = args.feature or args.texture
    rdir = os.path.join(args.root, "runs", args.config, args.texture, args.subject, f"hemi-{args.hemi}")
    links = {}
    for f in glob.glob(os.path.join(rdir, "*_to_*.sphere.reg.surf.gii")):
        m = re.search(r"_(ses-\d+)_to_(ses-\d+)\.sphere", f)
        a, b = m.groups()
        if int(a[4:]) < int(b[4:]):
            links[a] = (b, f)
    if not links:
        sys.exit(f"no forward registrations in {rdir}")
    nxt = {a: b for a, (b, _) in links.items()}
    first = min(set(nxt) - set(nxt.values()), key=lambda s: int(s[4:]))
    chain = [first]
    while chain[-1] in nxt:
        chain.append(nxt[chain[-1]])
    oldest = chain[-1]
    pre = {s: in_prefix(args.inputs, args.subject, s, args.hemi) for s in chain}

    def feature(s):
        x = load1(f"{pre[s]}.{feat}.func.gii")
        if feat == "dpfstar":
            x = oriented(x, load1(f"{pre[s]}.sulc.func.gii"))
        return zscore(x)

    carried = {oldest: feature(oldest)}
    level = np.nanpercentile(carried[oldest], args.deep_pct)
    for k in range(len(chain) - 2, -1, -1):
        s, t = chain[k], chain[k + 1]
        carried[s] = mt.resample(carried[t][:, None], f"{pre[t]}.sphere.surf.gii", links[s][1])[:, 0]
        print(f"  {oldest} carried back to {s}")

    vw = views(args, args.hemi)
    n = len(chain)
    fig, axes = plt.subplots(2, n, figsize=(3.1 * n + 1.5, 6.8), layout="constrained", squeeze=False)
    for j, s in enumerate(chain):
        xyz, tri = load_surf(f"{pre[s]}.{'inflated' if args.surface == 'inflated' else 'anat'}.surf.gii")
        own = feature(s)
        for i, (vname, view) in enumerate(vw):
            render(axes[i, j], xyz, tri, own, DEPTH, -2, 2, view,
                   contour=carried[s], level=level, contour_width=1.3)
        axes[0, j].set_title(ga_label(args.subject, s), fontsize=11)
    axes[0, 0].text(-0.06, 0.5, "lateral", transform=axes[0, 0].transAxes, rotation=90,
                    ha="right", va="center")
    axes[1, 0].text(-0.06, 0.5, "medial", transform=axes[1, 0].transAxes, rotation=90,
                    ha="right", va="center")
    colorbar(fig, DEPTH, -2, 2, axes, f"{TEX_NAMES.get(feat, feat)} z-score (sulci +)")
    fig.suptitle(f"{args.subject} hemi-{args.hemi}: deepest {100 - args.deep_pct:g}% of "
                 f"{ga_label(args.subject, oldest)}'s {TEX_NAMES.get(feat, feat)} (orange) carried "
                 f"back through the chain onto every session ({args.config}, driven by "
                 f"{TEX_NAMES[args.texture]})", fontsize=12.5, x=0.01, ha="left", fontweight="bold")
    out = os.path.join(args.root, "results", "figures", "timelines",
                       f"{args.subject}_hemi-{args.hemi}_{args.config}_{args.texture}_{feat}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=args.dpi)
    plt.close(fig)
    print("  ->", out)


# --------------------------------------------------------------------------- #
# summary
# --------------------------------------------------------------------------- #
def family_colours(s):
    """Colour per config: a light-to-dark ramp per sigma (or lambda) family."""
    ramps = {"orig": ("#CDBDE6", "#3F1F75"), "baboon": ("#A9DDD3", "#0B5C55"),
             "proposed_lambda": ("#C9C9C9", "#4A4A4A")}
    fixed = {"robinson18_pair_long": "#D9822B", "robinson18_aMSM_long": "#B3261E",
             "proposed_aMSM_baboon": "#111111", "baboon_sx1_fslmsm": "#8A8A8A"}
    out = {}
    for fam, g in s.groupby("family"):
        if fam in ramps:
            cfgs = list(dict.fromkeys(g.sort_values(
                "sigma_factor" if fam != "proposed_lambda" else "lambda_factor")["config"]))
            lo, hi = np.array(to_rgb(ramps[fam][0])), np.array(to_rgb(ramps[fam][1]))
            for k, c in enumerate(cfgs):
                t = k / max(len(cfgs) - 1, 1)
                out[c] = tuple(lo + t * (hi - lo))
    for c in s["config"].unique():
        out.setdefault(c, fixed.get(c, "#777777"))
    return out


def paired(df, tex, ref, col):
    """median and quartiles over pairs of (config - ref) on the same pair, per config."""
    import pandas as pd
    g = df[df["texture"] == tex]
    w = g.pivot_table(index="pair", columns="config", values=col)
    if ref not in w:
        return pd.DataFrame(columns=["median", "q1", "q3"])
    d = w.sub(w[ref], axis=0)
    return pd.DataFrame({"median": d.median(), "q1": d.quantile(0.25), "q3": d.quantile(0.75)})


def cmd_summary(args):
    import pandas as pd
    res = os.path.join(args.root, "results")
    s = pd.read_csv(os.path.join(res, "sweep_summary.csv"))
    df = pd.read_csv(os.path.join(res, "sweep_metrics.csv"))
    df = df[(df["status"] == "ok") & (df["direction"] == "forward")]
    for c in ("sigma_factor", "lambda_factor"):
        s[c] = pd.to_numeric(s[c], errors="coerce")
    if "family" not in s:
        s["family"] = "other"
    cols = family_colours(s)
    out_dir = os.path.join(res, "figures")
    os.makedirs(out_dir, exist_ok=True)
    texs = [t for t in ("sulc", "dpfstar") if t in set(s["texture"])]
    order = list(dict.fromkeys(s["config"]))
    if "family" in s:
        s["family"] = s["family"].fillna("other")
    else:
        s["family"] = "other"

    # ---- 1. trade-off, as paired differences from the reference config --------
    ref = args.reference_config
    have_ref = ref in set(df["config"])
    ys = [("corr_curv_after", "curvature r (held out)"), ("corr_tex_after", "r of the driving texture")]
    fig, axes = plt.subplots(2, len(texs), figsize=(7.4 * len(texs), 10.8), layout="constrained",
                             squeeze=False)
    for j, tex in enumerate(texs):
        g = s[s["texture"] == tex].set_index("config")
        for i, (ycol, ylab) in enumerate(ys):
            ax = axes[i, j]
            if have_ref:
                px, py = paired(df, tex, ref, "areal_p95"), paired(df, tex, ref, ycol)
                ax.axhline(0, color=INK2, lw=0.8, zorder=0)
                ax.axvline(0, color=INK2, lw=0.8, zorder=0)
                xlab = f"change in areal distortion p95 vs {ref} (left = less distortion)"
                ylab2 = f"change in {ylab} vs {ref} (up = better)"
            else:
                px = g[["areal_p95", "areal_p95_q1", "areal_p95_q3"]].set_axis(["median", "q1", "q3"], axis=1)
                py = g[[ycol, ycol + "_q1", ycol + "_q3"]].set_axis(["median", "q1", "q3"], axis=1)
                xlab, ylab2 = "areal distortion p95 |log2 J| (lower is better)", ylab
            cfgs = [c for c in order if c in px.index and c in py.index]
            for fam in ("orig", "baboon", "proposed_lambda"):
                fc = [c for c in cfgs if g.loc[c, "family"] == fam] if "family" in g else []
                fc.sort(key=lambda c: g.loc[c, "sigma_factor" if fam != "proposed_lambda" else "lambda_factor"])
                if len(fc) > 1:
                    ax.plot(px.loc[fc, "median"], py.loc[fc, "median"], "-", color=cols[fc[-1]],
                            lw=1, alpha=0.6, zorder=1)
            for c in cfgs:
                col, fam = cols[c], g.loc[c, "family"] if "family" in g else ""
                x, y = px.loc[c, "median"], py.loc[c, "median"]
                ax.errorbar(x, y, xerr=[[x - px.loc[c, "q1"]], [px.loc[c, "q3"] - x]],
                            yerr=[[y - py.loc[c, "q1"]], [py.loc[c, "q3"] - y]], fmt="none",
                            ecolor=col, elinewidth=0.8, alpha=0.45, zorder=2)
                mk = {"orig": "o", "baboon": "o", "proposed_lambda": "o", "published": "D",
                      "control": "X"}.get(fam, "*")
                ax.scatter(x, y, s=110 if mk == "*" else 48, marker=mk, color=col, edgecolor=SURFACE,
                           linewidth=1.2, zorder=3, label=c if (i == 0 and j == 0) else None)
                if i == 0 and bool(g.loc[c, "pareto"]) if "pareto" in g else False:
                    ax.scatter(x, y, s=200, facecolor="none", edgecolor=INK, linewidth=1, zorder=4)
                if fam in ("orig", "baboon"):
                    ax.annotate(f"×{g.loc[c, 'sigma_factor']:g}", (x, y), xytext=(4, 4),
                                textcoords="offset points", fontsize=8, color=INK2)
                elif fam == "proposed_lambda":
                    ax.annotate(f"λ×{g.loc[c, 'lambda_factor']:g}", (x, y), xytext=(4, 4),
                                textcoords="offset points", fontsize=8, color=INK2)
            ax.set_xlabel(xlab)
            ax.set_ylabel(ylab2)
            ax.set_title(f"Driven by {TEX_NAMES[tex]}", fontsize=12, loc="left")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig_legend(fig, h, l, min(len(l), 5), 8.5)
    what = (f"each point: median over pairs of the change from {ref} on the same pair (bars: "
            f"quartiles); the origin is {ref}" if have_ref else "medians over pairs (bars: quartiles)")
    fig.suptitle("Alignment against distortion for every configuration: " + what +
                 "; ring: not beaten on curvature r, areal p95 and expansion roughness at once",
                 fontsize=11.5, x=0.01, ha="left", fontweight="bold", wrap=True)
    fig.savefig(os.path.join(out_dir, "1_alignment_vs_distortion.png"), dpi=args.dpi)
    plt.close(fig)

    # ---- 2. every score per configuration ---------------------------------------
    metrics = [("corr_tex_after", "r driving texture", True),
               ("corr_curv_after", "r curvature (held out)", True),
               ("corr_other_after", "r other depth texture", True),
               ("dice_curv_after", "Dice curvature sign", True),
               ("areal_p95", "areal p95 |log2 J|", False),
               ("areal_max", "areal max |log2 J|", False),
               ("shape_p95", "shape p95 log2 R", False),
               ("expansion_roughness", "expansion roughness", False),
               ("ice_mean_mm", "inverse consistency (mm)", False),
               ("runtime_min", "MSM run time (min)", False)]
    metrics = [m for m in metrics if m[0] in df and df[m[0]].notna().any()]
    ncol = 5
    nrow = int(np.ceil(len(metrics) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 0.32 * len(order) * nrow + 2.2),
                             layout="constrained", squeeze=False, sharey=True)
    ypos = {c: k for k, c in enumerate(order)}
    rng = np.random.default_rng(0)
    for k, (col, lab, hi) in enumerate(metrics):
        ax = axes[k // ncol, k % ncol]
        for t, tex in enumerate(texs):
            g = df[df["texture"] == tex]
            off = (t - (len(texs) - 1) / 2) * 0.28
            y = g["config"].map(ypos) + off + rng.uniform(-0.07, 0.07, len(g))
            ax.scatter(g[col], y, s=7, color=TEX_COLOURS[tex], alpha=0.35, linewidth=0)
            med = g.groupby("config")[col].median()
            ax.scatter(med.values, [ypos[c] + off for c in med.index], marker="|", s=160,
                       color=TEX_COLOURS[tex], linewidth=2.2, label=TEX_NAMES[tex] if k == 0 else None)
        ax.set_title(lab + ("  ↑" if hi else "  ↓"), fontsize=10, loc="left")
        ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_locator(MaxNLocator(5))
    for ax in axes.ravel()[len(metrics):]:
        ax.axis("off")
    for r in range(nrow):
        axes[r, 0].set_yticks(range(len(order)), order, fontsize=8.5)
        axes[r, 0].set_ylim(len(order) - 0.5, -0.5)
    fig_legend(fig, *fig.axes[0].get_legend_handles_labels(), 2)
    fig.suptitle("Every score, per configuration (dots: registrations; bars: medians; ↑ higher "
                 "is better, ↓ lower is better)", fontsize=12, x=0.01, ha="left", fontweight="bold")
    fig.savefig(os.path.join(out_dir, "2_scores_per_config.png"), dpi=args.dpi)
    plt.close(fig)

    # ---- 3. distortion tails -----------------------------------------------------
    npz = os.path.join(res, "distortion_histograms.npz")
    if os.path.isfile(npz):
        H = np.load(npz)
        kinds = [("areal", "|log2 J| (areal distortion)", True),
                 ("shape", "log2 R (shape distortion)", False),
                 ("expansion", "|relative expansion| (log2)", True)]
        fig, axes = plt.subplots(len(texs), 3, figsize=(16, 4.6 * len(texs)), layout="constrained",
                                 squeeze=False)
        xmax = {}                                   # x range: where the last curve drops below 1e-4
        for tex in texs:
            for kind, _, fold in kinds:
                e = H[f"edges|{kind}"]
                c = np.abs((e[:-1] + e[1:]) / 2) if fold else (e[:-1] + e[1:]) / 2
                top = [c[H[k] > 1e-4].max() for k in H.files
                       if k.endswith(f"|{tex}|{kind}") and (H[k] > 1e-4).any()]
                xmax[(tex, kind)] = 1.15 * max(top) if top else 1.0
        for i, tex in enumerate(texs):
            for j, (kind, lab, fold) in enumerate(kinds):
                ax = axes[i, j]
                e = H[f"edges|{kind}"]
                centres = (e[:-1] + e[1:]) / 2
                for cfg in order:
                    key = f"{cfg}|{tex}|{kind}"
                    if key not in H.files:
                        continue
                    h = H[key]
                    x = np.abs(centres) if fold else centres
                    idx = np.argsort(x)
                    xs, hs = x[idx], h[idx]
                    ux = np.unique(xs)
                    hh = np.array([hs[xs == u].sum() for u in ux])
                    ccdf = 1 - np.cumsum(hh) + hh            # fraction of cortex >= x
                    ax.plot(ux, np.maximum(ccdf, 1e-5), color=cols.get(cfg, "#777"),
                            lw=2.2 if cfg == "proposed_aMSM_baboon" else 1.3, label=cfg)
                ax.set_yscale("log")
                ax.set_ylim(1e-4, 1.2)
                ax.set_xlim(0, xmax.get((tex, kind), 1.0))
                ax.set_xlabel(lab)
                ax.set_ylabel("fraction of cortex beyond x")
                ax.set_title(f"{TEX_NAMES[tex]}: {kind}", fontsize=11, loc="left")
        h, l = axes[0, 0].get_legend_handles_labels()
        fig_legend(fig, h, l, min(len(l), 5), 8.5)
        fig.suptitle("How much of the cortex is distorted beyond a given amount (lower curves: "
                     "less distortion; log scale shows the tails)", fontsize=12, x=0.01,
                     ha="left", fontweight="bold")
        fig.savefig(os.path.join(out_dir, "3_distortion_tails.png"), dpi=args.dpi)
        plt.close(fig)

    # ---- 4. change from the reference config on the same pairs -------------------
    if have_ref:
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 0.32 * len(order) * nrow + 2.2),
                                 layout="constrained", squeeze=False, sharey=True)
        for k, (col, lab, hi) in enumerate(metrics):
            ax = axes[k // ncol, k % ncol]
            ax.axvline(0, color=INK2, lw=0.9)
            for t, tex in enumerate(texs):
                g = df[df["texture"] == tex]
                w = g.pivot_table(index="pair", columns="config", values=col)
                if ref not in w:
                    continue
                dlt = w.sub(w[ref], axis=0)
                off = (t - (len(texs) - 1) / 2) * 0.28
                for c in dlt.columns:
                    v = dlt[c].dropna()
                    if not len(v):
                        continue
                    yy = ypos[c] + off + rng.uniform(-0.07, 0.07, len(v))
                    ax.scatter(v, yy, s=7, color=TEX_COLOURS[tex], alpha=0.35, linewidth=0)
                    ax.scatter(v.median(), ypos[c] + off, marker="|", s=160, color=TEX_COLOURS[tex],
                               linewidth=2.2, label=TEX_NAMES[tex] if (k == 0 and c == ref) else None)
            ax.set_title(f"Δ {lab}" + ("  (→ better)" if hi else "  (← better)"), fontsize=10, loc="left")
            ax.grid(axis="y", visible=False)
            ax.xaxis.set_major_locator(MaxNLocator(5))
        for ax in axes.ravel()[len(metrics):]:
            ax.axis("off")
        for r in range(nrow):
            axes[r, 0].set_yticks(range(len(order)), order, fontsize=8.5)
            axes[r, 0].set_ylim(len(order) - 0.5, -0.5)
        fig_legend(fig, *fig.axes[0].get_legend_handles_labels(), 2)
        fig.suptitle(f"Change from {ref} (the config in use) on the same pairs: dots are pairs, "
                     "bars are medians; the line at 0 is no change", fontsize=12, x=0.01,
                     ha="left", fontweight="bold")
        fig.savefig(os.path.join(out_dir, "4_change_vs_current_config.png"), dpi=args.dpi)
        plt.close(fig)
    print(f"  figures -> {out_dir}")


# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("cmd", choices=["summary", "pair", "configs", "timeline"])
    p.add_argument("--root", required=True, help="SWEEP_ROOT")
    p.add_argument("--inputs", default=INPUTS)
    p.add_argument("--config")
    p.add_argument("--configs", nargs="*", help="configs: only these")
    p.add_argument("--texture", help="registration texture: sulc or dpfstar")
    p.add_argument("--feature", help="timeline: texture to draw (default: --texture)")
    p.add_argument("--subject")
    p.add_argument("--hemi")
    p.add_argument("--ses-in")
    p.add_argument("--ses-ref")
    p.add_argument("--surface", default="inflated", choices=["inflated", "anat"])
    p.add_argument("--view", default="lateral", choices=["lateral", "medial", "dorsal", "ventral"])
    p.add_argument("--lateral-axis", default="-x",
                   help="direction out of the LEFT hemisphere's lateral surface (RAS: -x)")
    p.add_argument("--deep-pct", type=float, default=75,
                   help="sulcal lines drawn at this percentile of the depth map (75 = deepest quarter)")
    p.add_argument("--reference-config", default="baboon_sx1",
                   help="summary: config in use; figures 1 and 4 show changes from it")
    p.add_argument("--dpi", type=int, default=130)
    p.add_argument("--out")
    args = p.parse_args()
    if args.cmd == "pair" and not all([args.config, args.texture, args.subject, args.hemi,
                                       args.ses_in, args.ses_ref]):
        sys.exit("pair needs --config --texture --subject --hemi --ses-in --ses-ref")
    if args.cmd == "configs" and not all([args.subject, args.hemi, args.ses_in, args.ses_ref]):
        sys.exit("configs needs --subject --hemi --ses-in --ses-ref")
    if args.cmd == "timeline" and not all([args.config, args.texture, args.subject, args.hemi]):
        sys.exit("timeline needs --config --texture --subject --hemi")
    {"summary": cmd_summary, "pair": cmd_pair, "configs": cmd_configs,
     "timeline": cmd_timeline}[args.cmd](args)


if __name__ == "__main__":
    main()
