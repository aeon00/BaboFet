#!/usr/bin/env python3
"""
sweep_metrics.py - scores of one MSM registration, and the pooled table of the sweep.

    sweep_metrics.py scale-anat <in.anat> <ref.anat> <out.surf.gii> [--hemi L]
        input anatomy rescaled to the reference's total area (needed by the anatomical
        strain regulariser, as in Robinson et al. 2018 and Garcia et al. 2018)

    sweep_metrics.py one --in <prefix_a> --ref <prefix_b> --texture sulc --out <out_prefix>
                         --config NAME [--direction forward] [--runtime SECONDS]
        run right after MSM registered session a (input) onto session b (reference);
        writes <out_prefix>.metrics.json and per-vertex maps on session a's mesh

    sweep_metrics.py collect --root <SWEEP_ROOT> --manifest configs/manifest.tsv
                             [--reference-config baboon_sx1] [--ice]
        pools every metrics.json into results/sweep_metrics.csv (one row per
        registration) and results/sweep_summary.csv / .md (one row per config x texture)

Resampling and mesh projection go through msm_tools.py (MSM's msmresamplemetric and
msmapplywarp); distortion and strain are computed here from the triangles.

Maps written next to MSM's output (all on session a's own mesh):
    <out>.areal.func.gii       log2 J, areal distortion of the registration (sphere)
    <out>.shape.func.gii       log2 R, shape distortion of the registration (sphere)
    <out>.expansion.func.gii   relative anatomical expansion, log2 of (area of session b
                               mapped onto a / area of a), global growth removed
    <out>.ref_on_in.func.gii   session b's sulc, DPF-star and curvature carried onto a's
                               mesh through the registration (columns named)
Definitions follow Robinson et al. 2018: J = l1*l2 and R = l1/l2 from the principal
stretches l1 >= l2 of each triangle; log2 values with the global ratio removed.
"""
import argparse
import glob
import json
import math
import os
import re
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))          # msm_tools.py lives one folder up
import msm_tools as mt                              # noqa: E402

import nibabel as nib                               # noqa: E402

FEATURES = ("sulc", "dpfstar", "curv")
HIST = {"areal": (-3.0, 3.0, 120), "shape": (0.0, 3.0, 120), "expansion": (-2.0, 2.0, 100)}


# --------------------------------------------------------------------------- #
# geometry
# --------------------------------------------------------------------------- #
def load_surf(path):
    return mt.surf_arrays(mt.load(path))


def load_metric(path, col=0):
    return mt.metric_array(mt.load(path))[:, col]


def face_areas(xyz, tri):
    a, b, c = xyz[tri[:, 0]], xyz[tri[:, 1]], xyz[tri[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def _local2d(xyz, tri):
    """2 x 2 matrix of each triangle's edges in its own orthonormal frame."""
    p0, p1, p2 = xyz[tri[:, 0]], xyz[tri[:, 1]], xyz[tri[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    n1 = np.linalg.norm(e1, axis=1)
    u = e1 / np.maximum(n1, 1e-12)[:, None]
    a = (e2 * u).sum(1)
    w = np.linalg.norm(e2 - a[:, None] * u, axis=1)
    m = np.zeros((len(tri), 2, 2))
    m[:, 0, 0], m[:, 0, 1], m[:, 1, 1] = n1, a, w
    return m


def stretches(xyz0, xyz1, tri):
    """Principal stretches (l1 >= l2) of every triangle from mesh 0 to mesh 1."""
    m0, m1 = _local2d(xyz0, tri), _local2d(xyz1, tri)
    det = m0[:, 0, 0] * m0[:, 1, 1]
    ok = det > 1e-12 * max(float(np.median(np.abs(det))), 1e-30)
    inv = np.zeros_like(m0)
    inv[ok, 0, 0] = 1 / m0[ok, 0, 0]
    inv[ok, 0, 1] = -m0[ok, 0, 1] / det[ok]
    inv[ok, 1, 1] = 1 / m0[ok, 1, 1]
    s = np.linalg.svd(m1 @ inv, compute_uv=False)
    s[~ok] = np.nan
    return s[:, 0], s[:, 1]


def log2_stretch(xyz0, xyz1, tri):
    """Per face: relative log2 J (global area ratio removed) and log2 R."""
    l1, l2 = stretches(xyz0, xyz1, tri)
    with np.errstate(divide="ignore", invalid="ignore"):
        lj = np.log2(l1 * l2)
        lr = np.log2(l1 / l2)
    glob_ratio = face_areas(xyz1, tri).sum() / face_areas(xyz0, tri).sum()
    return lj - np.log2(glob_ratio), lr, float(glob_ratio)


def to_vertices(face_values, tri, n, weights):
    """Face values -> vertex values, weighted by face area."""
    v = np.nan_to_num(face_values, nan=0.0) * weights
    w = weights * np.isfinite(face_values)
    num = np.bincount(tri.ravel(), np.repeat(v, 3), minlength=n)
    den = np.bincount(tri.ravel(), np.repeat(w, 3), minlength=n)
    out = np.full(n, np.nan)
    out[den > 0] = num[den > 0] / den[den > 0]
    return out


def folded_on_sphere(sph0, sph1, tri):
    """Triangles whose orientation on the sphere flips (registration folds)."""
    def orient(x):
        return np.einsum("ij,ij->i", x[tri[:, 0]], np.cross(x[tri[:, 1]], x[tri[:, 2]]))
    return np.sign(orient(sph0)) != np.sign(orient(sph1))


def edges(tri):
    e = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    e.sort(axis=1)
    return np.unique(e, axis=0)


def roughness(values, tri):
    """Mean absolute difference between neighbouring vertices (noise of a map)."""
    e = edges(tri)
    d = np.abs(values[e[:, 0]] - values[e[:, 1]])
    return float(np.nanmean(d))


def wpercentile(x, w, q):
    ok = np.isfinite(x) & np.isfinite(w) & (w > 0)
    x, w = x[ok], w[ok]
    if not len(x):
        return float("nan")
    i = np.argsort(x)
    c = np.cumsum(w[i])
    return float(np.interp(q / 100 * c[-1], c, x[i]))


def wmean(x, w):
    ok = np.isfinite(x) & (w > 0)
    return float((x[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() else float("nan")


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def dice_two_class(a, b):
    """Mean Dice of the two classes of a binary labelling (sign maps)."""
    out = []
    for c in (0, 1):
        x, y = a == c, b == c
        s = x.sum() + y.sum()
        out.append(2 * (x & y).sum() / s if s else np.nan)
    return float(np.nanmean(out))


def histogram(values, weights, key):
    lo, hi, n = HIST[key]
    ok = np.isfinite(values) & (weights > 0)
    h, _ = np.histogram(np.clip(values[ok], lo, hi - 1e-9), bins=n, range=(lo, hi),
                        weights=weights[ok])
    s = h.sum()
    return (h / s).round(6).tolist() if s else h.tolist()


def save_named(columns, path, hemi=None):
    """Metric file with one named column per (name, values)."""
    das = []
    for name, v in columns:
        da = nib.gifti.GiftiDataArray(np.asarray(v, np.float32), intent="NIFTI_INTENT_SHAPE",
                                      datatype="NIFTI_TYPE_FLOAT32")
        mt._set_meta(da.meta, "Name", name)
        das.append(da)
    nib.save(mt.tag(nib.gifti.GiftiImage(darrays=das), hemi), path)


def parse_name(prefix):
    """sub, hemi, ses_in, ses_ref from <sub>_hemi-<H>_<ses-a>_to_<ses-b>."""
    b = os.path.basename(prefix.rstrip("."))
    m = re.match(r"(sub-[^_]+)_hemi-([LR])_(ses-[0-9]+)_to_(ses-[0-9]+)", b)
    if not m:
        sys.exit(f"cannot read subject/session from {b}")
    return m.groups()


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #
def cmd_scale_anat(args):
    xa, ta = load_surf(args.inp)
    xr, tr = load_surf(args.ref)
    s = math.sqrt(face_areas(xr, tr).sum() / face_areas(xa, ta).sum())
    c = xa.mean(0)
    mt.save_surf((xa - c) * s + c, ta, args.out, args.hemi, "ANATOMICAL")
    print(f"input anatomy scaled by {s:.4f} (area x {s * s:.3f}) to the reference's total area")


def cmd_one(args):
    a, b, out = args.inp, args.ref, args.out
    sub, hemi, ses_in, ses_ref = parse_name(out)
    reg_path = f"{out}.sphere.reg.surf.gii"
    if not os.path.isfile(reg_path):
        sys.exit(f"no registered sphere: {reg_path}")
    sa, tri_a = load_surf(f"{a}.sphere.surf.gii")
    reg, tri_r = load_surf(reg_path)
    sb, tri_b = load_surf(f"{b}.sphere.surf.gii")
    xa, _ = load_surf(f"{a}.anat.surf.gii")
    if len(reg) != len(sa):
        sys.exit("registered sphere and input sphere have different vertex counts")
    na, nb = len(sa), len(sb)
    w_a = mt.vertex_areas(xa, tri_a)                      # cortex area per vertex (weights)
    xb, _ = load_surf(f"{b}.anat.surf.gii")
    w_b = mt.vertex_areas(xb, tri_b)

    feats_a = {f: load_metric(f"{a}.{f}.func.gii") for f in FEATURES
               if os.path.isfile(f"{a}.{f}.func.gii")}
    feats_b = {f: load_metric(f"{b}.{f}.func.gii") for f in FEATURES
               if os.path.isfile(f"{b}.{f}.func.gii")}
    tex = args.texture
    other = "dpfstar" if tex == "sulc" else "sulc"
    m = {"config": args.config, "texture": tex, "direction": args.direction, "subject": sub,
         "hemi": hemi, "ses_in": ses_in, "ses_ref": ses_ref, "n_vertices_in": na,
         "n_vertices_ref": nb, "runtime_s": args.runtime, "status": "ok",
         "msm_binary": args.msm_binary}

    # ---- distortion of the registration on the sphere ------------------------
    face_w = face_areas(xa, tri_a)                         # weight faces by cortex area
    lj, lr, _ = log2_stretch(sa, reg, tri_a)
    areal = to_vertices(lj, tri_a, na, face_w)
    shape = to_vertices(lr, tri_a, na, face_w)
    folded = folded_on_sphere(sa, reg, tri_a)
    absa = np.abs(areal)
    m.update({
        "areal_mean_abs": wmean(absa, w_a),
        "areal_p95": wpercentile(absa, w_a, 95), "areal_p99": wpercentile(absa, w_a, 99),
        "areal_max": float(np.nanmax(absa)),
        "areal_frac_gt1": float(w_a[absa > 1].sum() / w_a.sum()),    # area changed by > x2
        "shape_mean": wmean(shape, w_a), "shape_p95": wpercentile(shape, w_a, 95),
        "shape_max": float(np.nanmax(shape)),
        "folded_triangles": int(folded.sum()),
    })

    # ---- alignment: session a's textures carried onto session b's mesh -------
    names = [tex] + [f for f in ("curv", other) if f in feats_a and f in feats_b]
    arr = np.column_stack([feats_a[f] for f in names])
    after = mt.resample(arr, reg_path, f"{b}.sphere.surf.gii")
    before = mt.resample(arr, f"{a}.sphere.surf.gii", f"{b}.sphere.surf.gii")
    for k, f in enumerate(names):
        key = {tex: "tex", "curv": "curv", other: "other"}[f]
        m[f"corr_{key}_before"] = corr(feats_b[f], before[:, k])
        m[f"corr_{key}_after"] = corr(feats_b[f], after[:, k])
    m["other_texture"] = other if other in names else ""
    # sign labels (nearest vertex, never blended): held-out curvature and the driving texture
    for key, f in (("curv", "curv"), ("tex", tex)):
        if f not in feats_a:
            continue
        lab = (feats_a[f] > 0).astype(float)
        moved = mt.resample(lab[:, None], reg_path, f"{b}.sphere.surf.gii", method="nearest")[:, 0]
        m[f"dice_{key}_after"] = dice_two_class(moved > 0.5, feats_b[f] > 0)
        moved0 = mt.resample(lab[:, None], f"{a}.sphere.surf.gii", f"{b}.sphere.surf.gii",
                             method="nearest")[:, 0]
        m[f"dice_{key}_before"] = dice_two_class(moved0 > 0.5, feats_b[f] > 0)

    # ---- session b's textures carried onto session a's mesh (for the figures) --
    bn = [f for f in FEATURES if f in feats_b]
    back = mt.resample(np.column_stack([feats_b[f] for f in bn]), f"{b}.sphere.surf.gii", reg_path)
    save_named([(f, back[:, k]) for k, f in enumerate(bn)], f"{out}.ref_on_in.func.gii", hemi)
    for k, f in enumerate(bn):
        if f in feats_a:
            m[f"corr_{f}_ref_on_in"] = corr(feats_a[f], back[:, k])

    # ---- anatomical correspondence: relative expansion between the sessions ----
    with tempfile.TemporaryDirectory() as t:
        mt.anat_onto(reg_path, f"{t}/b_on_a.surf.gii", f"{b}.sphere.surf.gii",
                     f"{b}.anat.surf.gii", hemi)
        xb_on_a, _ = load_surf(f"{t}/b_on_a.surf.gii")
    ej, er, gratio = log2_stretch(xa, xb_on_a, tri_a)
    expansion = to_vertices(ej, tri_a, na, face_w)
    m.update({
        "global_area_ratio": gratio,
        "expansion_sd": math.sqrt(max(wmean((expansion - wmean(expansion, w_a)) ** 2, w_a), 0)),
        "expansion_p95_abs": wpercentile(np.abs(expansion), w_a, 95),
        "expansion_roughness": roughness(expansion, tri_a),
        "anat_shape_p95": wpercentile(to_vertices(er, tri_a, na, face_w), w_a, 95),
    })

    save_named([("log2_J", areal)], f"{out}.areal.func.gii", hemi)
    save_named([("log2_R", shape)], f"{out}.shape.func.gii", hemi)
    save_named([("rel_expansion_log2", expansion)], f"{out}.expansion.func.gii", hemi)
    wn = w_a / w_a.sum()
    m["hist_areal"] = histogram(areal, wn, "areal")
    m["hist_shape"] = histogram(shape, wn, "shape")
    m["hist_expansion"] = histogram(expansion, wn, "expansion")
    m["anat_area_in_mm2"] = float(w_a.sum())
    m["anat_area_ref_mm2"] = float(w_b.sum())
    with open(f"{out}.metrics.json", "w") as fh:
        json.dump(m, fh)
    print(f"[metrics] r_{tex} {m['corr_tex_before']:.3f} -> {m['corr_tex_after']:.3f}"
          f"  r_curv -> {m.get('corr_curv_after', float('nan')):.3f}"
          f"  areal p95 {m['areal_p95']:.3f}  max {m['areal_max']:.2f}"
          f"  folded {m['folded_triangles']}  expansion roughness {m['expansion_roughness']:.4f}")


# --------------------------------------------------------------------------- #
# collect
# --------------------------------------------------------------------------- #
SUMMARY_COLS = [  # column, label for the markdown table, higher is better?, format
    ("corr_tex_after", "r driving texture", True, "{:.3f}"),
    ("corr_curv_after", "r curvature (held out)", True, "{:.3f}"),
    ("corr_other_after", "r other depth texture", True, "{:.3f}"),
    ("dice_curv_after", "Dice curvature sign", True, "{:.3f}"),
    ("areal_p95", "areal p95 |log2 J|", False, "{:.3f}"),
    ("areal_max", "areal max", False, "{:.2f}"),
    ("areal_frac_gt1", "area > x2 changed (%)", False, "{:.2f}"),
    ("shape_p95", "shape p95 log2 R", False, "{:.3f}"),
    ("folded_triangles", "folded triangles", False, "{:.0f}"),
    ("expansion_roughness", "expansion roughness", False, "{:.4f}"),
    ("ice_mean_mm", "inverse consistency (mm)", False, "{:.3f}"),
    ("runtime_min", "runtime (min)", False, "{:.1f}"),
]
PARETO_ON = [("corr_curv_after", True), ("areal_p95", False), ("expansion_roughness", False)]


def inverse_consistency(fwd_prefix, rev_prefix, a_sphere, b_sphere, a_anat_area, hemi):
    """Mean / p95 distance (mm on the cortex) after going a -> b -> a."""
    with tempfile.TemporaryDirectory() as t:
        mt.applywarp(f"{fwd_prefix}.sphere.reg.surf.gii", f"{t}/back.surf.gii", b_sphere,
                     f"{rev_prefix}.sphere.reg.surf.gii", hemi)
        x1, _ = load_surf(f"{t}/back.surf.gii")
    x0, _ = load_surf(a_sphere)
    r0 = np.linalg.norm(x0, axis=1, keepdims=True)
    cosang = np.clip((x0 / r0 * x1 / np.linalg.norm(x1, axis=1, keepdims=True)).sum(1), -1, 1)
    d_sphere = 100.0 * np.arccos(cosang)
    scale = math.sqrt(a_anat_area / (4 * math.pi * 100.0 ** 2))   # sphere mm -> cortex mm
    d = d_sphere * scale
    return float(d.mean()), float(np.percentile(d, 95))


def pareto(df, cols):
    """True for rows not dominated on all of cols (value, higher_is_better)."""
    vals = np.column_stack([df[c].to_numpy(float) * (1 if hi else -1) for c, hi in cols])
    keep = []
    for i in range(len(vals)):
        if not np.all(np.isfinite(vals[i])):
            keep.append(False)
            continue
        dom = np.all(vals >= vals[i], axis=1) & np.any(vals > vals[i], axis=1)
        keep.append(not dom.any())
    return keep


def cmd_collect(args):
    import pandas as pd
    files = sorted(glob.glob(os.path.join(args.root, "runs", "*", "*", "sub-*", "hemi-*",
                                          "*.metrics.json")))
    failed = sorted(glob.glob(os.path.join(args.root, "runs", "*", "*", "sub-*", "hemi-*",
                                           "*.failed")))
    if not files and not failed:
        sys.exit(f"no results under {args.root}/runs")
    rows, hists = [], {}
    for f in files:
        d = json.load(open(f))
        d["prefix"] = f[: -len(".metrics.json")]
        for k in ("areal", "shape", "expansion"):
            h = d.pop(f"hist_{k}", None)
            if h:
                hists.setdefault((d["config"], d["texture"], k), []).append(h)
        rows.append(d)
    for f in failed:                       # failed registrations stay in the table
        cfg, tex = f.split(os.sep)[-5], f.split(os.sep)[-4]
        sub, hemi, si, sr = parse_name(f[: -len(".failed")])
        rows.append({"config": cfg, "texture": tex, "subject": sub, "hemi": hemi, "ses_in": si,
                     "ses_ref": sr, "status": "failed",
                     "direction": "reverse" if int(si[4:]) > int(sr[4:]) else "forward",
                     "prefix": f[: -len(".failed")]})
    df = pd.DataFrame(rows)
    df["runtime_min"] = (pd.to_numeric(df["runtime_s"], errors="coerce") / 60
                         if "runtime_s" in df else np.nan)
    df["pair"] = df["subject"] + "_" + df["hemi"] + "_" + df["ses_in"] + "_to_" + df["ses_ref"]
    df["skips_session"] = [abs(int(a[4:]) - int(b[4:])) > 1 for a, b in zip(df["ses_in"],
                                                                         df["ses_ref"])]

    # inverse consistency, when the reverse registration (b -> a) exists
    if args.ice:
        ok = df["status"] == "ok"
        rev = {(r.config, r.texture, r.subject, r.hemi, r.ses_in, r.ses_ref): r.prefix
               for r in df[ok & (df["direction"] == "reverse")].itertuples()}
        n = 0
        for i, r in df[ok & (df["direction"] == "forward")].iterrows():
            key = (r["config"], r["texture"], r["subject"], r["hemi"], r["ses_ref"], r["ses_in"])
            if key not in rev:
                continue
            base = os.path.join(args.inputs, r["subject"])
            a_sph = f"{base}/{r['ses_in']}/{r['subject']}_{r['ses_in']}_hemi-{r['hemi']}.sphere.surf.gii"
            b_sph = f"{base}/{r['ses_ref']}/{r['subject']}_{r['ses_ref']}_hemi-{r['hemi']}.sphere.surf.gii"
            try:
                df.loc[i, "ice_mean_mm"], df.loc[i, "ice_p95_mm"] = inverse_consistency(
                    r["prefix"], rev[key], a_sph, b_sph, r["anat_area_in_mm2"], r["hemi"])
                n += 1
            except SystemExit as e:
                print(f"  inverse consistency failed for {r['pair']}: {e}")
        print(f"  inverse consistency computed for {n} forward registrations")

    if os.path.isfile(args.manifest):
        man = pd.read_csv(args.manifest, sep="\t", dtype=str)
        df = df.merge(man[["config", "family", "sigma_factor", "lambda_factor", "regulariser",
                           "lambda_nonrigid", "sigma_in_nonrigid", "sigma_ref_nonrigid"]],
                      on="config", how="left")
    out_dir = os.path.join(args.root, "results")
    os.makedirs(out_dir, exist_ok=True)
    drop = [c for c in df.columns if c.startswith("hist_")]
    df.drop(columns=drop).to_csv(os.path.join(out_dir, "sweep_metrics.csv"), index=False)
    np.savez_compressed(os.path.join(out_dir, "distortion_histograms.npz"),
                        **{f"{c}|{t}|{k}": np.mean(v, axis=0) for (c, t, k), v in hists.items()},
                        **{f"edges|{k}": np.linspace(*HIST[k][:2], HIST[k][2] + 1) for k in HIST})

    # ---- summary: one row per config x texture (forward registrations) --------
    fw = df[df["direction"] == "forward"]
    ok = fw[fw["status"] == "ok"]
    summ = []
    for (cfg, tex), g in fw.groupby(["config", "texture"]):
        go = g[g["status"] == "ok"]
        row = {"config": cfg, "texture": tex, "n_registrations": len(go),
               "n_failed": int((g["status"] == "failed").sum()),
               "msm_binary": ", ".join(sorted({os.path.basename(str(b)) for b in
                                               go.get("msm_binary", pd.Series(dtype=str)).dropna()}))}
        for c, _, _, _ in SUMMARY_COLS:
            if c in go and go[c].notna().any():
                row[c] = float(go[c].median())
                row[c + "_q1"] = float(go[c].quantile(0.25))
                row[c + "_q3"] = float(go[c].quantile(0.75))
        summ.append(row)
    s = pd.DataFrame(summ)
    if os.path.isfile(args.manifest):
        s = s.merge(man, on="config", how="left")
    # paired difference with the reference config (same pairs only)
    ref = ok[ok["config"] == args.reference_config]
    if len(ref):
        for c in ("corr_tex_after", "corr_curv_after", "areal_p95", "expansion_roughness"):
            if c not in ok:
                continue
            m = ok[["config", "texture", "pair", c]].merge(
                ref[["texture", "pair", c]], on=["texture", "pair"], suffixes=("", "_ref"))
            d = (m[c] - m[c + "_ref"]).groupby([m["config"], m["texture"]]).median()
            s[f"{c}_vs_{args.reference_config}"] = [d.get((a, b), np.nan)
                                                     for a, b in zip(s["config"], s["texture"])]
    # Pareto front on the paired medians (same pairs as the config in use) when that
    # config was run, so pair-to-pair differences do not decide; otherwise on medians
    s["pareto"] = False
    for tex, g in s.groupby("texture"):
        cols = [(f"{c}_vs_{args.reference_config}", hi) for c, hi in PARETO_ON
                if f"{c}_vs_{args.reference_config}" in g]
        if len(cols) < 2:
            cols = [(c, hi) for c, hi in PARETO_ON if c in g]
        s.loc[g.index, "pareto"] = pareto(g, cols)
    order = {c: i for i, c in enumerate(man["config"])} if os.path.isfile(args.manifest) else {}
    s["_o"] = [order.get(c, 999) for c in s["config"]]
    s = s.sort_values(["texture", "_o"]).drop(columns="_o")
    s.to_csv(os.path.join(out_dir, "sweep_summary.csv"), index=False)
    write_markdown(s, os.path.join(out_dir, "sweep_summary.md"), args.reference_config)
    print(f"  {len(df)} registrations ({(df['status'] == 'failed').sum()} failed) -> "
          f"{out_dir}/sweep_metrics.csv\n  summary -> {out_dir}/sweep_summary.csv and .md")


def write_markdown(s, path, ref_cfg):
    lines = ["# MSM configuration sweep: summary", "",
             "Medians over the forward registrations (younger session onto the next one), "
             "[first quartile, third quartile] in brackets. Correlations and Dice: higher is "
             "better. Distortion, roughness, inverse consistency: lower is better. "
             "'Pareto' marks configurations that no other configuration beats on held-out "
             "curvature correlation, areal distortion (p95) and expansion roughness at the "
             "same time.", ""]
    for tex, g in s.groupby("texture", sort=False):
        cols = [c for c in SUMMARY_COLS if c[0] in g and g[c[0]].notna().any()]
        lines += [f"## Driven by {tex}", "",
                  "| config | regulariser | lambda | sigma in / ref | n (failed) | "
                  + " | ".join(lab for _, lab, _, _ in cols) + " | Pareto |",
                  "|" + "---|" * (5 + len(cols) + 1)]
        for _, r in g.iterrows():
            cells = []
            for c, _, _, fmt in cols:
                v = r.get(c)
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    cells.append("")
                    continue
                q1, q3 = r.get(c + "_q1"), r.get(c + "_q3")
                scale = 100 if c == "areal_frac_gt1" else 1
                txt = fmt.format(v * scale)
                if q1 is not None and np.isfinite(q1) and c not in ("folded_triangles",):
                    txt += f" [{fmt.format(q1 * scale)}, {fmt.format(q3 * scale)}]"
                cells.append(txt)
            sig = f"{r.get('sigma_in_nonrigid', '')} / {r.get('sigma_ref_nonrigid', '')}"
            reg = str(r.get("regulariser", ""))
            lines.append(f"| {r['config']} | {reg} | {r.get('lambda_nonrigid', '')} | {sig} | "
                         f"{r['n_registrations']} ({r['n_failed']}) | " + " | ".join(cells)
                         + f" | {'yes' if r['pareto'] else ''} |")
        lines.append("")
    vs = [c for c in s.columns if c.endswith(f"_vs_{ref_cfg}")]
    if vs:
        lines += [f"## Paired differences with {ref_cfg} (same pairs, median)", "",
                  "| config | texture | " + " | ".join(c.replace(f"_vs_{ref_cfg}", "") for c in vs)
                  + " |", "|" + "---|" * (2 + len(vs))]
        for _, r in s.iterrows():
            lines.append(f"| {r['config']} | {r['texture']} | "
                         + " | ".join("" if not np.isfinite(r[c]) else f"{r[c]:+.4f}" for c in vs)
                         + " |")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("scale-anat")
    a.add_argument("inp"); a.add_argument("ref"); a.add_argument("out"); a.add_argument("--hemi")
    a = sp.add_parser("one")
    a.add_argument("--in", dest="inp", required=True)
    a.add_argument("--ref", required=True)
    a.add_argument("--texture", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--config", required=True)
    a.add_argument("--direction", default="forward", choices=["forward", "reverse"])
    a.add_argument("--runtime", type=float, default=float("nan"))
    a.add_argument("--msm-binary", default="msm", help="path of the msm that registered the pair")
    a = sp.add_parser("collect")
    a.add_argument("--root", required=True)
    a.add_argument("--manifest", required=True)
    a.add_argument("--inputs", default="/envau/work/meca/users/dienye.h/python_files/Babofet/msm_inputs")
    a.add_argument("--reference-config", default="baboon_sx1",
                   help="config used now; paired differences are computed against it")
    a.add_argument("--ice", action="store_true",
                   help="inverse consistency for pairs registered in both directions")
    args = p.parse_args()
    {"scale-anat": cmd_scale_anat, "one": cmd_one, "collect": cmd_collect}[args.cmd](args)


if __name__ == "__main__":
    main()
