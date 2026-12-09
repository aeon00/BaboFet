#!/usr/bin/env python3
"""
msm_tools.py — the MSM command-line tools wrapped for this pipeline, plus the few
file operations MSM does not do (written with nibabel + numpy, the libraries slam
itself is built on). Replaces every wb_command call of the pipeline.

MSM tools used (they come with MSM / FSL; the check below says if one is missing):
    msmapplywarp                 carry a mesh through a registration (chaining), or
                                 resample an anatomical surface onto another mesh (-anat)
    msmresamplemetric            move a texture from one sphere onto another
      (older name: msmresample)  (-adap_bary = adaptive barycentric; no option = nearest vertex)
    estimate_metric_distortion   areal distortion log2(area after / area before); not
                                 shipped with every FSL build: when it is missing, the
                                 same measure is computed here from vertex areas

Not done by MSM, so done here:
    set-structure   GIFTI tags CORTEX_LEFT / CORTEX_RIGHT (+ surface type), as wb -set-structure
    fix-sphere      centre the sphere at the origin (least-squares fit) and set radius 100
    flip            multiply a texture by -1

The MSM tools choose their own output file names (they add extensions), so every
wrapper runs the tool in a temporary folder, finds what it wrote and saves it under
the name you asked for, with the structure tag set.

Command line (used by the shell scripts):
    msm_tools.py check
    msm_tools.py applywarp  <mesh> <out.surf.gii> --original A --deformed B [--hemi L]
    msm_tools.py anat       <target_sphere> <out.surf.gii> --sphere S --anat W [--hemi L]
    msm_tools.py resample   <data.func.gii> <data_sphere> <target_sphere> <out.func.gii>
                            [--method adap_bary|nearest] [--hemi L]
    msm_tools.py distortion <before.surf.gii> <after.surf.gii> <out.func.gii> [--hemi L]
    msm_tools.py set-structure <file.gii> <L|R> [--type ANATOMICAL|INFLATED|SPHERICAL]
    msm_tools.py fix-sphere <in.surf.gii> <out.surf.gii> [--radius 100]
    msm_tools.py flip       <in.func.gii> <out.func.gii>
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile

import nibabel as nib
import numpy as np

STRUCT = {"L": "CORTEX_LEFT", "R": "CORTEX_RIGHT",
          "CORTEX_LEFT": "CORTEX_LEFT", "CORTEX_RIGHT": "CORTEX_RIGHT"}
RESAMPLE_TOOLS = ("msmresamplemetric", "msmresample")
INTENT_POINTSET = nib.nifti1.intent_codes["NIFTI_INTENT_POINTSET"]


# --------------------------------------------------------------------------- #
# tools
# --------------------------------------------------------------------------- #
def tool(*names):
    for n in names:
        if shutil.which(n):
            return n
    sys.exit(f"MSM tool not found: {' or '.join(names)} "
             "(load MSM/FSL first: source env_setup.sh with NEED_MSM=1)")


def run(cmd):
    r = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True)
    if r.returncode != 0:
        sys.exit(f"command failed ({r.returncode}): {' '.join(map(str, cmd))}\n{r.stdout}")
    return r.stdout


def written(base, prefer=None):
    """The file an MSM tool wrote for output name `base` (it adds its own extension)."""
    found = sorted(f for f in glob.glob(base + "*") if os.path.isfile(f))
    if not found:
        sys.exit(f"MSM wrote nothing for {base}")
    if prefer:
        pick = [f for f in found if prefer in os.path.basename(f)]
        if pick:
            return pick[0]
    return found[0]


def load(path):
    """GIFTI whatever its extension (MSM output names do not always end in .gii)."""
    return nib.gifti.GiftiImage.from_filename(path)


# --------------------------------------------------------------------------- #
# GIFTI helpers
# --------------------------------------------------------------------------- #
def _set_meta(meta, key, value):
    try:
        meta[key] = value
    except TypeError:                                   # nibabel < 4
        meta.data = [p for p in meta.data if p.name != key]
        meta.data.append(nib.gifti.GiftiNVPairs(key, value))


def tag(img, hemi=None, surface_type=None):
    """Same tags as wb_command -set-structure."""
    if hemi:
        s = STRUCT[hemi]
        _set_meta(img.meta, "AnatomicalStructurePrimary", s)
        for d in img.darrays:
            _set_meta(d.meta, "AnatomicalStructurePrimary", s)
    if surface_type:
        for d in img.darrays:
            if d.intent == INTENT_POINTSET:
                _set_meta(d.meta, "GeometricType", surface_type.capitalize())
    return img


def set_structure(path, hemi, surface_type=None):
    img = nib.load(path)
    nib.save(tag(img, hemi, surface_type), path)


def surf_arrays(img):
    return (np.asarray(img.agg_data("pointset"), np.float64),
            np.asarray(img.agg_data("triangle"), np.int32))


def save_surf(xyz, tri, path, hemi=None, surface_type=None):
    img = nib.gifti.GiftiImage(darrays=[
        nib.gifti.GiftiDataArray(np.asarray(xyz, np.float32), intent="NIFTI_INTENT_POINTSET",
                                 datatype="NIFTI_TYPE_FLOAT32"),
        nib.gifti.GiftiDataArray(np.asarray(tri, np.int32), intent="NIFTI_INTENT_TRIANGLE",
                                 datatype="NIFTI_TYPE_INT32")])
    nib.save(tag(img, hemi, surface_type), path)


def metric_array(img):
    """(n_vertices, n_columns)."""
    cols = [np.asarray(d.data, np.float64).ravel() for d in img.darrays]
    return np.column_stack(cols)


def save_metric(values, path, hemi=None):
    v = np.asarray(values, np.float32)
    v = v.reshape(len(v), -1)
    img = nib.gifti.GiftiImage(darrays=[
        nib.gifti.GiftiDataArray(v[:, k], intent="NIFTI_INTENT_SHAPE",
                                 datatype="NIFTI_TYPE_FLOAT32") for k in range(v.shape[1])])
    nib.save(tag(img, hemi), path)


def sphere_fit(xyz):
    """Least-squares sphere centre and mean radius."""
    A = np.column_stack([2 * xyz, np.ones(len(xyz))])
    c = np.linalg.lstsq(A, (xyz ** 2).sum(1), rcond=None)[0][:3]
    return c, float(np.linalg.norm(xyz - c, axis=1).mean())


def to_radius(xyz, radius=100.0, recentre=False):
    if recentre:
        xyz = xyz - sphere_fit(xyz)[0]
    n = np.linalg.norm(xyz, axis=1, keepdims=True)
    return xyz / np.maximum(n, 1e-12) * radius


def vertex_areas(xyz, tri):
    a, b, c = xyz[tri[:, 0]], xyz[tri[:, 1]], xyz[tri[:, 2]]
    fa = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    return np.bincount(tri.ravel(), np.repeat(fa / 3.0, 3), minlength=len(xyz))


# --------------------------------------------------------------------------- #
# MSM wrappers
# --------------------------------------------------------------------------- #
def applywarp(mesh, out, original, deformed, hemi=None, radius=100.0):
    """Carry `mesh` (aligned with `original`) through the registration original -> deformed.
    Same operation as wb -surface-sphere-project-unproject mesh original deformed out."""
    with tempfile.TemporaryDirectory() as t:
        base = f"{t}/warped"
        run([tool("msmapplywarp"), mesh, base, "-original", original, "-deformed", deformed])
        xyz, tri = surf_arrays(load(written(base)))
    save_surf(to_radius(xyz, radius), tri, out, hemi, "SPHERICAL")


def anat_onto(target_sphere, out, sphere, anat, hemi=None):
    """Anatomical surface `anat` (whose vertices sit at `sphere`) resampled onto the mesh of
    `target_sphere`: target triangles, anat's shape. Same as wb -surface-resample anat sphere
    target_sphere BARYCENTRIC out."""
    with tempfile.TemporaryDirectory() as t:
        base = f"{t}/anat"
        run([tool("msmapplywarp"), target_sphere, base, "-anat", sphere, anat])
        xyz, tri = surf_arrays(load(written(base)))
    n_target = len(surf_arrays(nib.load(target_sphere))[0])
    if len(xyz) != n_target:
        sys.exit(f"msmapplywarp -anat gave {len(xyz)} vertices, target mesh has {n_target}")
    save_surf(xyz, tri, out, hemi, "ANATOMICAL")


def resample(data, data_sphere, target_sphere, out=None, method="adap_bary", hemi=None):
    """Texture on `data_sphere` -> values on the vertices of `target_sphere`.
    method: 'adap_bary' (continuous values) or 'nearest' (labels: value of the closest
    vertex, never a blend). `data` may be a file or an (n, k) array. Returns (n_target, k)."""
    with tempfile.TemporaryDirectory() as t:
        if not isinstance(data, (str, os.PathLike)):
            arr = np.asarray(data, np.float64).reshape(len(data), -1)
            data = f"{t}/in.func.gii"
            save_metric(arr, data)
        k_in = len(nib.load(data).darrays)
        base = f"{t}/resampled"
        cmd = [tool(*RESAMPLE_TOOLS), data_sphere, base, "-labels", data, "-project", target_sphere]
        if method == "adap_bary":
            cmd.append("-adap_bary")
        elif method != "nearest":
            sys.exit(f"unknown method {method}")
        run(cmd)
        values = metric_array(load(written(base, prefer=".func")))
    if values.shape[1] != k_in and values.shape[0] == k_in:       # (k, n) layout
        values = values.T
    if values.shape[1] != k_in:
        sys.exit(f"resampled texture has {values.shape[1]} columns, input {k_in}")
    if out:
        save_metric(values, out, hemi)
    return values


def distortion(before, after, out, hemi=None):
    """Areal distortion log2(area after / area before) per vertex.
    Uses MSM's estimate_metric_distortion when it is installed; otherwise computes it here
    from the vertex areas (one third of each adjacent triangle), which is the same measure.
    The total-area ratio is taken out (e.g. anatomy vs radius-100 sphere), so 0 = no local
    stretching."""
    xb, tb = surf_arrays(nib.load(before))
    xa, ta = surf_arrays(nib.load(after))
    if len(xb) != len(xa):
        sys.exit(f"distortion: {before} and {after} have different vertex counts")
    ab, aa = vertex_areas(xb, tb), vertex_areas(xa, ta)
    if not shutil.which("estimate_metric_distortion"):
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.log2((aa / aa.sum()) / (ab / ab.sum()))
        d[~np.isfinite(d)] = 0.0
        save_metric(d, out, hemi)
        return d
    with tempfile.TemporaryDirectory() as t:
        base = f"{t}/dist"
        run([tool("estimate_metric_distortion"), before, after, base])
        d = metric_array(load(written(base, prefer="areal")))[:, 0]
    offset = np.log2(aa.sum() / ab.sum())
    med = float(np.median(d[np.isfinite(d)]))
    if abs(offset) > 0.5 and abs(med - offset) < abs(med):        # not normalised by the tool
        d = d - offset
    save_metric(d, out, hemi)
    return d


def check():
    ok = True
    for names in (("msmapplywarp",), RESAMPLE_TOOLS, ("msm",)):
        found = next((n for n in names if shutil.which(n)), None)
        print(f"  {' / '.join(names):<32} {found and shutil.which(found) or 'MISSING'}")
        ok &= found is not None
    found = shutil.which("estimate_metric_distortion")
    print(f"  {'estimate_metric_distortion':<32} {found or 'not installed (computed in python)'}")
    return ok


# --------------------------------------------------------------------------- #
# command line
# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    sp.add_parser("check")
    a = sp.add_parser("applywarp")
    a.add_argument("mesh"); a.add_argument("out")
    a.add_argument("--original", required=True); a.add_argument("--deformed", required=True)
    a.add_argument("--hemi"); a.add_argument("--radius", type=float, default=100.0)
    a = sp.add_parser("anat")
    a.add_argument("target_sphere"); a.add_argument("out")
    a.add_argument("--sphere", required=True); a.add_argument("--anat", required=True)
    a.add_argument("--hemi")
    a = sp.add_parser("resample")
    a.add_argument("data"); a.add_argument("data_sphere"); a.add_argument("target_sphere")
    a.add_argument("out"); a.add_argument("--method", default="adap_bary",
                                          choices=["adap_bary", "nearest"])
    a.add_argument("--hemi")
    a = sp.add_parser("distortion")
    a.add_argument("before"); a.add_argument("after"); a.add_argument("out"); a.add_argument("--hemi")
    a = sp.add_parser("set-structure")
    a.add_argument("file"); a.add_argument("hemi"); a.add_argument("--type")
    a = sp.add_parser("fix-sphere")
    a.add_argument("inp"); a.add_argument("out"); a.add_argument("--radius", type=float, default=100.0)
    a.add_argument("--hemi")
    a = sp.add_parser("flip")
    a.add_argument("inp"); a.add_argument("out"); a.add_argument("--hemi")
    args = p.parse_args()

    if args.cmd == "check":
        sys.exit(0 if check() else 1)
    if args.cmd == "applywarp":
        applywarp(args.mesh, args.out, args.original, args.deformed, args.hemi, args.radius)
    elif args.cmd == "anat":
        anat_onto(args.target_sphere, args.out, args.sphere, args.anat, args.hemi)
    elif args.cmd == "resample":
        resample(args.data, args.data_sphere, args.target_sphere, args.out, args.method, args.hemi)
    elif args.cmd == "distortion":
        distortion(args.before, args.after, args.out, args.hemi)
    elif args.cmd == "set-structure":
        set_structure(args.file, args.hemi, args.type)
    elif args.cmd == "fix-sphere":
        xyz, tri = surf_arrays(nib.load(args.inp))
        c, r = sphere_fit(xyz)
        save_surf(to_radius(xyz, args.radius, recentre=True), tri, args.out, args.hemi, "SPHERICAL")
        print(f"sphere: centre moved by {np.linalg.norm(c):.3f}, radius {r:.2f} -> {args.radius:g}")
    elif args.cmd == "flip":
        img = nib.load(args.inp)
        save_metric(-metric_array(img), args.out, args.hemi)


if __name__ == "__main__":
    main()