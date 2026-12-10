#!/usr/bin/env python3
"""
collect_roi_viewer.py — gather, for one subject, everything the viewer hub needs to show
each painted region with the SPANGY bands, sorted into folders the hub can open directly:
one folder per hemisphere, inside it one for the white meshes, one for the inflated
meshes, and per region one for the dominant band and one for the determinant band.

Two views (both by default):
  native   every session's ORIGINAL mesh, SPANGY's own band maps, and the region carried
           onto that mesh by propagate_roi.py (registrations chosen with --texture)
  onref    every session on the animal's REFERENCE mesh: the session's own shape resampled
           (resample_to_ref.py), the bands recomputed there (resample_spangy_bands.py), and
           the painting itself (drawn on the reference mesh, so it fits every session)

Output (<BASE>/roi_viewer/<sub>/):
    native_<texture>/
        hemi-L/                                      (and hemi-R/, same layout)
            white/      <sub>_<ses>_hemi-L.white.surf.gii         original mesh
            inflated/   <sub>_<ses>_hemi-L.inflated.surf.gii      its inflated surface
            <ROI>/dom_band/
                        <sub>_<ses>_hemi-L.dom_band.gii           dominant band (slam)
                        roi_used_<sub>_<ses>_hemi-L_<ROI>.gii     region on that mesh
            <ROI>/det_band/
                        <sub>_<ses>_hemi-L.det_band.gii           determinant band
                        roi_used_<sub>_<ses>_hemi-L_<ROI>.gii     same region
    onref_<texture>/
        hemi-L/                                      (and hemi-R/)
            white/      <sub>_<ses>_hemi-L_onref<nn>.white.surf.gii        resampled shape
            inflated/   <sub>_<ses>_hemi-L_onref<nn>.refinflated.surf.gii  the REFERENCE
                                                     session's inflated surface (same for all)
            <ROI>/dom_band/  <...>_onref<nn>.dom_band.gii + roi_used_<...>_onref<nn>_<ROI>.gii
            <ROI>/det_band/  <...>_onref<nn>.det_band.gii + roi_used_<...>_onref<nn>_<ROI>.gii
    (onref<nn>: on the reference mesh of session <nn>, e.g. onref10)

In the hub, for one hemisphere:
    mesh directory     <view>/hemi-L/white      (or <view>/hemi-L/inflated)
    texture directory  <view>/hemi-L/<ROI>/dom_band   (or det_band)
    texture and ROI on "Auto"

Usage (cluster or local, python with nibabel):
    python collect_roi_viewer.py --sub sub-Bibi --texture dpfstar           # both views
    python collect_roi_viewer.py --sub sub-Bibi --texture dpfstar --view onref
    python collect_roi_viewer.py --sub sub-Bibi --rois AS STS --no-inflated
    python collect_roi_viewer.py --sub sub-Bibi --clean     # first remove this subject's
                                                            # viewer folders (old layouts too)
    python collect_roi_viewer.py --sub sub-Bibi --link      # symlinks instead of copies
"""
import argparse
import glob
import os
import re
import shutil

import nibabel as nib

BASE = "/envau/work/meca/users/dienye.h/python_files/Babofet"


def n_vertices(path):
    img = nib.load(path)
    for d in img.darrays:
        if d.intent == nib.nifti1.intent_codes["NIFTI_INTENT_POINTSET"]:
            return d.data.shape[0]
    return img.darrays[0].data.shape[0]


def put(src, dst, link):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst):
        os.remove(dst)
    if link:
        os.symlink(os.path.abspath(src), dst)
    else:
        shutil.copy2(src, dst)


def onref_tag(ref):
    """'ses-10' -> 'onref10'. Written without 'ses-' on purpose: the hub reads the session
    from the first ses-<nn> in a file name, and a second one could pair the wrong files."""
    return "onref" + ref.split("-", 1)[1]


def find_rois(sub, wanted):
    if wanted:
        return wanted
    return sorted(os.path.basename(d) for d in glob.glob(f"{BASE}/{sub}/rois/*") if os.path.isdir(d))


def report(title, counts, notes):
    print(title)
    for line in counts:
        print(f"  {line}")
    for n in notes:
        print(f"      {n}")


# --------------------------------------------------------------------------- #
# cleaning
# --------------------------------------------------------------------------- #
def clean(sub, rois, views, tex):
    """Remove the folders this script writes for this subject (current and older layouts)."""
    root = f"{BASE}/roi_viewer/{sub}"
    targets = [f"{root}/{v}_{tex}" for v in views]
    targets += [f"{root}/meshes"] + [f"{root}/{r}" for r in rois]      # first layout
    for t in targets:
        if os.path.isdir(t) and os.path.realpath(t).startswith(os.path.realpath(root) + os.sep):
            shutil.rmtree(t)
            print(f"  removed {t}")


# --------------------------------------------------------------------------- #
# native view: original meshes
# --------------------------------------------------------------------------- #
def collect_native(args, rois):
    sub, tex = args.sub, args.texture
    inputs = f"{BASE}/msm_inputs/{sub}"
    spangy = f"{BASE}/{sub}/analysis/spangy_pymesh/textures"
    out = f"{BASE}/roi_viewer/{sub}/native_{tex}"

    meshes = {}                                         # label -> (hemi, n_vertices)
    n_white = {"L": 0, "R": 0}; n_infl = {"L": 0, "R": 0}
    for anat in sorted(glob.glob(f"{inputs}/ses-*/{sub}_ses-*_hemi-*.anat.surf.gii")):
        label = os.path.basename(anat).replace(".anat.surf.gii", "")
        hemi = label[-1]
        meshes[label] = (hemi, n_vertices(anat))
        put(anat, f"{out}/hemi-{hemi}/white/{label}.white.surf.gii", args.link)
        n_white[hemi] += 1
        infl = anat.replace(".anat.surf.gii", ".inflated.surf.gii")
        if args.inflated and os.path.isfile(infl):
            put(infl, f"{out}/hemi-{hemi}/inflated/{label}.inflated.surf.gii", args.link)
            n_infl[hemi] += 1
    if not meshes:
        print(f"native: no meshes under {inputs}")
        return
    counts = [f"hemi-{h}: {n_white[h]} white, {n_infl[h]} inflated meshes" for h in "LR"]

    notes = []
    for roi in rois:
        native = f"{BASE}/{sub}/rois/{roi}/native_{tex}"
        done = {"dom_band": 0, "det_band": 0}
        for label, (hemi, nv) in meshes.items():
            region = f"{native}/{label}_{roi}.label.func.gii"
            if not os.path.isfile(region):
                notes.append(f"{roi} {label}: no region file (run propagate_roi.py --name {roi} "
                             f"--texture {tex})")
                continue
            if n_vertices(region) != nv:
                notes.append(f"{roi} {label}: region has {n_vertices(region)} vertices, mesh {nv}")
                continue
            for kind in done:
                band = f"{spangy}/spangy_{kind}_{label}.gii"
                if not os.path.isfile(band):
                    notes.append(f"{roi} {label}: no {kind} map (run spangy_babofet_pymesh.py)")
                    continue
                if n_vertices(band) != nv:
                    notes.append(f"{roi} {label}: {kind} has {n_vertices(band)} vertices, mesh {nv}")
                    continue
                kdir = f"{out}/hemi-{hemi}/{roi}/{kind}"
                put(band, f"{kdir}/{label}.{kind}.gii", args.link)
                put(region, f"{kdir}/roi_used_{label}_{roi}.gii", args.link)
                done[kind] += 1
        counts.append(f"{roi:<10} dominant band {done['dom_band']}, determinant band "
                      f"{done['det_band']} sessions")
    report(f"native ({sub}, regions carried with {tex}) -> {out}", counts, notes)


# --------------------------------------------------------------------------- #
# onref view: reference mesh
# --------------------------------------------------------------------------- #
def collect_onref(args, rois):
    sub, tex = args.sub, args.texture
    out = f"{BASE}/roi_viewer/{sub}/onref_{tex}"

    sessions = {}                                       # label -> (hemi, ref, n_vertices)
    n_white = {"L": 0, "R": 0}; n_infl = {"L": 0, "R": 0}
    for hdir in sorted(glob.glob(f"{BASE}/surfaces_on_ref/{tex}/{sub}/hemi-*")):
        hemi = hdir[-1]
        for surf in sorted(glob.glob(f"{hdir}/{sub}_ses-*_hemi-{hemi}_on_ses-*.anat.surf.gii")):
            name = os.path.basename(surf)
            label = name.split("_on_")[0]
            ref = re.search(r"_on_(ses-\d+)", name).group(1)
            nv = n_vertices(surf)
            sessions[label] = (hemi, ref, nv)
            tag = onref_tag(ref)
            put(surf, f"{out}/hemi-{hemi}/white/{label}_{tag}.white.surf.gii", args.link)
            n_white[hemi] += 1
            if args.inflated:
                infl = f"{BASE}/msm_inputs/{sub}/{ref}/{sub}_{ref}_hemi-{hemi}.inflated.surf.gii"
                if os.path.isfile(infl) and n_vertices(infl) == nv:
                    put(infl, f"{out}/hemi-{hemi}/inflated/{label}_{tag}.refinflated.surf.gii",
                        args.link)
                    n_infl[hemi] += 1
    if not sessions:
        print(f"onref: no surfaces under {BASE}/surfaces_on_ref/{tex}/{sub}/ "
              f"(run resample_to_ref.py --texture {tex} --sub {sub})")
        return
    counts = [f"hemi-{h}: {n_white[h]} white, {n_infl[h]} inflated meshes" for h in "LR"]

    kinds = {"dom_band": "dom_band_from_bands", "det_band": "det_band_from_bands"}
    notes = []
    for roi in rois:
        done = {k: 0 for k in kinds}
        for label, (hemi, ref, nv) in sessions.items():
            paint = f"{BASE}/{sub}/rois/{roi}/{sub}_hemi-{hemi}_{roi}.gii"
            if not os.path.isfile(paint):
                notes.append(f"{roi} {label}: no painting at {paint}")
                continue
            if n_vertices(paint) != nv:
                notes.append(f"{roi} {label}: painting has {n_vertices(paint)} vertices, "
                             f"reference mesh {nv}")
                continue
            on = f"{BASE}/spangy_on_ref/{tex}/{sub}/hemi-{hemi}/{label}_on_{ref}"
            tag = onref_tag(ref)
            for kind, suffix in kinds.items():
                src = f"{on}.{suffix}.func.gii"
                if not os.path.isfile(src):
                    notes.append(f"{roi} {label}: no {suffix} (run resample_spangy_bands.py "
                                 f"--texture {tex} --sub {sub})")
                    continue
                if n_vertices(src) != nv:
                    notes.append(f"{roi} {label}: {suffix} has {n_vertices(src)} vertices, "
                                 f"reference mesh {nv}")
                    continue
                kdir = f"{out}/hemi-{hemi}/{roi}/{kind}"
                put(src, f"{kdir}/{label}_{tag}.{kind}.gii", args.link)
                put(paint, f"{kdir}/roi_used_{label}_{tag}_{roi}.gii", args.link)
                done[kind] += 1
        counts.append(f"{roi:<10} dominant band {done['dom_band']}, determinant band "
                      f"{done['det_band']} sessions")
    report(f"onref ({sub}, {tex} registrations) -> {out}", counts, notes)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--sub", required=True)
    p.add_argument("--rois", nargs="*", default=None,
                   help="region names (default: every folder in <sub>/rois/)")
    p.add_argument("--texture", default="dpfstar",
                   help="registrations used (sulc | dpfstar): native_<texture>, onref_<texture>")
    p.add_argument("--view", choices=["native", "onref", "both"], default="both")
    p.add_argument("--onref", action="store_true", help="same as --view onref (older option)")
    p.add_argument("--no-inflated", dest="inflated", action="store_false",
                   help="leave out the inflated surfaces")
    p.add_argument("--inflated", dest="inflated", action="store_true",
                   help="include inflated surfaces (default; kept for older commands)")
    p.add_argument("--link", action="store_true", help="symlinks instead of copies")
    p.add_argument("--clean", action="store_true",
                   help="first remove this subject's viewer folders written by this script "
                        "(this texture's views, and the older meshes/ and <ROI>/ folders)")
    p.set_defaults(inflated=True)
    args = p.parse_args()
    if args.onref:
        args.view = "onref"
    views = ["native", "onref"] if args.view == "both" else [args.view]
    rois = find_rois(args.sub, args.rois)
    if not rois:
        print(f"no regions under {BASE}/{args.sub}/rois/")
    if args.clean:
        clean(args.sub, rois, views, args.texture)
    if "native" in views:
        collect_native(args, rois)
    if "onref" in views:
        collect_onref(args, rois)

    print("\nIn the hub (per hemisphere):\n"
          f"  mesh directory     {BASE}/roi_viewer/{args.sub}/<view>/hemi-L/white   (or inflated)\n"
          f"  texture directory  {BASE}/roi_viewer/{args.sub}/<view>/hemi-L/<ROI>/dom_band"
          "   (or det_band)\n"
          f"  <view> = native_{args.texture} or onref_{args.texture}; texture and ROI on Auto")


if __name__ == "__main__":
    main()