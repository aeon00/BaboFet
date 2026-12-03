#!/usr/bin/env python3
"""
collect_roi_viewer.py — gather, for one animal, everything the viewer hub needs to
show each painted region on every session's ORIGINAL mesh with SPANGY's own
dominant band: the mesh, the band map and the region, named so the hub pairs
them automatically. Run after propagate_roi.py.

The hub's ROI dropdown, set to "Auto", picks the file named roi_used_* that matches
the mesh's subject, session and hemisphere; the texture dropdown, set to "Auto"
with the filter "dom_band", picks the band map the same way.

Usage (cluster or local, python with nibabel):
    python collect_roi_viewer.py --sub sub-Bibi                       # all regions found
    python collect_roi_viewer.py --sub sub-Bibi --rois AS STS --inflated
    python collect_roi_viewer.py --sub sub-Bibi --link                # symlinks, no copies
    python collect_roi_viewer.py --sub sub-Bibi --onref --texture dpfstar --inflated
        # REFERENCE-MESH version: every session's surface on the reference mesh, the bands
        # from resample_spangy_bands.py, and your painted region itself (it was drawn on
        # the reference mesh, so it fits every session unchanged; no propagate_roi.py needed).
        # Meshes split into white/ and inflated/, each by hemisphere; dominant and
        # determinant bands in separate folders, each with the region files.

Output:
    <BASE>/roi_viewer/<sub>/meshes/
        <sub>_<ses>_hemi-<H>.white.surf.gii        original mesh (as registered)
        <sub>_<ses>_hemi-<H>.inflated.surf.gii     with --inflated
    <BASE>/roi_viewer/<sub>/<ROI>/
        <sub>_<ses>_hemi-<H>.dom_band.gii          slam's own dominant band (original mesh)
        <sub>_<ses>_hemi-<H>.det_band.gii          determinant band, when available
        roi_used_<sub>_<ses>_hemi-<H>_<ROI>.gii    the region carried onto that mesh

In the hub: mesh directory = roi_viewer/<sub>/meshes, texture directory =
roi_viewer/<sub>/<ROI>, texture filter "dom_band", texture and ROI on "Auto".

With --onref, under roi_viewer/<sub>/onref_<texture>/:
(onref<nn> in every name = on the reference mesh of session <nn>, e.g. onref10)
    white/hemi-L/, white/hemi-R/
        <sub>_<ses>_hemi-<H>_onref<nn>.white.surf.gii        session's own shape, resampled
    inflated/hemi-L/, inflated/hemi-R/                       (--inflated)
        <sub>_<ses>_hemi-<H>_onref<nn>.refinflated.surf.gii  the REFERENCE session's inflated
                                                             surface (same for every session)
    <ROI>/dom_band/
        <sub>_<ses>_hemi-<H>_onref<nn>.dom_band.gii          dom_band_from_bands
        roi_used_<sub>_<ses>_hemi-<H>_onref<nn>_<ROI>.gii    your painting, copied per session
    <ROI>/det_band/
        <sub>_<ses>_hemi-<H>_onref<nn>.det_band.gii          det_band_from_bands
        roi_used_<sub>_<ses>_hemi-<H>_onref<nn>_<ROI>.gii    same painting
In the hub: mesh directory = white/hemi-L (or inflated/hemi-L, or hemi-R), texture directory
= <ROI>/dom_band or <ROI>/det_band, texture and ROI on "Auto".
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
    if os.path.lexists(dst):
        os.remove(dst)
    if link:
        os.symlink(os.path.abspath(src), dst)
    else:
        shutil.copy2(src, dst)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sub", required=True)
    p.add_argument("--rois", nargs="*", default=None,
                   help="region names (default: every folder in <sub>/rois/)")
    p.add_argument("--texture", default="dpfstar",
                   help="registrations used by propagate_roi.py (folder native_<texture>)")
    p.add_argument("--inflated", action="store_true", help="also copy inflated surfaces")
    p.add_argument("--link", action="store_true", help="symlinks instead of copies")
    p.add_argument("--onref", action="store_true",
                   help="reference-mesh version (bands from resample_spangy_bands.py)")
    args = p.parse_args()
    if args.onref:
        return collect_onref(args)
    sub = args.sub
    inputs = f"{BASE}/msm_inputs/{sub}"
    spangy = f"{BASE}/{sub}/analysis/spangy_pymesh/textures"
    rois = args.rois or sorted(os.path.basename(d) for d in glob.glob(f"{BASE}/{sub}/rois/*")
                               if os.path.isdir(d))
    out = f"{BASE}/roi_viewer/{sub}"
    mesh_dir = f"{out}/meshes"
    os.makedirs(mesh_dir, exist_ok=True)

    # ---- meshes: every prepared session, both hemispheres ----------------------
    meshes = {}
    for anat in sorted(glob.glob(f"{inputs}/ses-*/{sub}_ses-*_hemi-*.anat.surf.gii")):
        label = os.path.basename(anat).replace(".anat.surf.gii", "")
        meshes[label] = n_vertices(anat)
        put(anat, f"{mesh_dir}/{label}.white.surf.gii", args.link)
        infl = anat.replace(".anat.surf.gii", ".inflated.surf.gii")
        if args.inflated and os.path.isfile(infl):
            put(infl, f"{mesh_dir}/{label}.inflated.surf.gii", args.link)
    print(f"{sub}: {len(meshes)} meshes -> {mesh_dir}")
    if not meshes:
        print(f"  no meshes under {inputs}")
        return

    # ---- per region: band maps + the region on each original mesh ---------------
    for roi in rois:
        rdir = f"{out}/{roi}"
        os.makedirs(rdir, exist_ok=True)
        native = f"{BASE}/{sub}/rois/{roi}/native_{args.texture}"
        done, notes = 0, []
        for label, nv in meshes.items():
            roi_file = f"{native}/{label}_{roi}.label.func.gii"
            band = f"{spangy}/spangy_dom_band_{label}.gii"
            det = f"{spangy}/spangy_det_band_{label}.gii"
            if not os.path.isfile(roi_file):
                notes.append(f"{label}: no region file (run propagate_roi.py --name {roi})")
                continue
            if not os.path.isfile(band):
                notes.append(f"{label}: no SPANGY dominant band")
                continue
            sizes = {"region": n_vertices(roi_file), "dominant band": n_vertices(band)}
            bad = {k: v for k, v in sizes.items() if v != nv}
            if bad:
                notes.append(f"{label}: vertex counts differ from the mesh ({nv}): {bad} -> skipped")
                continue
            put(band, f"{rdir}/{label}.dom_band.gii", args.link)
            if os.path.isfile(det) and n_vertices(det) == nv:
                put(det, f"{rdir}/{label}.det_band.gii", args.link)
            put(roi_file, f"{rdir}/roi_used_{label}_{roi}.gii", args.link)
            done += 1
        print(f"  {roi:<10} {done} sessions -> {rdir}")
        for n in notes:
            print(f"      {n}")

    print(f"\nIn the hub: mesh directory {mesh_dir}\n"
          f"            texture directory {out}/<ROI>, filter 'dom_band', texture and ROI on Auto")


def onref_tag(ref):
    """'ses-10' -> 'onref10'. Written without 'ses-' on purpose: the hub reads the session
    from the first ses-<nn> in a file name, and a second one could pair the wrong files."""
    return "onref" + ref.split("-", 1)[1]


def collect_onref(args):
    """Reference-mesh version: surfaces_on_ref + spangy_on_ref + the painted region."""
    sub, tex = args.sub, args.texture
    rois = args.rois or sorted(os.path.basename(d) for d in glob.glob(f"{BASE}/{sub}/rois/*")
                               if os.path.isdir(d))
    out = f"{BASE}/roi_viewer/{sub}/onref_{tex}"

    # ---- meshes: white/hemi-<H>/ and inflated/hemi-<H>/ -------------------------------
    sessions = {}                                   # label -> (hemi, ref, n_vertices)
    n_infl = 0
    for hdir in sorted(glob.glob(f"{BASE}/surfaces_on_ref/{tex}/{sub}/hemi-*")):
        hemi = hdir[-1]
        wdir, idir = f"{out}/white/hemi-{hemi}", f"{out}/inflated/hemi-{hemi}"
        for surf in sorted(glob.glob(f"{hdir}/{sub}_ses-*_hemi-{hemi}_on_ses-*.anat.surf.gii")):
            name = os.path.basename(surf)
            label = name.split("_on_")[0]
            ref = re.search(r"_on_(ses-\d+)", name).group(1)
            nv = n_vertices(surf)
            sessions[label] = (hemi, ref, nv)
            tag = onref_tag(ref)
            os.makedirs(wdir, exist_ok=True)
            put(surf, f"{wdir}/{label}_{tag}.white.surf.gii", args.link)
            if args.inflated:
                infl = f"{BASE}/msm_inputs/{sub}/{ref}/{sub}_{ref}_hemi-{hemi}.inflated.surf.gii"
                if os.path.isfile(infl) and n_vertices(infl) == nv:
                    os.makedirs(idir, exist_ok=True)
                    put(infl, f"{idir}/{label}_{tag}.refinflated.surf.gii", args.link)
                    n_infl += 1
    print(f"{sub} ({tex}, reference mesh): {len(sessions)} session surfaces -> {out}/white/hemi-*"
          + (f", {n_infl} inflated -> {out}/inflated/hemi-*" if args.inflated else ""))
    if not sessions:
        print(f"  none under {BASE}/surfaces_on_ref/{tex}/{sub}/ "
              f"(run resample_to_ref.py --texture {tex} --sub {sub})")
        return

    # ---- per region: <ROI>/dom_band/ and <ROI>/det_band/, each with the painting -------
    kinds = {"dom_band": "dom_band_from_bands", "det_band": "det_band_from_bands"}
    for roi in rois:
        counts, notes = {k: 0 for k in kinds}, []
        for label, (hemi, ref, nv) in sessions.items():
            paint = f"{BASE}/{sub}/rois/{roi}/{sub}_hemi-{hemi}_{roi}.gii"
            if not os.path.isfile(paint):
                notes.append(f"{label}: no painting at {paint}")
                continue
            if n_vertices(paint) != nv:
                notes.append(f"{label}: painting has {n_vertices(paint)} vertices, "
                             f"reference mesh {nv} -> skipped")
                continue
            on = f"{BASE}/spangy_on_ref/{tex}/{sub}/hemi-{hemi}/{label}_on_{ref}"
            for kind, suffix in kinds.items():
                src = f"{on}.{suffix}.func.gii"
                if not os.path.isfile(src):
                    notes.append(f"{label}: no {suffix} (run resample_spangy_bands.py "
                                 f"--texture {tex} --sub {sub})")
                    continue
                if n_vertices(src) != nv:
                    notes.append(f"{label}: {suffix} has {n_vertices(src)} vertices, "
                                 f"reference mesh {nv} -> skipped")
                    continue
                kdir = f"{out}/{roi}/{kind}"
                os.makedirs(kdir, exist_ok=True)
                tag = onref_tag(ref)
                put(src, f"{kdir}/{label}_{tag}.{kind}.gii", args.link)
                put(paint, f"{kdir}/roi_used_{label}_{tag}_{roi}.gii", args.link)
                counts[kind] += 1
        print(f"  {roi:<10} dominant {counts['dom_band']} / determinant {counts['det_band']} "
              f"sessions -> {out}/{roi}/{{dom_band,det_band}}")
        for n in notes:
            print(f"      {n}")

    print(f"\nIn the hub: mesh directory   {out}/white/hemi-L  (or inflated/, or hemi-R)\n"
          f"            texture directory {out}/<ROI>/dom_band  (or det_band), texture and ROI on Auto")


if __name__ == "__main__":
    main()