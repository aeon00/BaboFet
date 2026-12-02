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
    args = p.parse_args()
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


if __name__ == "__main__":
    main()