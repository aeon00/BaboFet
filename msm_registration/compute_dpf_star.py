#!/usr/bin/env python3
"""
compute_dpf_star.py — curvature and DPF-star of one anatomical surface, both from slam
and nothing else:

    curvature  slam.curvature.curvatures_and_derivatives -> principal curvatures k1, k2;
               mean curvature = (k1 + k2) / 2, z-score filtered (z = 3) with slam's
               TextureND.z_score_filtering — the same curvature SPANGY uses
               (spangy_babofet_pymesh.py, filt_mean_curv_<label>.gii)
    DPF-star   slam.sulcal_depth.dpf_star, slam's own implementation, called with its own
               defaults for the curvature (it computes slam's curvature itself)

There is no fallback: if this slam has no slam.sulcal_depth.dpf_star the script stops
and says so (update slam in the babofet environment).

Usage:
    compute_dpf_star.py <anat.surf.gii> <out_dpfstar.func.gii>
                        [--alpha 500] [--adaptation volume_hull|volume|surface]
                        [--curv-out <prefix.curv.func.gii>]
                        [--principal-out <prefix.principal_curv.func.gii>] [--skip-dpf]

The mesh is read with slam.io (vertex order kept), so the textures match the sphere made
from the same surface. Parameters and the scale factor lc go to <out>.json.
"""
import argparse
import inspect
import json
import os
import sys

import numpy as np
import slam.curvature as scurv
import slam.io as sio
import slam.texture as stex

try:
    from slam.sulcal_depth import dpf_star
except ImportError as e:
    sys.exit(f"slam.sulcal_depth.dpf_star not available in this slam ({e}). "
             "Install a slam version that includes it; no other implementation is used.")


def save(values, path):
    sio.write_texture(stex.TextureND(darray=np.asarray(values, np.float32)), path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("anat")
    p.add_argument("out")
    p.add_argument("--alpha", type=float, default=500.0)
    p.add_argument("--adaptation", default="volume_hull",
                   choices=["volume_hull", "volume", "surface"])
    p.add_argument("--curv-out", help="also save slam's filtered mean curvature here")
    p.add_argument("--principal-out", help="also save slam's two principal curvatures here")
    p.add_argument("--skip-dpf", action="store_true", help="curvature only")
    args = p.parse_args()

    mesh = sio.load_mesh(args.anat)
    n = len(mesh.vertices)
    print(f"[slam] {os.path.basename(args.anat)}: {n} vertices")

    # ---- curvature (slam) --------------------------------------------------------
    if args.curv_out or args.principal_out:
        princ, _, _ = scurv.curvatures_and_derivatives(mesh)
        mean_curv = 0.5 * (princ[0, :] + princ[1, :])
        tex = stex.TextureND(darray=mean_curv)
        tex.z_score_filtering(z_thresh=3)
        filt = np.asarray(tex.darray).squeeze()
        if args.curv_out:
            save(filt, args.curv_out)
            print(f"[slam] mean curvature (filtered) range [{filt.min():.4f}, {filt.max():.4f}]"
                  f" -> {args.curv_out}")
        if args.principal_out:
            save(princ, args.principal_out)

    if args.skip_dpf:
        return

    # ---- DPF-star (slam's own function, its own curvature) -------------------------
    kw = dict(alphas=[args.alpha], adaptation=args.adaptation)
    params = inspect.signature(dpf_star).parameters
    kw = {k: v for k, v in kw.items() if k in params}
    print(f"[slam] slam.sulcal_depth.dpf_star({', '.join(f'{k}={v}' for k, v in kw.items())})")
    res = dpf_star(mesh, **kw)
    dpf, lc = res if isinstance(res, tuple) and len(res) == 2 else (res, None)
    values = np.asarray(dpf[0] if np.ndim(dpf) > 1 or isinstance(dpf, list) else dpf, np.float32)

    if values.shape[0] != n:
        sys.exit("DPF-star length does not match vertex count")
    if not np.all(np.isfinite(values)):
        sys.exit("DPF-star contains NaN/Inf")
    save(values, args.out)

    with open(os.path.splitext(args.out)[0] + ".json", "w") as f:
        json.dump({"alpha": args.alpha, "adaptation": args.adaptation,
                   "lc": None if lc is None else float(lc),
                   "source": "slam.sulcal_depth.dpf_star",
                   "curvature": "slam (dpf_star's own default)"}, f, indent=2)
    print(f"[slam] DPF-star lc={'n/a' if lc is None else f'{float(lc):.3f}'}  "
          f"range=[{values.min():.4f}, {values.max():.4f}]")


if __name__ == "__main__":
    main()
