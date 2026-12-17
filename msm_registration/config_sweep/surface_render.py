#!/usr/bin/env python3
"""
surface_render.py - draw a triangle mesh with a texture in a matplotlib axis, without
OpenGL (works on cluster nodes with no display). Flat-shaded faces drawn back to front
(painter's algorithm), back faces culled, and optional iso-lines of a second texture
drawn only where the surface is visible (coarse depth buffer).

    from surface_render import render, view_direction
    render(ax, xyz, tri, values, cmap="RdBu_r", vmin=-1, vmax=1,
           view=view_direction("L", "lateral"), contour=other_values, level=0.8)

Iso-lines are traced on a copy of the field averaged over mesh neighbours
(line_smooth iterations, default 5) so that noise does not break them into specks.

Views assume the meshes are in RAS-like coordinates (x left-right, y posterior-anterior,
z inferior-superior). If yours are not, pass --lateral-axis to the figure script
(e.g. "+y") or give view=(direction, up) yourself.
"""
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import Normalize, to_rgba_array

AXES = {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}


def parse_axis(s):
    s = s.strip().lower()
    sign = -1.0 if s.startswith("-") else 1.0
    return sign * AXES[s.lstrip("+-")]


def view_direction(hemi, view, lateral_axis=None, up="+z"):
    """(direction from the brain toward the camera, up vector) for a named view.
    lateral_axis: direction that points out of the LEFT hemisphere's lateral surface
    (RAS: '-x'); the right hemisphere uses the opposite."""
    lat = parse_axis(lateral_axis or "-x")
    if hemi.upper().startswith("R"):
        lat = -lat
    u = parse_axis(up)
    d = {"lateral": lat, "medial": -lat, "dorsal": u, "ventral": -u}[view]
    if view in ("dorsal", "ventral"):
        # anterior up on the page; assumes y is anterior unless the lateral axis is y
        u = AXES["x"] if abs(lat[1]) > 0.5 else AXES["y"]
    return d, u


def _frame(direction, up):
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    u = np.asarray(up, float)
    u = u - (u @ d) * d
    u /= np.linalg.norm(u)
    right = np.cross(-d, u)                     # camera looks along -d
    return right, u, d


def outward_sign(xyz, tri):
    """+1 if the triangles are ordered with outward normals, -1 otherwise."""
    a, b, c = xyz[tri[:, 0]], xyz[tri[:, 1]], xyz[tri[:, 2]]
    vol = np.einsum("ij,ij->i", a - xyz.mean(0), np.cross(b - xyz.mean(0), c - xyz.mean(0))).sum()
    return 1.0 if vol >= 0 else -1.0


def smooth_on_mesh(values, tri, iterations=5):
    """Average each vertex with its neighbours, `iterations` times (for clean iso-lines)."""
    from scipy.sparse import coo_matrix
    v = np.asarray(values, float).copy()
    if iterations <= 0:
        return v
    n = len(v)
    e = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    e = np.vstack([e, e[:, ::-1]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A.data[:] = 1.0                                  # duplicate edges count once
    deg = np.asarray(A.sum(1)).ravel()
    bad = ~np.isfinite(v)
    v[bad] = np.nanmean(v)
    for _ in range(iterations):
        v = (v + A @ v) / (1 + deg)
    v[bad] = np.nan
    return v


def _contour_segments(xyz, tri, s, level):
    """Segments (n, 2, 3) where the vertex field s crosses level, and their face index."""
    f = s[tri] - level
    pos = f > 0
    cnt = pos.sum(1)
    faces = np.where((cnt == 1) | (cnt == 2))[0]
    segs, owner = [], []
    for fi in faces:                                 # few thousand faces at most
        pts = []
        for e0, e1 in ((0, 1), (1, 2), (2, 0)):
            a, b = f[fi, e0], f[fi, e1]
            if (a > 0) != (b > 0):
                t = a / (a - b)
                pa, pb = xyz[tri[fi, e0]], xyz[tri[fi, e1]]
                pts.append(pa + t * (pb - pa))
        if len(pts) == 2:
            segs.append(pts)
            owner.append(fi)
    return np.array(segs).reshape(-1, 2, 3), np.array(owner, int)


def render(ax, xyz, tri, values, cmap="RdBu_r", vmin=None, vmax=None, view=None,
           contour=None, level=None, contour_color="#E8590C", contour_width=1.2,
           contour_style="-", contour2=None, level2=None, contour2_color="#111111",
           contour2_width=0.9, line_smooth=5, nan_color="#D9D6CF", ambient=0.38, zbuf=220):
    """Draw the mesh in ax. values: per vertex (or per face if len == n_faces).
    Returns the Normalize used (for a colorbar)."""
    xyz = np.asarray(xyz, float)
    tri = np.asarray(tri, int)
    direction, up = view if view is not None else (np.array([-1.0, 0, 0]), np.array([0, 0, 1.0]))
    right, upv, d = _frame(direction, up)
    c = xyz - xyz.mean(0)
    X, Y, Z = c @ right, c @ upv, c @ d

    a, b, cc = c[tri[:, 0]], c[tri[:, 1]], c[tri[:, 2]]
    n = np.cross(b - a, cc - a) * outward_sign(xyz, tri)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    facing = n @ d > 0
    vis = np.where(facing)[0]
    depth = Z[tri[vis]].mean(1)
    order = vis[np.argsort(depth)]

    v = np.asarray(values, float)
    fv = v if len(v) == len(tri) else np.nanmean(v[tri], axis=1)
    if vmin is None or vmax is None:
        lo, hi = np.nanpercentile(fv, [2, 98])
        vmin = lo if vmin is None else vmin
        vmax = hi if vmax is None else vmax
    norm = Normalize(vmin, vmax, clip=True)
    if callable(cmap):
        cm = cmap
    else:
        try:
            import matplotlib
            cm = matplotlib.colormaps[cmap]            # matplotlib >= 3.5
        except AttributeError:
            import matplotlib.pyplot as plt
            cm = plt.get_cmap(cmap)
    rgba = cm(norm(np.nan_to_num(fv, nan=vmin)))
    rgba[~np.isfinite(fv)] = to_rgba_array(nan_color)[0]
    light = 0.85 * d + 0.35 * upv + 0.2 * right
    light /= np.linalg.norm(light)
    shade = ambient + (1 - ambient) * np.clip(n @ light, 0, 1)
    rgb = rgba[:, :3] * shade[:, None]

    P = np.column_stack([X, Y])
    polys = P[tri[order]]
    pc = PolyCollection(polys, facecolors=rgb[order], edgecolors=rgb[order], linewidths=0.25,
                        antialiaseds=False)
    ax.add_collection(pc)

    for field, lev, col, sty, lw in ((contour, level, contour_color, contour_style, contour_width),
                                     (contour2, level2, contour2_color, "-", contour2_width)):
        if field is None or lev is None:
            continue
        segs, owner = _contour_segments(c, tri, smooth_on_mesh(field, tri, line_smooth), lev)
        if not len(segs):
            continue
        # keep segments of faces that are in front (coarse depth buffer on face centroids)
        keep = facing[owner]
        cen = c[tri[owner]].mean(1)
        span = max(np.ptp(X), np.ptp(Y)) or 1.0
        ix = ((X[tri[vis]].mean(1) - X.min()) / span * (zbuf - 1)).astype(int)
        iy = ((Y[tri[vis]].mean(1) - Y.min()) / span * (zbuf - 1)).astype(int)
        zb = np.full((zbuf, zbuf), -np.inf)
        np.maximum.at(zb, (ix, iy), depth)
        ox = ((cen @ right - X.min()) / span * (zbuf - 1)).astype(int).clip(0, zbuf - 1)
        oy = ((cen @ upv - Y.min()) / span * (zbuf - 1)).astype(int).clip(0, zbuf - 1)
        tol = 0.04 * np.ptp(Z)
        keep &= (cen @ d) >= zb[ox, oy] - tol
        s2 = np.stack([segs[keep] @ right, segs[keep] @ upv], axis=-1)
        ax.add_collection(LineCollection(s2, colors=col, linewidths=lw,
                                         linestyles=sty, capstyle="round"))

    pad = 0.03 * max(np.ptp(X), np.ptp(Y))
    ax.set_xlim(X.min() - pad, X.max() + pad)
    ax.set_ylim(Y.min() - pad, Y.max() + pad)
    ax.set_aspect("equal")
    ax.axis("off")
    return norm
