"""
spangy_determinance.py — locally DETERMINANT band of SPANGY
(Germanaud et al., NeuroImage 63 (2012) 1257–1272, Appendix C, formulas C.2–C.4).

Dominant band (slam.spangy.local_dominance_map): NON-cumulative synthesis.
Determinant band (this module): CUMULATIVE synthesis.

Procedure, as in the paper
--------------------------
1. Add the bands one by one, from band 1: cum_k = f_1 + ... + f_k, where f_b is
   the curvature carried by band b alone (one column of slam's frecomposed).
2. After each step the vertex is gyral if cum_k > 0, sulcal otherwise (the
   paper's CFP maps).
3. Differential maps (C.2–C.4):  SM_k = [cum_k > 0] - [cum_(k-1) > 0]
   +1 where band k turns the vertex gyral, -1 where it turns it sulcal, 0 where
   nothing changes.
4. Labels are given only for the bands of interest, from the HIGHEST down to
   `min_band`: a vertex takes the highest band k >= min_band at which it changed
   side, signed by that change (+k gyral, -k sulcal). That band determines its
   final side.
5. A vertex that does not change side in any band >= min_band is left at 0: its
   side was already set by a coarser band (< min_band) and is not attributed to
   any band of interest.

Step 5 is what the paper does (its figures label B4–B6 only; min_band = 4 is the
default here). Without it — labelling every band down to 1 — a deep or wide
sulcus or gyrus that is set by the coarse bands and never flips again comes out
as one large band-1 patch, which says nothing about the fold itself.

Bands are numbered as in slam: column i of frecomposed is band i+1 (band 0, the
mean, is not part of the synthesis, as in the paper's sums starting at i = 1).
"""
import numpy as np

DEFAULT_MIN_BAND = 4


def recompose_bands(coefficients, nlevels, group_indices, eig_vec):
    """Per-band (non-cumulative) synthesis, exactly as slam.spangy.local_dominance_map."""
    N = np.size(coefficients)
    eig_vec = np.flip(eig_vec, 1)
    frecomposed = np.zeros((eig_vec.shape[0], nlevels - 1))
    for i in range(nlevels - 1):
        levels_i = np.arange(group_indices[i + 1, 0], group_indices[i + 1, 1] + 1)
        frecomposed[:, i] = np.dot(eig_vec[:, N - levels_i - 1], coefficients[levels_i].T)
    return frecomposed


def determinant_band(frecomposed, min_band=DEFAULT_MIN_BAND, return_margin=False):
    """
    Determinant band from slam's per-band synthesis (n_vertices x n_bands, band 1 first).

    Returns signed labels: +k gyral / -k sulcal for the highest band k >= min_band at
    which the vertex changed side, 0 if no band >= min_band changed it.
    With return_margin=True also returns, for labelled vertices, the smallest
    |running total| from the deciding band onwards (how close the vertex came to
    changing side again; 0 = on a border), and 0 for unlabelled vertices.
    """
    frec = np.asarray(frecomposed, dtype=np.float64)
    n, K = frec.shape
    min_band = int(max(1, min(min_band, K)))
    cum = np.cumsum(frec, axis=1)                         # cumulative synthesis, bands 1..k
    gyral = cum > 0                                       # CFP map after each band
    prev = np.concatenate([np.zeros((n, 1), bool), gyral[:, :-1]], axis=1)
    sm = gyral.astype(np.int8) - prev.astype(np.int8)     # SM_k, k = 1..K  (C.2–C.4)

    # highest band k >= min_band with SM_k != 0
    cols = np.arange(K)
    changes = (sm != 0) & (cols[None, :] >= min_band - 1)
    has = changes.any(axis=1)
    last = K - 1 - np.argmax(changes[:, ::-1], axis=1)    # column index of that band
    label = np.zeros(n, dtype=np.int32)
    label[has] = (last[has] + 1) * sm[has, last[has]]

    if not return_margin:
        return label
    masked = np.where(cols[None, :] >= last[:, None], np.abs(cum), np.inf)
    margin = np.where(has, masked.min(axis=1), 0.0)
    return label, margin


def local_determinance_map(coefficients, f2analyse, nlevels, group_indices, eig_vec,
                           min_band=DEFAULT_MIN_BAND):
    """
    Same inputs and outputs as slam.spangy.local_dominance_map, for the determinant
    band. f2analyse is only used for its length (kept for the same signature).

    Returns
    -------
    loc_det_band : int array, signed determinant band per vertex (0 = set by a band < min_band)
    frecomposed : (n_vertices, nlevels - 1) array, per-band synthesis
    """
    frecomposed = recompose_bands(coefficients, nlevels, group_indices, eig_vec)
    if frecomposed.shape[0] != len(f2analyse):
        raise ValueError("eigenvectors and f2analyse have different numbers of vertices")
    return determinant_band(frecomposed, min_band=min_band), frecomposed