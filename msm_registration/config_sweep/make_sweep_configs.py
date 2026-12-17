#!/usr/bin/env python3
"""
make_sweep_configs.py - write the MSM configuration files compared by the sweep.

Configurations (13 by default, plus one binary control):

  orig_sx<f>            the group's config.conf (MSM's default sulc schedule, Robinson et
                        al. 2014, with an extra coarse affine level), with sigma_in and
                        sigma_ref of the NON-RIGID levels multiplied by f
  baboon_sx<f>          msm_baboon_pairwise.conf (our adaptation: same smoothing on both
                        brains, lambda raised to 0.2/0.3/0.4), same sigma factors
                        f = 0.5, 1, 1.5, 2, 3 (f = 1 is the file as it is)
  robinson18_pair_long  Robinson et al. 2018, config sMSM_PAIR_longitudinal_alignment
                        (pairwise regulariser, lambda 0.4), shipped with MSM
  robinson18_aMSM_long  Robinson et al. 2018, config aMSM_STR_longitudinal_alignment
                        (strain regulariser computed on the anatomical surfaces,
                        lambda 0.025), the method used for longitudinal preterm and fetal
                        data by Garcia et al. 2018 and da Silva et al. 2025
  proposed_aMSM_baboon  proposed for weekly fetal baboon sessions: anatomical strain
                        regulariser with bulk = 10 x shear (Garcia et al. 2018; da Silva
                        et al. 2025), lambda 0.05, smoothing ~1/3 of the control-point
                        spacing (8, 4, 2)

The affine levels are never changed by the sigma factor, so every variant starts
from the same initial alignment. The two published configs have no affine level
(their data were pre-aligned); ours are not, so the two affine levels of
msm_baboon_pairwise.conf are put in front of them, and of the proposed config.

--lambda-scan adds the proposed config with lambda x 0.25, 0.5, 2 and 4.

Which MSM binary runs each config (manifest column 'binary'):
  hocr     needs an MSM built with HOCR (strain regularisers: --dopt=HOCR, --regoption)
  default  the HOCR build when one is available, so every config runs on the same
           binary; otherwise FSL's msm
  fsl      always FSL's msm: baboon_sx1_fslmsm, a copy of baboon_sx1 that shows whether
           the binary alone changes the result (run only when the HOCR build is used)

No comment lines are written into the .conf files (MSM reads options only); what
each file is, and where it comes from, is in configs/manifest.tsv.

Usage:
    python make_sweep_configs.py --orig ../config.conf --baboon ../msm_baboon_pairwise.conf
    python make_sweep_configs.py --out configs --sigma-factors 0.5 1 1.5 2 3 --lambda-scan
"""
import argparse
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.dirname(HERE)

# Copies of the two base files, used only if the files themselves are not found.
FALLBACK = {
    "orig": """--lambda=0,0,0.1,0.2,0.3
--opt=AFFINE,AFFINE,DISCRETE,DISCRETE,DISCRETE
--it=50,50,3,3,3
--sigma_in=20,2,2,3,2
--sigma_ref=20,2,2,1.5,1
--datagrid=4,4,4,5,6
--CPgrid=0,0,2,3,4
--SGgrid=0,0,4,5,6
""",
    "baboon": """--lambda=0,0,0.2,0.3,0.4
--opt=AFFINE,AFFINE,DISCRETE,DISCRETE,DISCRETE
--it=50,50,3,3,3
--sigma_in=20,3,3,2,2
--sigma_ref=20,3,3,2,2
--datagrid=4,4,4,5,6
--CPgrid=0,0,2,3,4
--SGgrid=0,0,4,5,6
""",
}

# MSM_HOCR repository, config/NeuroImage2017_configs (Robinson et al. 2018), verbatim.
ROBINSON18_PAIR_LONG = """--simval=2,2,2
--sigma_in=6,4,2
--sigma_ref=6,4,2
--lambda=0.4,0.4,0.4
--it=40,40,40
--opt=DISCRETE,DISCRETE,DISCRETE
--CPgrid=2,3,4
--SGgrid=4,5,6
--datagrid=4,5,6
--rescaleL
--VN
"""
ROBINSON18_AMSM_LONG = """--simval=2,2,2
--sigma_in=6,4,2
--sigma_ref=6,4,2
--lambda=0.025,0.025,0.025
--it=40,40,40
--opt=DISCRETE,DISCRETE,DISCRETE
--CPgrid=2,3,4
--SGgrid=4,5,6
--datagrid=4,5,6
--anatgrid=4,5,6
--regoption=5
--regexp=2
--dopt=HOCR
--VN
--rescaleL
--triclique
--k_exponent=2
--bulkmod=1.6
--shearmod=0.4
"""
# Proposed: affine levels of msm_baboon_pairwise.conf + anatomical strain (see docstring).
PROPOSED = """--simval=2,2,2,2,2
--opt=AFFINE,AFFINE,DISCRETE,DISCRETE,DISCRETE
--it=50,50,40,40,40
--sigma_in=20,3,8,4,2
--sigma_ref=20,3,8,4,2
--lambda=0,0,0.05,0.05,0.05
--datagrid=4,4,4,5,6
--CPgrid=0,0,2,3,4
--SGgrid=0,0,4,5,6
--anatgrid=4,4,4,5,6
--regoption=5
--regexp=2
--dopt=HOCR
--VN
--rescaleL
--triclique
--k_exponent=2
--bulkmod=4.0
--shearmod=0.4
"""

CITE = {
    "robinson2014": "Robinson EC, Jbabdi S, Glasser MF, et al. MSM: a new flexible framework "
                    "for Multimodal Surface Matching. NeuroImage 100:414-426, 2014. "
                    "doi:10.1016/j.neuroimage.2014.05.069",
    "robinson2018": "Robinson EC, Garcia K, Glasser MF, et al. Multimodal surface matching with "
                    "higher-order smoothness constraints. NeuroImage 167:453-465, 2018. "
                    "doi:10.1016/j.neuroimage.2017.10.037 (configs: github.com/ecr05/MSM_HOCR, "
                    "config/NeuroImage2017_configs)",
    "garcia2018": "Garcia KE, Robinson EC, Alexopoulos D, et al. Dynamic patterns of cortical "
                  "expansion during folding of the preterm human brain. PNAS 115(12):3156-3161, "
                  "2018. doi:10.1073/pnas.1715451115",
    "dasilva2025": "da Silva M, Liang K, Garcia KE, Cardoso MJ, Robinson EC. Differential "
                   "patterns of cortical expansion in fetal and preterm brain development. "
                   "bioRxiv 2025.05.19.653958",
}


# --------------------------------------------------------------------------- #
# config parsing / writing
# --------------------------------------------------------------------------- #
def parse(text):
    """Ordered list of (key, value or None). Values stay strings."""
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            out.append((k.strip(), v.strip()))
        else:
            out.append((line, None))
    return out


def get(cfg, key):
    for k, v in cfg:
        if k == key:
            return v
    return None


def put(cfg, key, value):
    for i, (k, _) in enumerate(cfg):
        if k == key:
            cfg[i] = (key, value)
            return cfg
    cfg.append((key, value))
    return cfg


def render(cfg):
    return "\n".join(k if v is None else f"{k}={v}" for k, v in cfg) + "\n"


def num(x):
    """Compact number: 3.0 -> '3', 1.25 -> '1.25'."""
    s = f"{x:.4f}".rstrip("0").rstrip(".")
    return s if s else "0"


def levels(cfg):
    return [s.strip().upper() for s in get(cfg, "--opt").split(",")]


def check(cfg, name):
    """Every per-level option must have one value per level (MSM needs it)."""
    n = len(levels(cfg))
    for k, v in cfg:
        if v is not None and k in ("--lambda", "--it", "--sigma_in", "--sigma_ref", "--datagrid",
                                   "--CPgrid", "--SGgrid", "--anatgrid", "--simval"):
            if len(v.split(",")) != n:
                sys.exit(f"{name}: {k} has {len(v.split(','))} values for {n} levels")


def scale_sigma(cfg, f):
    """sigma_in / sigma_ref x f on DISCRETE levels only (affine levels untouched)."""
    cfg = list(cfg)
    lv = levels(cfg)
    for key in ("--sigma_in", "--sigma_ref"):
        v = get(cfg, key)
        if v is None:
            continue
        vals = [float(s) for s in v.split(",")]
        vals = [x * f if lv[i] == "DISCRETE" else x for i, x in enumerate(vals)]
        put(cfg, key, ",".join(num(x) for x in vals))
    return cfg


def scale_lambda(cfg, f):
    cfg = list(cfg)
    vals = [float(s) for s in get(cfg, "--lambda").split(",")]
    put(cfg, "--lambda", ",".join(num(x * f) for x in vals))
    return cfg


def prepend_affine(cfg, affine_from):
    """Put the affine levels of `affine_from` in front of a config without affine levels."""
    lv_src = levels(affine_from)
    n_aff = sum(1 for s in lv_src if s == "AFFINE")
    if any(s == "AFFINE" for s in levels(cfg)) or n_aff == 0:
        return list(cfg)
    defaults = {"--simval": "2", "--anatgrid": "4", "--CPgrid": "0", "--SGgrid": "0",
                "--lambda": "0"}
    out = []
    for k, v in cfg:
        if v is None or k not in ("--opt", "--lambda", "--it", "--sigma_in", "--sigma_ref",
                                  "--datagrid", "--CPgrid", "--SGgrid", "--anatgrid", "--simval"):
            out.append((k, v))
            continue
        src = get(affine_from, k)
        if src is not None:
            head = src.split(",")[:n_aff]
        elif k == "--sigma_ref" and get(affine_from, "--sigma_in") is not None:
            head = get(affine_from, "--sigma_in").split(",")[:n_aff]
        else:
            head = [defaults.get(k, "0")] * n_aff
        out.append((k, ",".join(head + v.split(","))))
    return out


def nonrigid(cfg, key):
    lv = levels(cfg)
    v = get(cfg, key)
    if v is None:
        return ""
    return ",".join(x for i, x in enumerate(v.split(",")) if lv[i] == "DISCRETE")


def regulariser(cfg):
    r = get(cfg, "--regoption") or "1"
    name = {"1": "pairwise (rotation differences)", "2": "tri-clique angles (sphere)",
            "3": "strain on the sphere", "4": "tri-clique angles (anatomy)",
            "5": "strain on the anatomical surface"}.get(r, r)
    if r in ("3", "5"):
        name += f", bulk {get(cfg, '--bulkmod') or '1.6'}, shear {get(cfg, '--shearmod') or '0.4'}"
    return name


# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--orig", default=os.path.join(CODE_DIR, "config.conf"),
                   help="the group's configuration (default ../config.conf)")
    p.add_argument("--baboon", default=os.path.join(CODE_DIR, "msm_baboon_pairwise.conf"),
                   help="our baboon adaptation (default ../msm_baboon_pairwise.conf)")
    p.add_argument("--out", default=os.path.join(HERE, "configs"))
    p.add_argument("--sigma-factors", nargs="+", type=float, default=[0.5, 1, 1.5, 2, 3])
    p.add_argument("--lambda-scan", action="store_true",
                   help="also write the proposed config with lambda x 0.25, 0.5, 2, 4")
    p.add_argument("--lambda-factors", nargs="+", type=float, default=[0.25, 0.5, 2, 4])
    args = p.parse_args()

    base = {}
    for key, path in (("orig", args.orig), ("baboon", args.baboon)):
        if os.path.isfile(path):
            base[key] = parse(open(path).read())
            print(f"  {key:7s} <- {path}")
        else:
            base[key] = parse(FALLBACK[key])
            print(f"  {key:7s} <- built-in copy ({path} not found)")
    affine = base["baboon"]

    configs = []          # (name, cfg, family, sigma factor, lambda factor, source, cite)
    for fam, src, cite in (("orig", "group config.conf (MSM default sulc schedule + affine level)",
                            "robinson2014"),
                           ("baboon", "msm_baboon_pairwise.conf (this project)", "robinson2014")):
        for f in args.sigma_factors:
            configs.append((f"{fam}_sx{num(f)}", scale_sigma(base[fam], f), fam, f, 1.0, src, cite))
    configs.append(("robinson18_pair_long", prepend_affine(parse(ROBINSON18_PAIR_LONG), affine),
                    "published", 1.0, 1.0,
                    "MSM_HOCR config/NeuroImage2017_configs/sMSM_PAIR_longitudinal_alignment "
                    "(+ affine levels of msm_baboon_pairwise.conf)", "robinson2018"))
    configs.append(("robinson18_aMSM_long", prepend_affine(parse(ROBINSON18_AMSM_LONG), affine),
                    "published", 1.0, 1.0,
                    "MSM_HOCR config/NeuroImage2017_configs/aMSM_STR_longitudinal_alignment "
                    "(+ affine levels of msm_baboon_pairwise.conf)",
                    "robinson2018; garcia2018; dasilva2025"))
    configs.append(("baboon_sx1_fslmsm", scale_sigma(base["baboon"], 1.0), "control", 1.0, 1.0,
                    "msm_baboon_pairwise.conf run with FSL's msm (binary control)",
                    "robinson2014"))
    proposed = parse(PROPOSED)
    configs.append(("proposed_aMSM_baboon", proposed, "proposed", 1.0, 1.0,
                    "this sweep (anatomical strain, bulk = 10 x shear, lambda 0.05, sigma 8,4,2)",
                    "robinson2018; garcia2018; dasilva2025"))
    if args.lambda_scan:
        for f in args.lambda_factors:
            if abs(f - 1) < 1e-9:
                continue
            configs.append((f"proposed_aMSM_baboon_lx{num(f)}", scale_lambda(proposed, f),
                            "proposed_lambda", 1.0, f, f"proposed config, lambda x {num(f)}",
                            "robinson2018; garcia2018; dasilva2025"))

    os.makedirs(args.out, exist_ok=True)
    rows = []
    for name, cfg, fam, sf, lf, src, cite in configs:
        check(cfg, name)
        path = os.path.join(args.out, f"{name}.conf")
        with open(path, "w") as fh:
            fh.write(render(cfg))
        rows.append({
            "config": name, "family": fam, "sigma_factor": num(sf), "lambda_factor": num(lf),
            "regulariser": regulariser(cfg),
            "lambda_nonrigid": nonrigid(cfg, "--lambda"),
            "sigma_in_nonrigid": nonrigid(cfg, "--sigma_in"),
            "sigma_ref_nonrigid": nonrigid(cfg, "--sigma_ref") or nonrigid(cfg, "--sigma_in"),
            "CPgrid_nonrigid": nonrigid(cfg, "--CPgrid"),
            "iterations_nonrigid": nonrigid(cfg, "--it"),
            "needs_hocr": "yes" if (get(cfg, "--dopt") or "").upper() == "HOCR" else "no",
            "binary": ("hocr" if (get(cfg, "--dopt") or "").upper() == "HOCR"
                       else "fsl" if fam == "control" else "default"),
            "source": src,
            "citation": " | ".join(CITE[c.strip()] for c in cite.split(";")),
            "file": os.path.basename(path),
        })
    with open(os.path.join(args.out, "manifest.tsv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    print(f"\n{len(rows)} configs in {args.out}  (binary: hocr = needs the HOCR build, "
          "fsl = FSL's msm, default = HOCR build if available):")
    print(f"  {'config':30s} {'regulariser':45s} {'lambda':18s} sigma_in / sigma_ref")
    for r in rows:
        print(f"  {r['config']:30s} {r['regulariser'][:45]:45s} {r['lambda_nonrigid']:18s} "
              f"{r['sigma_in_nonrigid']} / {r['sigma_ref_nonrigid']:12s}  {r['binary']}")


if __name__ == "__main__":
    main()
