# MSM configuration sweep (BaboFet)

This folder compares MSM configurations on every session pair (each session registered
onto the next usable one, as in `run_msm_slurm.sh`), once with sulc and once with
DPF-star. Every registration is scored, and the scores are pooled into one table. It
also draws the QC figures: distortion maps, and the older session's sulc and DPF-star
carried onto the younger session.

It lives in `msm_registration/config_sweep/` and uses `../env_setup.sh` and
`../msm_tools.py` from the parent folder. Results go to
`python_files/Babofet/msm_config_sweep/`. The existing registrations in
`msm_registered/` are not touched.

## Files

| File | What it does |
|---|---|
| `make_sweep_configs.py` | writes `configs/*.conf` and `configs/manifest.tsv` (what each config is, where it comes from) |
| `configs/` | the 13 configurations plus one binary control, already generated from `config.conf` and `msm_baboon_pairwise.conf` |
| `run_config_sweep.sh` | `configs`, `get-hocr`, `check`, `list`, `submit`, `status`, `collect`, `figures` |
| `get_msm_hocr.py` | downloads the HOCR build of MSM (needed by the strain configs) into `bin/msm_hocr` |
| `sweep_metrics.py` | per-registration scores and maps (`one`), anatomy rescaling (`scale-anat`), pooled tables (`collect`) |
| `sweep_figures.py` | `summary`, `pair`, `configs`, `timeline` figures |
| `surface_render.py` | draws meshes with matplotlib (no OpenGL, works on compute nodes) |

## The configurations

| Config | Regulariser | λ (non-rigid levels) | σ in / ref (non-rigid) | Source |
|---|---|---|---|---|
| `orig_sx0.5` … `orig_sx3` | pairwise | 0.1, 0.2, 0.3 | 2,3,2 / 2,1.5,1 × f | the group's `config.conf` |
| `baboon_sx0.5` … `baboon_sx3` | pairwise | 0.2, 0.3, 0.4 | 3,2,2 / 3,2,2 × f | `msm_baboon_pairwise.conf` (current) |
| `robinson18_pair_long` | pairwise | 0.4, 0.4, 0.4 | 6,4,2 | Robinson et al. 2018, `sMSM_PAIR_longitudinal_alignment` |
| `robinson18_aMSM_long` | strain on the anatomical surface (bulk 1.6, shear 0.4) | 0.025 ×3 | 6,4,2 | Robinson et al. 2018, `aMSM_STR_longitudinal_alignment`; method of Garcia et al. 2018 and da Silva et al. 2025 |
| `proposed_aMSM_baboon` | strain on the anatomical surface (bulk 4.0 = 10 × shear 0.4) | 0.05 ×3 | 8,4,2 | this sweep |
| `baboon_sx1_fslmsm` | = `baboon_sx1`, run with FSL's msm | | | binary control (see below) |

- **Sigma factors** f = 0.5, 1, 1.5, 2, 3 (`--sigma-factors` to change). f multiplies
  `sigma_in` and `sigma_ref` on the non-rigid (DISCRETE) levels only. The affine levels
  are left alone, so every variant starts from the same initial alignment. At f = 1 the
  files are identical to the originals.
- **`config.conf` is MSM's default schedule.** MSM uses the same λ and σ when no config
  is given, as its "sulc config (as of Sept 2014)"; `config.conf` adds a coarse affine
  level in front. That schedule was written for registering a subject onto an average
  template, which is why the reference is smoothed less.
- **The two published configs** are the files the authors ship with MSM
  (github.com/ecr05/MSM_HOCR, `config/NeuroImage2017_configs`). They were used for
  within-subject longitudinal alignment of neonates (Robinson et al. 2018, Section 6.5).
  Garcia et al. 2018 (preterm, 28–38 weeks) and da Silva et al. 2025 (fetal and preterm,
  dHCP) used the anatomical strain version (aMSM) for longitudinal growth maps. The
  published files have no affine level because those data were pre-aligned. Ours are
  not, so the two affine levels of `msm_baboon_pairwise.conf` are put in front of them.
- **Proposed config**, and why:
  - Anatomical strain regulariser. It penalises how the real cortical sheet is
    deformed, not the sphere. The spherical maps of two sessions distort differently as
    folds appear, so penalising the sphere biases the result (Robinson et al. 2018).
  - Bulk modulus = 10 × shear modulus, as in Garcia et al. 2018 and da Silva et al. 2025.
    Local area change then costs more than shape change.
  - λ = 0.05, twice the published 0.025. One week between sessions leaves little real
    relative growth, so a large local area change is more likely an error than growth.
    With bulk 4.0, a 50% local area change costs λ·W² ≈ 0.1 and a doubling ≈ 1. MSM's
    correlation cost per patch is (1 − r)/2, between 0 and 1. So a 50% change is
    accepted only if it raises the local correlation by about 0.2, and a doubling never
    is.
  - σ about 1/3 of the control-point spacing at each level (8, 4, 2): each level only
    sees features it can resolve.
  - λ is the least certain choice. `LAMBDA_SCAN=1 bash run_config_sweep.sh configs`
    adds λ × 0.25, 0.5, 2 and 4. Choosing λ "at the top of the linear range" of
    correlation against λ is the rule da Silva et al. 2025 used.
- **λ only compares within one regulariser.** The pairwise penalty is a rotation
  difference scaled by the control-point spacing. The strain penalty is a strain energy
  raised to `regexp`. Compare the families through the scores, not through λ.
- **Anatomy rescaled.** In every task, session a's anatomical surface is rescaled to
  session b's total area before MSM sees it, because the strain regulariser would read
  global growth as strain. Both groups did the same. It changes nothing for the
  pairwise configs.

## MSM builds: the strain configs need HOCR

The strain regularisers (`--regoption`, `--dopt=HOCR`, `--triclique`, `--bulkmod`,
`--shearmod`) exist only in MSM builds compiled with HOCR. HOCR relies on libraries
licensed for research use only (ELC, FastPD), so it is distributed as binaries. FSL
6.0.6.2's `msm` on the cluster has no HOCR: `msm -p` does not list `--regoption`, and
a strain config stops at "unknown option". The other 11 configs and the control run
with it as they are.

- `bash run_config_sweep.sh get-hocr` downloads the HOCR build from the authors' GitHub
  release `v3.0FSL` ("FSL 6 compatible MSM"; the CentOS-like or Ubuntu file, chosen
  from `/etc/os-release`) into `bin/msm_hocr`. It then checks its libraries (`ldd`) and
  that `-p` lists `--regoption`. If the cluster has no internet, download
  `https://github.com/ecr05/MSM_HOCR/releases/download/v3.0FSL/msm_ubuntu_v3` (or the
  CentOS file from the releases page) elsewhere, copy it to `bin/msm_hocr` and
  `chmod 755` it. `MSM_HOCR_BIN=/path/to/msm` points to another copy.
- **With an HOCR build** (or an FSL module whose `msm -p` lists `--regoption`), every
  config runs on that one binary, so differences between configs are not mixed with a
  change of binary. `baboon_sx1_fslmsm` runs `baboon_sx1` on FSL's `msm`. Its paired
  difference from `baboon_sx1` shows what the binary alone changes, and how far the
  sweep's results carry over to the production runs made with FSL's `msm`.
- **Without one**, `list` leaves out the two strain configs and the control, and says so.
- The `msm_binary` column of the tables records which binary registered each pair.

## Running it

```bash
cd /envau/work/meca/users/dienye.h/BaboFet/msm_registration/config_sweep
bash run_config_sweep.sh configs      # (configs/ is already there; rerun after editing a base file)
bash run_config_sweep.sh get-hocr     # HOCR build of MSM into bin/ (for the strain configs)
bash run_config_sweep.sh check        # MSM builds, MSM tools, python packages
bash run_config_sweep.sh list         # 13 configs x 2 textures x pairs
bash run_config_sweep.sh submit       # SLURM arrays (resubmit = only tasks without a result)
bash run_config_sweep.sh status       # done / failed / pending per config and texture
bash run_config_sweep.sh collect      # tables in msm_config_sweep/results/
EXAMPLE="sub-Bibi L ses-05 ses-06" bash run_config_sweep.sh figures
```

Settings (export before running): `SUBJECTS="sub-Bibi sub-Borgne"`, `CONFIGS="baboon_sx1
proposed_aMSM_baboon"`, `TEXTURES=sulc`, `DIRECTIONS=both`, `LAMBDA_SCAN=1`,
`MAX_RUNNING=80`, `TIME=12:00:00`, `MEM=8G`, `ARRAY_MAX=1000`, `REDO=1`,
`KEEP_MSM_EXTRA=1`.

- **Size:** with the 74 pairs of the first run, 14 configs × 2 textures × 74 =
  2,072 registrations (1,628 without an HOCR build). The pairwise configs (3 iterations per level) are fast. The
  strain configs (HOCR, 40 iterations per level) are the slow ones. To see run times
  before committing, run a pilot first: `SUBJECTS=sub-Bibi bash run_config_sweep.sh list`,
  then `submit`.
- **`check`** reads `msm --printoptions` for FSL's `msm` and for the HOCR build, and
  says which binary each config will use.
- **`DIRECTIONS=both`** also registers each older session onto the younger one, which
  doubles the jobs. `collect` then measures inverse consistency: going a → b → a should
  return each vertex to where it started. It is reported in mm on the cortex.
- **Arrays** are split into chunks of `ARRAY_MAX` tasks, because many clusters cap
  array size at 1,000 (`scontrol show config | grep MaxArraySize`).

## What is measured (one row per registration in `results/sweep_metrics.csv`)

Alignment is measured by carrying session a's maps onto session b's mesh (MSM
`msmresamplemetric`) and comparing them with b's own maps.

| Column | Meaning | Better |
|---|---|---|
| `corr_tex_before/after` | r of the texture that drove the registration | higher, but it rewards over-fitting |
| `corr_curv_before/after` | r of mean curvature, which no registration uses | higher; **the fair alignment score** |
| `corr_other_after` | r of the other depth texture (DPF-star for sulc runs, sulc for DPF-star runs) | higher |
| `dice_curv_after`, `dice_tex_after` | mean Dice of the two sign classes (labels moved by nearest vertex) | higher |
| `areal_mean_abs`, `areal_p95`, `areal_p99`, `areal_max` | \|log2 J\| of the registration on the sphere, J = λ1·λ2 | lower |
| `areal_frac_gt1` | share of the cortex whose area is doubled or halved | lower |
| `shape_mean`, `shape_p95`, `shape_max` | log2 R, R = λ1/λ2 (anisotropy) | lower |
| `folded_triangles` | triangles whose orientation flips on the sphere | 0 |
| `expansion_sd`, `expansion_p95_abs`, `expansion_roughness` | relative growth map: area of b mapped onto a over area of a, global growth removed; roughness = mean difference between neighbouring vertices | lower roughness |
| `global_area_ratio` | total area b / a | (growth) |
| `ice_mean_mm`, `ice_p95_mm` | inverse consistency (with `DIRECTIONS=both`) | lower |
| `runtime_s`, `runtime_min` | MSM run time | lower |

Statistics are weighted by cortical area (area of a's anatomical mesh around each
vertex), so dense and sparse meshes count the same. λ1 ≥ λ2 are the principal
stretches of each triangle (Robinson et al. 2018). A real growth map is smooth (Garcia
et al. 2018), so a speckled expansion map points to a noisy registration, not to
biology.

`results/sweep_summary.csv` and `results/sweep_summary.md` give one row per config ×
texture: median, first and third quartiles, the number of failed runs, and paired
differences against `baboon_sx1`, the config in use now (same pairs only). The
`pareto` column marks the configs that no other config beats on curvature r, areal p95
and expansion roughness at the same time. Choose among those.
`results/distortion_histograms.npz` holds the pooled distributions.

## Figures (`results/figures/`)

| Figure | What it shows |
|---|---|
| `1_alignment_vs_distortion.png` | curvature r (and driving-texture r) against areal p95, one point per config; sigma series connected; ring = Pareto |
| `2_scores_per_config.png` | every score per config, one dot per registration, bar = median, sulc vs DPF-star |
| `3_distortion_tails.png` | share of the cortex beyond each amount of areal, shape and expansion distortion (log scale) |
| `pairs/<pair>_<config>_<texture>.png` | one registration: sulc and DPF-star of the younger session with the **older session's deepest sulci as orange lines**, the older maps carried onto the younger surface (black lines: the younger's deepest sulci), areal and shape distortion, relative expansion, histograms and scores |
| `pairs/<pair>_all_configs_<texture>_<view>.png` | the same pair, every config in rows |
| `timelines/<sub>_hemi-<H>_<config>_<texture>_<feature>.png` | the **oldest session's deepest sulci carried back through the chain onto every younger session** |

```bash
P=sweep_figures.py; R=/envau/work/meca/users/dienye.h/python_files/Babofet/msm_config_sweep
$PYTHON $P pair     --root $R --config proposed_aMSM_baboon --texture dpfstar \
                    --subject sub-Bibi --hemi L --ses-in ses-05 --ses-ref ses-06
$PYTHON $P configs  --root $R --subject sub-Bibi --hemi L --ses-in ses-05 --ses-ref ses-06 --view medial
$PYTHON $P timeline --root $R --config proposed_aMSM_baboon --texture dpfstar --subject sub-Bibi --hemi L
```

- **Surface and lines:** the maps are drawn on the younger session's inflated surface
  (`--surface anat` for the white-matter mesh). Depth maps are z-scores with sulci
  positive, and DPF-star's sign is matched to sulc. Lines are drawn at the 75th
  percentile, i.e. the deepest quarter (`--deep-pct`).
- **Views** assume RAS-like coordinates, with the lateral side of the left hemisphere
  toward −x. If the meshes are oriented differently, pass `--lateral-axis` (e.g. `+y`).
- **`timeline`** chains the registrations with MSM's `msmresamplemetric`, so it needs
  `env_setup.sh` loaded. The other figures only read files.

## Reading the results

1. **Choose on held-out scores.** The texture that drove a registration always looks
   better when the registration is weaker, so judge on curvature r, Dice and the
   distortion and expansion scores.
2. **Plot alignment against distortion.** The useful configs sit on the upper-left
   edge of figure 1. A config with slightly higher r but twice the distortion is
   chasing noise or folds that do not exist yet.
3. **Look at the pictures.**
   - In the pair figures, each orange line should sit on a shallow dip of the younger
     brain (the precursor of that sulcus) or on smooth cortex where the sulcus has not
     formed yet. It should never cut across a younger sulcus.
   - Distortion should be smooth and moderate, with no hot spots at the poles or along
     the medial wall.
   - The timeline shows the whole chain at once. A sulcus that drifts from session to
     session points to a weak link.
4. **Pairs that skip a session** have larger real changes. Compare them separately
   (`skips_session` column).

## References

- Robinson EC, Jbabdi S, Glasser MF, et al. MSM: a new flexible framework for Multimodal
  Surface Matching. NeuroImage 100:414–426, 2014.
- Robinson EC, Garcia K, Glasser MF, et al. Multimodal surface matching with higher-order
  smoothness constraints. NeuroImage 167:453–465, 2018. doi:10.1016/j.neuroimage.2017.10.037
- Garcia KE, Robinson EC, Alexopoulos D, et al. Dynamic patterns of cortical expansion
  during folding of the preterm human brain. PNAS 115(12):3156–3161, 2018.
  doi:10.1073/pnas.1715451115
- da Silva M, Liang K, Garcia KE, Cardoso MJ, Robinson EC. Differential patterns of
  cortical expansion in fetal and preterm brain development. bioRxiv 2025.05.19.653958.
