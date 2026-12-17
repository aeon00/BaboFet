# BaboFet — MSM registration and SPANGY on registered meshes

Longitudinal surface registration of the BaboFet baboon fetal white-matter meshes with
MSM, followed by SPANGY on meshes that share one vertex numbering per animal and
hemisphere, and a timelapse viewer for the SPANGY dominant bands.

- **Code:** `/envau/work/meca/users/dienye.h/BaboFet/msm_registration/` (this folder)
- **Input meshes (read only):** `/envau/work/meca/users/dienye.h/Pymesh/mesh/sub-<NAME>/ses-<NN>/anat/sub-<NAME>_ses-<NN>_manualseg_extract_surf_hemi_<left|right>_wm.gii`
- **All outputs:** `/envau/work/meca/users/dienye.h/python_files/Babofet/`

The original meshes are never modified. Every step writes new files.

---

## Contents

1. [Overview](#overview)
2. [Environment](#environment)
3. [Step 1: prepare MSM inputs](#step-1--prepare-msm-inputs)
4. [Step 2: QC and repairs](#step-2--qc-and-repairs)
5. [Step 3: MSM registration](#step-3--msm-registration-session-to-next-session)
   - [Configuration sweep](#configuration-sweep-config_sweep)
6. [Step 4: chain to one reference session](#step-4--chain-to-one-reference-session-per-animal)
7. [Step 5: SPANGY](#step-5--spangy)
8. [Step 6: timelapse viewer](#step-6--timelapse-viewer)
9. [Output folders](#output-folders)
10. [File reference](#file-reference)
11. [Key concepts](#key-concepts)
12. [Known issues and open points](#known-issues-and-open-points)
13. [Troubleshooting](#troubleshooting)

---

## Overview

```
Pymesh meshes ──prep──▶ sphere + sulc + DPF-star ──QC──▶ MSM (session → next session)
                                                              │  "links": *.sphere.reg.surf.gii
                                                          chaining
                                                              ▼
                                   every session positioned on its animal's reference session
                                                              │
                         ┌────────────────────────────────────┴───────────────────────────┐
                 resample textures                                              resample surfaces
          (SPANGY on original meshes,                                   (surfaces on reference mesh,
           maps moved onto reference)                                      then SPANGY on them)
                         └────────────────────────────────────┬───────────────────────────┘
                                                              ▼
                                       vertex-wise maps per animal / hemisphere + timelapse
```

The reference session is each animal's **latest** session, the oldest gestational age and
the most folded brain (e.g. Aziza L → ses-07, Bibi → ses-10). Use `REF=first` in the
chaining step for the earliest session instead.

### Quick start (full run)

```bash
cd /envau/work/meca/users/dienye.h/BaboFet/msm_registration

# 1. prepare spheres, sulc, DPF-star (one SLURM task per surface)
bash run_prep_msm_slurm.sh check
bash run_prep_msm_slurm.sh list
bash run_prep_msm_slurm.sh submit

# 2. QC, repair folded spheres
bash rerun_qc.sh
bash fix_failed_spheres.sh <prefix> [<prefix> ...]

# 3. register each session to the next (sulc and DPF-star)
bash run_msm_slurm.sh check
TEXTURE=both bash run_msm_slurm.sh list
TEXTURE=both bash run_msm_slurm.sh submit
TEXTURE=both bash run_msm_slurm.sh summary

# 4. chain to the reference session
bash chain_to_reference.sh                       # sulc
TEXTURE=dpfstar bash chain_to_reference.sh       # DPF-star

# 5. surfaces on the reference mesh, then SPANGY on them
export NEED_FREESURFER=0; source env_setup.sh
$PYTHON resample_to_ref.py                       # sulc
$PYTHON resample_to_ref.py --texture dpfstar     # DPF-star
sbatch --export=ALL,SPANGY_ARGS=--onref run_spangy_pymesh.sh
sbatch --export=ALL,SPANGY_ARGS="--onref --reg-texture dpfstar" run_spangy_pymesh.sh

# 6. timelapse (build on the cluster, view locally)
$PYTHON build_spangy_timelapse.py --onref
python view_spangy_timelapse.py <file>.npz       # on your own machine
```

---

## Environment

All cluster jobs source **`env_setup.sh`**. It does, in this order (the order that works
on the INT cluster):

1. `module purge`, `module load all`, then `FSL/6.0.6.2` (for `msm` and its helper tools `msmapplywarp` and `msmresamplemetric`, called `msmresample` in this FSL build). Workbench is no longer loaded. `estimate_metric_distortion` is not in the cluster's FSL 6.0.6.2; `msm_tools.py` then computes the same areal distortion from vertex areas.
2. FreeSurfer (`freesurfer/7.4.1` by default, override with `FS_MODULE`), only when
   `NEED_FREESURFER=1`, which is the default.
3. FSL setup (`fsl.sh`), **before** conda. FSL ships its own `python3`, which would
   otherwise hide the conda one.
4. `source ~/.bashrc`, `conda activate babofet` (override with `CONDA_ENV`).
5. Exports `PYTHON=$CONDA_PREFIX/bin/python`. Every Python step runs with `$PYTHON`.
6. Finds the FreeSurfer licence (`FS_LICENSE`, auto-detected in `$FREESURFER_HOME`).
7. Checks every required tool and that `nibabel` and `slam` import; fails with a clear
   message otherwise.

| Variable | Default | Meaning |
|---|---|---|
| `NEED_FREESURFER` | `1` | load FreeSurfer and check the `mris_*` tools (only the prep step needs it) |
| `NEED_MSM` | `0` | check that `msm` is on PATH |
| `FS_MODULE` | `freesurfer/7.4.1` (set in `run_prep_msm_slurm.sh`) | FreeSurfer module name |
| `FS_LICENSE` | auto | FreeSurfer licence file |
| `CONDA_ENV` | `babofet` | conda env with slam + nibabel |

Check the environment on the login node before submitting anything:

```bash
bash run_prep_msm_slurm.sh check      # prep: FreeSurfer, MSM tools, python + slam dpf_star
bash run_msm_slurm.sh check           # registration: msm, MSM tools, python
$PYTHON msm_tools.py check            # the MSM tools the pipeline now uses instead of Workbench
```

**Tools used (December 2026 update).** FreeSurfer makes the inflated surface and the
sphere; slam computes every curvature and the DPF-star (`slam.sulcal_depth.dpf_star`, no
other implementation); MSM registers (`msm`) and does every resampling, chaining and
distortion map (`msmapplywarp`, `msmresamplemetric`, `estimate_metric_distortion`, wrapped
in `msm_tools.py`). The few file operations MSM does not do (sphere centre and radius,
GIFTI structure tags, sign flip) are done with nibabel + numpy in `msm_tools.py`.
Workbench is no longer loaded (`env_setup.sh`) or called by: `prep_msm_surface.sh`,
`run_msm_slurm.sh` (registration QC), `chain_to_reference.sh`, `resample_to_ref.py`,
`resample_spangy_bands.py`, `propagate_roi.py`, `compare_spangy_routes.py`,
`build_spangy_timelapse.py`. Not yet checked: `msm_reg_metrics.py`, `fix_failed_spheres.sh`.

For manual work in a shell: `export NEED_FREESURFER=0; source env_setup.sh`, then use `$PYTHON`.

---

## Step 1 — Prepare MSM inputs

**Scripts:** `run_prep_msm_slurm.sh` (batch), `prep_msm_surface.sh` (one surface),
`compute_dpf_star.py`, `msm_tools.py`, `qc_msm_inputs.py`

```bash
bash run_prep_msm_slurm.sh list     # builds msm_inputs/joblist.txt from the Pymesh folders
bash run_prep_msm_slurm.sh submit   # SLURM array, 1 task per surface (1 CPU, 8 GB, 4 h)
```

For each hemisphere surface, `prep_msm_surface.sh`:

1. Converts the GIFTI to FreeSurfer format, smooths it lightly (3 iterations), **inflates** it
   (this also produces **sulc**) and maps it to a **sphere** (`mris_sphere`, the slow step).
2. Converts back to GIFTI. Sulc is converted with nibabel, because `mris_convert -c`
   prepends `lh.`/`rh.` to the output name.
3. Recentres the sphere at the origin (least-squares sphere centre) with **radius 100**,
   as MSM expects (`msm_tools.py fix-sphere`).
4. Sets hemisphere and surface-type metadata (`msm_tools.py set-structure`).
5. With **slam** on the original mesh (`compute_dpf_star.py`): principal curvatures and the
   z-filtered mean curvature (`slam.curvature.curvatures_and_derivatives`, as in SPANGY) →
   `.curv.func.gii`, `.principal_curv.func.gii`; and **DPF-star** with slam's own
   `slam.sulcal_depth.dpf_star` (alpha 500, `volume_hull`; it computes slam's curvature
   itself). No fallback implementation: the script stops if slam lacks `dpf_star`.
6. Anatomy→sphere areal distortion: MSM's `estimate_metric_distortion` if installed, otherwise log2 of the ratio of normalised vertex areas, computed in `msm_tools.py`.
7. Runs QC (`qc_msm_inputs.py`).

**Why spheres:** MSM registers spheres, not folded surfaces. Every sphere has the same
shape, so it serves as a common space. The sphere is **the same mesh** as the original:
same vertices, same order, same triangles, only the coordinates differ. So every texture
computed on the original mesh is valid on the sphere.

**Outputs:** `msm_inputs/<sub>/<ses>/<sub>_<ses>_hemi-<L|R>.*`

| File | Use |
|---|---|
| `.sphere.surf.gii` | `--inmesh` / `--refmesh` for MSM |
| `.sulc.func.gii` | registration texture (FreeSurfer convention: sulci positive) |
| `.dpfstar.func.gii` (+ `.dpfstar.func.json`, which holds alpha, adaptation and scale `lc`) | alternative registration texture (opposite sign to sulc, r ≈ −0.9) |
| `.anat.surf.gii` | copy of the original mesh, `--inanat` / `--refanat` |
| `.inflated.surf.gii` | viewing only |
| `.curv.func.gii` | mean curvature (QC / evaluation) |
| `.sphere_distortion.func.gii` | areal distortion anatomy → sphere |
| `.qc.txt` | QC report |
| `fswork_<prefix>/` | FreeSurfer working files. A rerun reuses them; set `REDO_FS=1` to recompute |

Options (environment variables) for `prep_msm_surface.sh`: `SMOOTH_ITERS` (3),
`SPHERE_QUICK` (0), `SULC_HCP_SIGN` (0), `SEED` (1234), `KEEP_WORK` (1), `REDO_FS` (0),
`COMPUTE_DPFSTAR` (1), `DPF_ALPHA` (500), `DPF_ADAPTATION` (`volume_hull`).

---

## Step 2 — QC and repairs

**Scripts:** `qc_msm_inputs.py`, `rerun_qc.sh`, `fix_sphere_flips.py`, `fix_failed_spheres.sh`

```bash
bash rerun_qc.sh                 # re-check every prepared surface, PASS/FAIL summary
bash rerun_qc.sh sub-Aziza       # one animal
```

QC checks:
- the anatomy and sphere have the same vertices and triangles;
- the surface is closed and **genus 0** (Euler characteristic 2);
- the sphere is **centred with radius 100**, using a least-squares sphere fit (the
  average of vertex positions is not a reliable centre, because `mris_sphere` spreads
  vertices unevenly);
- **no folded-over triangles** on the sphere;
- no NaNs, and the correlation between sulc and DPF-star.

A folded sphere does not make MSM fail; it silently gives wrong correspondences.
**Surfaces that fail QC are excluded automatically from registration.**

**Repairing folded spheres** (surface genus 0, but a few flipped triangles):

```bash
bash fix_failed_spheres.sh sub-Aziza_ses-08_hemi-L sub-Fabienne_ses-08_hemi-L sub-Fabienne_ses-10_hemi-L
```

`fix_sphere_flips.py` moves only the vertices in and around the folded patches to the
average of their neighbours, projects them back onto the sphere, and repeats until nothing
is folded. Vertex order and textures are unchanged. The original sphere is kept as
`<prefix>.sphere_orig.surf.gii`; distortion and QC are recomputed. If a large region has
to move, rerunning `mris_sphere` with another seed is cleaner: delete `fswork_<prefix>/`,
then run with `SEED=4321`.

**Not repairable here:** surfaces that fail the genus-0 check. They have handles from
segmentation errors; fix the segmentation, re-extract the surface, rerun the prep with `REDO_FS=1`.

---

## Step 3 — MSM registration (session to next session)

**Scripts:** `run_msm_slurm.sh`, `msm_baboon_pairwise.conf` (`run_msm_example.sh` and
`msm_strain_sulc.conf` are kept as a single-pair example)

```bash
bash run_msm_slurm.sh check
TEXTURE=both bash run_msm_slurm.sh list      # pair list, skips surfaces whose QC did not pass
TEXTURE=both bash run_msm_slurm.sh submit    # 1 task per pair (1 CPU, 8 GB, 8 h)
TEXTURE=both bash run_msm_slurm.sh summary   # registration QC table
```

`TEXTURE=sulc` (default), `dpfstar` or `both` (every pair once per texture).

Each usable session is registered to the **next usable session** of the same animal and
hemisphere (ses-01 → ses-02 → …). Excluded sessions are jumped over (e.g. Aziza L
ses-05 → ses-07). Adjacent sessions look the most alike, so each step is the most
accurate possible.

**Configuration (`msm_baboon_pairwise.conf`)**, adapted from the group config:
- 2 affine levels, then 3 non-rigid levels with control-point grids at icosphere levels 2/3/4;
- **equal smoothing** on input and reference, since both are individual brains (the
  original config smoothed the reference less, as for an averaged template);
- **λ = 0, 0, 0.2, 0.3, 0.4** (raised from 0.1/0.2/0.3), because folds appear between
  sessions and weak regularisation would stretch the surface to chase them.

**Outputs:** `msm_registered/<texture>/<sub>/hemi-<H>/<sub>_hemi-<H>_ses-AA_to_ses-BB.*`

| File | What it is |
|---|---|
| `.sphere.reg.surf.gii` | **the result, the "link"**: ses-AA's sphere (ses-AA's vertices) with each vertex moved to where it corresponds on ses-BB's sphere |
| `.transformed_and_reprojected.func.gii` | MSM's own check: ses-AA texture on ses-BB's mesh |
| `.sphere.LR.reg.surf.gii`, `.logdir/` | MSM internal low-resolution output and logs |
| `.reg_distortion.func.gii` | areal distortion caused by the registration |
| `.<texture>.on_ref.before/after.func.gii` | input texture on the reference mesh before/after MSM |
| `.regqc.txt` | `corr_before`, `corr_after`, `distortion_p95`, `distortion_max` |

Pair lists: `msm_registered/pairlist_<TEXTURE>.txt`. Logs:
`msm_registered/logs/msm_reg_<TEXTURE>_<jobid>_<task>.out`. The task number is the line
number in the pair list (`cat -n pairlist_both.txt`).

**Reading `summary`:** `after` should be clearly above `before`. Low `before` values
(~0.5–0.6) are mostly orientation differences that the affine step corrects. A pair
whose distortion is far above the others deserves a look in the viewer hub.

**First results (74 pairs per texture):**
- mean `corr_after` 0.970 (sulc) / 0.956 (DPF-star);
- mean p95 distortion 0.53 / 0.60;
- pairs that skip a session have higher distortion (p95 0.79 vs 0.46).

Each registration is scored on its own texture, so this is **not** a fair comparison of
sulc vs DPF-star (see open points).

### Registration metrics (following the group's `msm_reg_stats.py`)

```bash
export NEED_FREESURFER=0; source env_setup.sh
$PYTHON msm_reg_metrics.py                         # all pairs, sulc and DPF-star
$PYTHON msm_reg_metrics.py --bands --roi-pattern "<BASE>/{sub}/rois/STS/{sub}_{ses}_hemi-{hemi}_STS.gii" --roi-name STS
python plot_msm_reg_metrics.py                     # figures + report.html
```

Per pair: sphere normalisation, then the area-weighted Jacobian (`|log2(area_reg/area_in)|`,
integral and mean), per-face area change (%), folded triangles, Pearson r of the registration
texture (MSM's `transformed_and_reprojected` vs reference, and before registration), r of mean
curvature before/after and of the texture not used, and Dice of labels moved by nearest
neighbour: sulcal/gyral from the curvature sign, optionally SPANGY bands (`--bands`) and a painted
ROI present in both sessions (`--roi-pattern`). `--save-maps` writes a per-vertex `|log2 J|` map
next to each registration. Output: `msm_registered/metrics/msm_reg_metrics.csv`; figures and
`report.html` in the same folder. Mean curvature and its sign are used by neither registration,
so they are the fair basis for comparing sulc and DPF-star.

### Configuration sweep (`config_sweep/`)

`config_sweep/` compares 13 MSM configurations on every pair, with sulc and with
DPF-star, and pools the scores into one table:
- the group's `config.conf` and `msm_baboon_pairwise.conf`, each at 5 smoothing levels
  (σ of the non-rigid levels × 0.5, 1, 1.5, 2, 3);
- the two longitudinal configs of Robinson et al. 2018 (pairwise λ 0.4; anatomical
  strain λ 0.025, the aMSM used by Garcia et al. 2018 and da Silva et al. 2025);
- a proposed anatomical-strain config for weekly fetal sessions.

Scores are held-out curvature r, Dice, areal and shape distortion, relative-expansion
roughness and, optionally, inverse consistency. The two strain configs need an HOCR build of MSM
(`bash run_config_sweep.sh get-hocr`); FSL 6.0.6.2's `msm` has no HOCR. The figures show distortion maps, and
the older session's sulc and DPF-star carried onto the younger session with its deepest
sulci drawn as lines. A timeline carries the oldest session's sulci back onto every
session. See `config_sweep/README.md`.

```bash
cd config_sweep
bash run_config_sweep.sh check && bash run_config_sweep.sh list && bash run_config_sweep.sh submit
bash run_config_sweep.sh collect && EXAMPLE="sub-Bibi L ses-05 ses-06" bash run_config_sweep.sh figures
```

---

## Step 4 — Chain to one reference session per animal

**Script:** `chain_to_reference.sh`

```bash
bash chain_to_reference.sh                   # all animals, sulc registrations
bash chain_to_reference.sh sub-Aziza         # one animal
TEXTURE=dpfstar bash chain_to_reference.sh   # DPF-star registrations
REF=first bash chain_to_reference.sh         # reference = earliest session
```

Combines the links so every session maps directly onto the reference session, using
MSM's `msmapplywarp` (no new MSM registration). One step, from session a to session b:

- **forward:** `msmapplywarp current -original sphere_a -deformed reg(a→b)`;
  the sphere is now in b's space;
- **backward** (for `REF=first`): `-original reg(a→b) -deformed sphere_a`.

Each result is put back at radius 100. Chain distortion: same distortion measure (`msm_tools.py distortion`).
Surfaces onto the reference mesh (`resample_to_ref.py`): `msmapplywarp ref_sphere -anat
chained_sphere session_anat`.

Each landing point lies inside a triangle of one sphere; the next link says where that
triangle went, and the point keeps its position within the triangle.

An animal whose links do not form one unbroken chain is skipped with a warning.

**Outputs:** `msm_chained/<texture>/<sub>/hemi-<H>/`

| File | What it is |
|---|---|
| `<sub>_hemi-<H>_ses-XX_in_ses-RR.sphere.surf.gii` | ses-XX's vertices positioned on the reference's sphere. **Used by everything after this step.** |
| `…_ses-XX_in_ses-RR.distortion.func.gii` | areal distortion of the whole chain |
| `…_ses-XX_in_ses-RR.<texture>.on_ref.func.gii` | QC: ses-XX texture on the reference mesh |
| `<sub>_hemi-<H>_chain_qc.txt` | per session: links, correlation with reference, distortion |

Early sessions correlate less with the reference, because the brain really is smoother
then. Look for sudden drops or distortion jumps at one session instead: they indicate a weak link.

**Vertex counts:** every sphere keeps its own session's vertex count. Registration and
chaining move vertices; they never add or remove them. Only resampling (Step 5) puts data
on a common vertex set.

---

## Step 5 — SPANGY

**Scripts:** `spangy_babofet_pymesh.py`, `run_spangy_pymesh.sh`, `resample_to_ref.py`

There are two routes to SPANGY results that share one vertex numbering per
animal/hemisphere:

| | Route A: resample the textures | Route B: resample the surfaces |
|---|---|---|
| SPANGY runs on | the original Pymesh meshes | each session's surface resampled onto the reference mesh |
| Interpolated | the finished band maps | the geometry, before SPANGY |
| Pros | SPANGY results exact | all outputs share one vertex numbering, nothing to resample afterwards |
| Cons | band labels can shift at band borders | fine folds slightly flattened (B5–B6), triangle quality can drop |

Both use the same registration, so the **vertex correspondence is identical**. Keep the
global band powers from route A for reporting, since they involve no interpolation.

### Route A: SPANGY on the original meshes

```bash
python spangy_babofet_pymesh.py --list                 # 90 meshes expected
sbatch run_spangy_pymesh.sh                            # 30 tasks (3 meshes each), ≤10 at once
python spangy_babofet_pymesh.py --merge                # per-subject + pooled CSVs
```

Output: `<sub>/analysis/spangy_pymesh/` (textures `spangy_dom_band_<sub>_<ses>_hemi-<H>.gii`,
mean/principal curvature, spectra plots, one results CSV per mesh in `results/per_file/`); `--merge`
writes per-subject CSVs and the pooled table `analysis_pooled/all_subjects_spangy_pymesh_results.csv`.

Columns of the results tables, one row per mesh:
- identifiers (`subject`, `session`, `hemisphere`, `participant_session`), then whole-brain
  metrics (volume, surface area, gyrification index, folding power `analyze_folding_power`, ...);
- `band_power_B0` … `band_power_B6`: SPANGY power of each band;
- `band_prop_B1` … `band_prop_B6`: each band's share of the folding power (power / sum of B1–B6;
  B0, the mean-curvature offset, is left out, as in the folding power);
- `dom_area_pct_B1` … `B6`, with `_sulcal` and `_gyral`: % of the hemisphere's surface area where
  that band is the dominant band; `det_area_pct_…`: the same for the determinant band. These are
  true surface areas, not vertex counts, so meshes of different density compare correctly.

Results written as JSON by earlier runs are still read by `--merge`, but have no proportions or
area shares; those meshes are redone on the next run anyway (they lack the new textures).

`spangy_babofet_pymesh.py` is the BaboFet SPANGY script, adapted to the Pymesh layout.
The SPANGY computation is unchanged: 4000 eigenpairs, z-filtered mean curvature,
spectrum, local dominance map. It applies the principal-inertia rotation, which keeps
vertex order, and checks that the dominance map has one value per vertex.

The older SPANGY outputs in `<sub>/analysis/spangy/` were computed on **different meshes**
and do not match the registered meshes. Don't use them with this pipeline.

### Route B: SPANGY on surfaces resampled onto the reference mesh

```bash
export NEED_FREESURFER=0; source env_setup.sh
$PYTHON resample_to_ref.py                         # sulc chain → surfaces_on_ref/sulc/
$PYTHON resample_to_ref.py --texture dpfstar       # DPF-star chain → surfaces_on_ref/dpfstar/

python spangy_babofet_pymesh.py --onref --list
sbatch --export=ALL,SPANGY_ARGS=--onref run_spangy_pymesh.sh
sbatch --export=ALL,SPANGY_ARGS="--onref --reg-texture dpfstar" run_spangy_pymesh.sh
python spangy_babofet_pymesh.py --onref --merge                       # (add --reg-texture dpfstar)
```

`resample_to_ref.py` writes `surfaces_on_ref/<texture>/<sub>/hemi-<H>/<sub>_<ses>_hemi-<H>_on_<ref>.anat.surf.gii`:
each session's **own shape** on the reference mesh's vertices and triangles. It also
writes `<sub>_hemi-<H>_resample_qc.txt`, which you should check before SPANGY:
- `area_ratio` (after/before) should be ≈ 1. A drop means folds were flattened.
- `bad_tri_%` is the share of triangles with a minimum angle < 5°, next to the original
  mesh's value. A large rise means the triangulation fits that session poorly.

SPANGY output: `<sub>/analysis/spangy_onref_<texture>/`; pooled
`analysis_pooled/all_subjects_spangy_onref_<texture>_results.csv`.

### Moving SPANGY maps to the reference mesh without interpolating labels

```bash
$PYTHON resample_spangy_bands.py                      # sulc registrations
$PYTHON resample_spangy_bands.py --texture dpfstar --roundtrip
```

`spangy_babofet_pymesh.py` now also saves `spangy_frecomposed_<label>.gii`: the filtered mean
curvature recomposed in each band (one column per band), from which slam derives the dominant
band. Meshes processed before this was added are redone automatically on the next run.

It also saves `spangy_det_band_<label>.gii`, the locally **determinant** band (Germanaud et al.
2012, Appendix C), computed by `spangy_determinance.py` from the same per-band values added up band
by band: each vertex gets the highest band, from band 4 up (as in the paper), at which it switched
between sulcal and gyral, signed by that switch (negative = sulcal). A vertex that no band from 4
up switched keeps 0: its side was set by a coarser band. (Labelling every band down to 1 turns
deep or wide folds into large band-1 patches.) `--min-band` changes the lowest band labelled.
To rewrite existing maps without rerunning SPANGY: `$PYTHON recompute_det_band.py [--min-band 3]`,
which also updates the `det_area_pct_*` columns.

`resample_spangy_bands.py` moves those per-band values and the curvature to the reference mesh
with MSM adaptive barycentric interpolation, then recomputes the dominant band there with slam's rule,
instead of resampling the band labels themselves. Output in
`spangy_on_ref/<texture>/<sub>/hemi-<H>/`: `<label>_on_<ref>.dom_band_from_bands.func.gii`,
`.frecomposed.func.gii`, `.filt_mean_curv.func.gii` and `.band_margin.func.gii` (how clearly the
winning band won; 0 = tie), plus the determinant band recomputed the same way,
`.det_band_from_bands.func.gii`, with `.det_band_margin.func.gii`. The two principal curvatures that SPANGY
saves (`curvature/principal/`) are moved the same way, to `.principal_curv.func.gii` (2 columns). `resample_bands_summary.csv` reports, per session:
- whether slam's rule reproduces the saved map on the original mesh (should be 100%);
- agreement with simple label resampling;
- with `--roundtrip`, how much of the original map survives being moved to the reference mesh
  and back, for this method and for label resampling.

### Comparing the routes

```bash
$PYTHON compare_spangy_routes.py                     # sulc registrations
$PYTHON compare_spangy_routes.py --texture dpfstar
```

Needs route A, `surfaces_on_ref/` and route B for the same texture. It compares three
versions of every session:

| Name | What it is |
|---|---|
| ORIG | SPANGY on the original mesh (route A) |
| RESTEX | ORIG band map and mean curvature resampled onto the reference mesh, **saved** to `spangy_on_ref/<texture>/<sub>/hemi-<H>/<sub>_<ses>_hemi-<H>_on_<ref>.{dom_band,filt_mean_curv}.func.gii` |
| ONREF | SPANGY on the resampled surface (route B) |

- **RESTEX vs ONREF**, vertex by vertex and area-weighted: same label, same band, same
  sulcal/gyral side, bands off by one, Cohen's kappa, and the correlation of mean curvature.
- **All three:** the share of surface area dominated by each signed band, computed on each
  route's own mesh.
- **ORIG vs ONREF:** global band powers and folding power, from SPANGY's per-file results.

Tables: `spangy_route_comparison/<texture>/per_session.csv`, `band_area_fractions.csv`,
`band_powers.csv`; a median/min/max summary is printed at the end. The reference session is
a sanity check: its resampled surface is its original mesh, so ONREF should match ORIG there.

Figures and report: `python plot_spangy_routes.py [--texture dpfstar]` writes five PNGs to
`spangy_route_comparison/<texture>/figures/`, each titled with the question it answers (do the
two shared-mesh versions agree; which keeps band coverage closest to the original; does rerunning
SPANGY change band strength; does that grow with distance from the reference; which sessions
disagree most), and one self-contained `report.html` with a plain-language explanation under
each figure. Use `--dir <folder>` on a copied comparison folder to run it locally.

### Viewing the routes on inflated surfaces

```bash
$PYTHON prepare_route_viewer.py                    # sulc registrations
$PYTHON prepare_route_viewer.py --texture both --also-anat
```

Copies, per route, every inflated surface and its textures into `route_viewer/<ROUTE>/meshes/`
and `textures/`, named `<sub>_<ses>_hemi-<H>.inflated.surf.gii` / `.dom_band.gii` /
`.filt_mean_curv.gii`, so the viewer hub pairs them by subject, session and hemisphere.
ORIG uses each session's own inflated surface. RESTEX and ONREF use the reference session's
inflated surface, copied once under each session's name. Vertex counts are checked before
copying; `--link` makes symlinks instead. A `manifest.csv` per route records every source file.

### Moving any texture onto the reference mesh by hand

```bash
$PYTHON msm_tools.py resample  tex_sesXX.func.gii \
    msm_chained/sulc/<sub>/hemi-L/<sub>_hemi-L_ses-XX_in_ses-RR.sphere.surf.gii \
    msm_inputs/<sub>/ses-RR/<sub>_ses-RR_hemi-L.sphere.surf.gii \
    out.func.gii --method nearest       # categorical (band labels): nearest vertex
# continuous values: --method adap_bary (default; MSM adaptive barycentric)
```

---

## Step 6 — Timelapse viewer

**Scripts:** `build_spangy_timelapse.py` (cluster), `view_spangy_timelapse.py` (local, PyVista)

### Build (once, on the cluster)

```bash
export NEED_FREESURFER=0; source env_setup.sh
$PYTHON build_spangy_timelapse.py --check              # route A: does every texture match its mesh?
$PYTHON build_spangy_timelapse.py                      # route A: resample maps + surfaces
$PYTHON build_spangy_timelapse.py --save-gii           # also keep the resampled GIFTIs (spangy_on_ref/)
$PYTHON build_spangy_timelapse.py --onref              # route B: nothing resampled
$PYTHON build_spangy_timelapse.py --onref --texture dpfstar
```

The script writes one `.npz` per animal/hemisphere in `spangy_timelapse/`:
`<sub>_hemi-<H>_<kind>_<texture>[_onref]_on_<ref>.npz`. It holds the reference mesh's
triangles, every session's anatomy on the reference vertices (so the shape can morph),
and every session's texture.

Options:
- `--kind label` (default, band labels, resampled with `-largest` so they stay whole numbers)
  or `--kind continuous` (area-weighted, for band power or curvature);
- `--pattern` to read other textures;
- `--sub` for one animal.

Sessions whose texture vertex count doesn't match the registered mesh are skipped. The
message says whether it looks like a left/right swap or a different mesh.

### View (locally)

```bash
python view_spangy_timelapse.py sub-Bibi_hemi-L_label_sulc_onref_on_ses-10.npz
python view_spangy_timelapse.py FILE.npz --show sulcal          # start with sulcal bands only
python view_spangy_timelapse.py FILE.npz --geometry ref         # bands on the fixed reference brain
python view_spangy_timelapse.py FILE.npz --same-size            # shape change without growth
python view_spangy_timelapse.py FILE.npz --export movie.mp4     # write a movie (needs imageio-ffmpeg)
```

| Control | Action |
|---|---|
| mouse | rotate / zoom / pan at any time, also while playing |
| **Space** / button (bottom left) | play / pause (it starts playing; `--paused` to start stopped) |
| slider | jump to any time, including between sessions (pauses) |
| **← / →** | previous / next session (pauses) |
| **↑ / ↓** | faster / slower |
| **B** | bands shown: both → sulcal only → gyral only |
| **L** | loop on/off |
| **R** | reset the view |

Colours: B3 gold, B4 blue, B5 green, B6 red, below B3 grey. In "both" mode, sulcal
vertices are drawn darker. Sulcal/gyral follows the sign of slam's local dominance map
(negative where the analysed curvature ≤ 0).

Frames between sessions are display blends: the shape is interpolated and the bands
switch at the midpoint. **Read data at whole sessions only** (←/→).

---

## Output folders

All under `/envau/work/meca/users/dienye.h/python_files/Babofet/`:

| Folder | Step | Contents |
|---|---|---|
| `msm_inputs/<sub>/<ses>/` | 1 | spheres, sulc, DPF-star, anat copy, QC, `fswork_*` |
| `msm_inputs/joblist.txt`, `msm_inputs/logs/` | 1 | prep job list and logs |
| `msm_registered/<texture>/<sub>/hemi-<H>/` | 3 | MSM links and registration QC |
| `msm_registered/pairlist_*.txt`, `msm_registered/logs/` | 3 | pair lists and logs |
| `msm_chained/<texture>/<sub>/hemi-<H>/` | 4 | each session on the reference sphere, chain QC |
| `surfaces_on_ref/<texture>/<sub>/hemi-<H>/` | 5B | surfaces resampled onto the reference mesh, resample QC |
| `<sub>/analysis/spangy_pymesh/` | 5A | SPANGY on original Pymesh meshes |
| `<sub>/analysis/spangy_onref_<texture>/` | 5B | SPANGY on reference-mesh surfaces |
| `analysis_pooled/` | 5 | pooled SPANGY CSVs |
| `spangy_timelapse/` | 6 | `.npz` files for the viewer |
| `spangy_on_ref/<texture>/` | 5 (compare) / 6 (`--save-gii`) | resampled textures (and surfaces) as GIFTI |
| `spangy_route_comparison/<texture>/` | 5 (compare) | route comparison tables |
| `route_viewer/<ROUTE>/` | 5 (viewer) | inflated surfaces + textures per route, for the viewer hub |
| `roi_viewer/<sub>/<view>_<tex>/hemi-<H>/` | 5 (viewer) | `collect_roi_viewer.py`; `<view>` is `native` (original meshes, regions from `propagate_roi.py`) or `onref` (reference mesh). Per hemisphere: `white/`, `inflated/`, and per region `<ROI>/dom_band/` and `<ROI>/det_band/`, each with its `roi_used_*` files. On the reference mesh every name carries `_onref<nn>` and the inflated files are the reference session's own (`.refinflated`). In the hub: mesh directory `.../hemi-L/white`, texture directory `.../hemi-L/<ROI>/dom_band` |
| `logs/` | 5 | SPANGY job logs (`spangy_pymesh_<job>_<task>.out/.err`) |

---

## File reference

| File | Runs on | Purpose |
|---|---|---|
| `env_setup.sh` | sourced | modules, conda env, FreeSurfer licence, tool checks; exports `$PYTHON` |
| `run_prep_msm_slurm.sh` | login → SLURM | Step 1 batch: `check` / `list` / `submit` |
| `prep_msm_surface.sh` | SLURM task | Step 1 for one surface |
| `compute_dpf_star.py` | called by prep | slam curvature + slam DPF-star on one mesh |
| `msm_tools.py` | imported / CLI | MSM tool wrappers (applywarp, anat, resample, distortion) + GIFTI tags, sphere radius |
| `qc_msm_inputs.py` | called by prep / QC scripts | QC of one prepared surface |
| `rerun_qc.sh` | login | QC of all prepared surfaces, PASS/FAIL summary |
| `fix_sphere_flips.py` | called by fix script | removes folded triangles from one sphere |
| `fix_failed_spheres.sh` | login | repair + recompute distortion + QC for listed surfaces |
| `msm_baboon_pairwise.conf` | MSM config | session-to-session registration (used by default) |
| `msm_strain_sulc.conf` | MSM config | HCP-style strain config (reference/example) |
| `run_msm_example.sh` | login | single-pair MSM example (`TEXTURE=`, `CONF=`) |
| `run_msm_slurm.sh` | login → SLURM | Step 3: `check` / `list` / `submit` / `summary` |
| `msm_reg_metrics.py` | login | Step 3: Jacobian, area change, correlations, Dice per pair |
| `plot_msm_reg_metrics.py` | login / local | Step 3: figures + `report.html` from the metrics CSV |
| `chain_to_reference.sh` | login | Step 4 |
| `resample_to_ref.py` | login | Step 5B: surfaces onto the reference mesh + QC |
| `recompute_det_band.py` | login | rewrite determinant-band maps and CSV columns from the saved per-band values |
| `spangy_determinance.py` | imported | determinant band from the per-band synthesis (also `local_determinance_map`, same signature as slam's dominance function) |
| `collect_roi_viewer.py` | login / local | one subject, both views by default (`--view native|onref|both`): meshes, SPANGY band maps and regions sorted by hemisphere, mesh type, region and band for the viewer hub; `--clean` first removes that subject's earlier viewer folders |
| `resample_spangy_bands.py` | login | Step 5A: per-band SPANGY values onto the reference mesh, dominant band recomputed there |
| `spangy_babofet_pymesh.py` | SLURM | Step 5: SPANGY (`--onref`, `--reg-texture`, `--list`, `--merge`, `--force`) |
| `run_spangy_pymesh.sh` | SLURM | Step 5 job array (pass options via `SPANGY_ARGS`) |
| `compare_spangy_routes.py` | login | Step 5: compare ORIG / RESTEX / ONREF; saves the resampled ORIG textures |
| `prepare_route_viewer.py` | login | Step 5: per-route folders of inflated surfaces + textures for the viewer hub |
| `plot_spangy_routes.py` | login / local | Step 5: figures + `report.html` from the comparison tables |
| `build_spangy_timelapse.py` | login | Step 6: build `.npz` (`--onref`, `--check`, `--save-gii`, `--kind`, `--pattern`) |
| `view_spangy_timelapse.py` | local | Step 6: interactive viewer / movie export |

---

## Key concepts

- **Sphere = your mesh.** The prep moves vertices onto a sphere, without adding, removing
  or reordering any. Vertex N on the sphere is vertex N of the original mesh.
- **Link** (`sphere.reg`). One MSM output: the input session's sphere with each vertex moved
  to its corresponding position on the next session's sphere. It is a lookup table and
  changes no mesh.
- **Chaining.** Composing links (01→02, 02→04, …) into one mapping per session onto the
  reference session. Errors add up along the chain.
- **Resampling.** Moving data, or a surface's geometry, from one mesh onto another,
  using two aligned spheres, with MSM (`msmresamplemetric`). Labels take the value of
  the nearest vertex; continuous values use adaptive barycentric interpolation
  (`-adap_bary`). Unlike Workbench's `ADAP_BARY_AREA`, it does not weight by the
  anatomical vertex areas.
- **Registration vs analysis texture.** Registration is driven by sulc or DPF-star.
  SPANGY analyses mean curvature. Evaluate registrations on a feature that was not used to
  drive them.
- **Within vs across animals.** Everything here is *within* each animal. Comparing or
  pooling animals needs a further registration of each animal's reference session to a
  common template (not implemented yet).

---

## Known issues and open points

- **Excluded surfaces:**
  - `sub-Aziza_ses-06_hemi-L` is not genus 0 (Euler −10, 6 handles). Its segmentation
    needs fixing; until then its chain jumps ses-05 → ses-07.
  - `sub-Aziza_ses-08_hemi-L`, `sub-Fabienne_ses-08_hemi-L` and `sub-Fabienne_ses-10_hemi-L`
    have folded spheres. Repair them with `fix_failed_spheres.sh`, then register their pairs.
- **Weakest registrations:** pairs that skip a session (Fabienne L and Aziza L ses-05→07,
  Borgne ses-01→03 and ses-07→09). Inspect `reg_distortion` maps before relying on them.
- **sulc vs DPF-star:** not settled. Compare both on an independent feature, such as
  curvature, or the consistency of SPANGY maps across consecutive sessions.
- **λ tuning:** run one early and one late pair at ×0.5 / ×1 / ×2 λ; choose where
  correlation stops improving before distortion rises.
- **Route A vs route B:** compare band powers and dominance maps between `spangy_pymesh` and
  `spangy_onref_<texture>` on a few sessions.
- **Across-animal template:** not built yet (needed for pooled vertex-wise analyses).
- **Timelapse viewer:** the colour and interpolation logic is tested; the PyVista window
  and movie export have not yet been run on a real file.

---

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Unable to locate a modulefile` | wrong module name; check `module avail 2>&1 \| grep -i <name>`, set `FS_MODULE` |
| `MISSING: nibabel/slam` while they are installed | wrong Python; `env_setup.sh` uses `$CONDA_PREFIX/bin/python`, so always call `$PYTHON` |
| sulc file named `lh.…`/`rh.…` | old prep version; the current one converts sulc with nibabel |
| QC "sphere not centred" on many surfaces | old QC version (vertex-mean centre); use the current `qc_msm_inputs.py` |
| `input metric has different number of nodes than input sphere` | texture computed on a different mesh, or left/right swapped; run `build_spangy_timelapse.py --check` |
| bash shows a `>` prompt after a command | unclosed quote; press Ctrl+C and fix the quoting |
| MSM job timeout | dense mesh (e.g. Borgne ses-01); raise `--time` in the `submit` block of `run_msm_slurm.sh` |
| failed/missing registrations | `grep -L "\[msm\] done" msm_registered/logs/msm_reg_*.out` |

## Gestational age and band-power plots

`babofet_ga.py` holds the gestational age (GA) of each session for Bibi, Borgne,
Filoutte and Fabienne (from the acquisition sheet; Fabienne in whole weeks), and adds
`ga_days` and `ga_weeks` to the pooled tables, keeping only those four subjects:

```bash
$PYTHON babofet_ga.py --rois     # writes *_GA.csv next to each pooled table
```

The plot scripts add GA themselves, so they can run straight after `--merge` and
`propagate_roi.py`. Figures go to `analysis_pooled/figures_ga/`. Band colours: B3 yellow,
B4 blue, B5 green, B6 red.

| Script | Figure |
|---|---|
| `plot_band_power_vs_ga.py` | whole hemisphere: B3 to B6, every session as a dot, mean over subjects per one-week GA bin as a line (± 1 SD) |
| `plot_roi_band_power_vs_ga.py` | the same inside each painted region (one figure per region, plus a grid) |
| `plot_band_power_per_subject.py` | one figure per band, one coloured line per subject; `--roi NAME` for a region |
| `plot_band_power_grid.py` | per region: one grid figure with B3 to B6 side by side (left and right panels, one coloured line per subject), plus one figure per band in `per_band/` (`--no-per-band` to skip); in `by_sulcus/`, the sulci compared (one line per sulcus, mean over subjects ± 1 SD; `--each-subject` adds one set per subject); `--by subject|sulcus|both`; `--whole` adds the whole-hemisphere versions. Also the analysed folding power (AFP, read from SPANGY's `analyze_folding_power` / `folding_power_B1_Bn` columns; `--afp-bands 4 5 6` sums chosen bands instead) per region and per sulcus, and in `by_sulcus/variability/` the between-subject variability of each sulcus per band and AFP across age (CV = SD / mean, `--variability sd` for SD; smoothed over `--var-smooth` weeks) |
| `plot_sulcus_variability.py` | between-subject variability of each sulcus, for B3 to B6 and the AFP, in absolute power and as the sulcus's share of the hemisphere's band power (`--measure power share`, default both). `deviation_B<k>_<measure>.png`: each subject's percentage difference from the group mean at the same age, 100 × (value / mean − 1) (`--scale log` for log2(value / mean); output goes to `<out>/<scale>/<measure>/`), one line per subject, sulci in rows, hemispheres in columns. `summary_<measure>.png` (and `per_band/`): each subject's average difference per sulcus, with the range and the spread (SD across subjects). `spread_heatmap_<measure>.png`: spread for every sulcus and band. Sessions where the band's mean power in the sulcus is below `--min-frac` (0.10) of its maximum are left out. CSVs of deviations and summaries alongside |

Common options: `--pool-hemis` (one panel for both hemispheres), `--log`, `--measure`
(`power`, or `prop` / `rel` / `density` for shares and power per mm²), `--exclude
Filoutte:R` (leave out a subject, or one hemisphere of it).

Mean curve (`--curve`): `trajectories` (default) averages the subjects' own series, each
joined between its sessions, so the line runs from the first to the last dot; it steps
where a subject's series starts or stops. `smooth` is a Gaussian-weighted mean of all
sessions (bandwidth 0.7 week), without those steps. The region plot also reports any
subject/hemisphere whose region area is far from the others or whose round-trip Dice is
below 0.9, which usually means a painting problem.