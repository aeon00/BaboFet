#!/usr/bin/env bash
# =============================================================================
# run_config_sweep.sh — run every MSM configuration in configs/ on every session
# pair (each session onto the next usable one, as run_msm_slurm.sh does), with
# sulc and with DPF-star; score each registration; pool the scores in one table.
#
#   bash run_config_sweep.sh configs   # write configs/*.conf + configs/manifest.tsv
#   bash run_config_sweep.sh check     # MSM, MSM tools, HOCR support, python
#   bash run_config_sweep.sh list      # task list: config x texture x pair (x direction)
#   bash run_config_sweep.sh submit    # SLURM arrays for every task without a result
#   bash run_config_sweep.sh status    # done / failed / pending per config and texture
#   bash run_config_sweep.sh collect   # pooled tables in $SWEEP_ROOT/results
#   bash run_config_sweep.sh figures   # summary figures (+ EXAMPLE pair figures)
#
# Settings (export before running):
#   SUBJECTS="sub-Bibi sub-Borgne"  only these subjects (default: every sub-* in msm_inputs)
#   CONFIGS="baboon_sx1 proposed_aMSM_baboon"  only these configs (default: all in configs/)
#   TEXTURES="sulc dpfstar"         registration textures (default: both)
#   DIRECTIONS=both                 also register older -> younger; collect then measures
#                                   inverse consistency (a -> b -> a). Doubles the jobs.
#   LAMBDA_SCAN=1                   with 'configs': also the proposed config at lambda x 0.25-4
#   EXAMPLE="sub-Bibi L ses-05 ses-06"   pair used by 'figures' for the per-pair panels
#   MAX_RUNNING=80 TIME=12:00:00 MEM=8G   SLURM limits (MAX_RUNNING = tasks at once)
#   ARRAY_MAX=1000                  largest array allowed on the cluster (MaxArraySize - 1)
#   REDO=1                          also rerun registrations that already have results
#   KEEP_MSM_EXTRA=1                keep MSM's anat.reg / STRAINS outputs (deleted otherwise)
#
# Output, per registration, in $SWEEP_ROOT/runs/<config>/<texture>/<sub>/hemi-<H>/:
#   <sub>_hemi-<H>_<ses-a>_to_<ses-b>.sphere.reg.surf.gii     MSM: registered sphere
#   ....transformed_and_reprojected.func.gii                  MSM: texture of a on b
#   ....metrics.json        scores (sweep_metrics.py one)
#   ....areal / shape / expansion / ref_on_in .func.gii       maps on session a's mesh
#   ....msm.log             MSM output;  ....failed  why it failed (if it did)
# =============================================================================
set -euo pipefail

# ----------------------------- CONFIG ----------------------------------------
IN_ROOT=${IN_ROOT:-/envau/work/meca/users/dienye.h/python_files/Babofet/msm_inputs}
SWEEP_ROOT=${SWEEP_ROOT:-/envau/work/meca/users/dienye.h/python_files/Babofet/msm_config_sweep}
CODE_DIR=${CODE_DIR:-/envau/work/meca/users/dienye.h/BaboFet/msm_registration}
SWEEP_DIR=$CODE_DIR/config_sweep
CONF_DIR=${CONF_DIR:-$SWEEP_DIR/configs}
ORIG_CONF=${ORIG_CONF:-$CODE_DIR/config.conf}                    # the group's configuration
BABOON_CONF=${BABOON_CONF:-$CODE_DIR/msm_baboon_pairwise.conf}   # our baboon adaptation
TEXTURES=${TEXTURES:-"sulc dpfstar"}
SUBJECTS=${SUBJECTS:-}
CONFIGS=${CONFIGS:-}
DIRECTIONS=${DIRECTIONS:-forward}
MAX_RUNNING=${MAX_RUNNING:-80}
ARRAY_MAX=${ARRAY_MAX:-1000}
TIME=${TIME:-12:00:00}
MEM=${MEM:-8G}
REDO=${REDO:-0}
KEEP_MSM_EXTRA=${KEEP_MSM_EXTRA:-0}
TASKLIST=$SWEEP_ROOT/tasklist.txt
LOGDIR=$SWEEP_ROOT/logs
export CONDA_ENV=${CONDA_ENV:-babofet}
# -----------------------------------------------------------------------------

mode=${1:-}

load_env() {
    export NEED_FREESURFER=0 NEED_MSM=1
    source "$CODE_DIR/env_setup.sh"
}

config_names() {                 # manifest order, filtered by CONFIGS
    [[ -f "$CONF_DIR/manifest.tsv" ]] || { echo "No $CONF_DIR/manifest.tsv: run '$0 configs'" >&2; exit 1; }
    local all; all=$(tail -n +2 "$CONF_DIR/manifest.tsv" | cut -f1)
    if [[ -z "$CONFIGS" ]]; then echo "$all"; return; fi
    for c in $CONFIGS; do
        grep -qx "$c" <<< "$all" || { echo "Unknown config: $c" >&2; exit 1; }
        echo "$c"
    done
}

out_prefix() {                   # config texture in_prefix ref_prefix -> output prefix
    local in_name ref_name sub hemi s_in s_ref
    in_name=$(basename "$3"); ref_name=$(basename "$4")
    sub=${in_name%%_ses-*}; hemi=${in_name##*_hemi-}
    s_in=$(grep -o 'ses-[0-9]*' <<< "$in_name"); s_ref=$(grep -o 'ses-[0-9]*' <<< "$ref_name")
    echo "$SWEEP_ROOT/runs/$1/$2/$sub/hemi-$hemi/${sub}_hemi-${hemi}_${s_in}_to_${s_ref}"
}

# ---------------------------------------------------------------------------
if [[ "$mode" == configs ]]; then
    py=${PYTHON:-python3}
    extra=(); [[ "${LAMBDA_SCAN:-0}" == 1 ]] && extra=(--lambda-scan)
    "$py" "$SWEEP_DIR/make_sweep_configs.py" --orig "$ORIG_CONF" --baboon "$BABOON_CONF" \
        --out "$CONF_DIR" "${extra[@]}"
    exit 0
fi

if [[ "$mode" == check ]]; then
    load_env
    "$PYTHON" "$CODE_DIR/msm_tools.py" check || { echo "MSM tools missing" >&2; exit 1; }
    if msm --printoptions 2>&1 | grep -q -- "--regoption"; then
        echo "  msm supports --regoption / HOCR: strain configs can run"
    else
        echo "  WARNING: this msm does not list --regoption (built without HOCR)." >&2
        echo "  Configs with --dopt=HOCR (robinson18_aMSM_long, proposed_aMSM_baboon*) will fail;" >&2
        echo "  use an MSM_HOCR build (github.com/ecr05/MSM_HOCR) for those." >&2
    fi
    "$PYTHON" -c "import nibabel, numpy, pandas, matplotlib" \
        && echo "  python: nibabel numpy pandas matplotlib OK" \
        || { echo "  MISSING python packages (pandas / matplotlib) in $PYTHON" >&2; exit 1; }
    config_names > /dev/null && echo "  configs: $(config_names | wc -l) in $CONF_DIR"
    exit 0
fi

if [[ "$mode" == list ]]; then
    for t in $TEXTURES; do
        # curvature is the held-out score, so it cannot also drive the registration here
        [[ "$t" == sulc || "$t" == dpfstar ]] || { echo "TEXTURES must be sulc and/or dpfstar (got $t)" >&2; exit 1; }
    done
    mkdir -p "$SWEEP_ROOT" "$LOGDIR"
    mapfile -t CFGS < <(config_names)
    : > "$TASKLIST"
    shopt -s nullglob
    n_pairs=0
    for subdir in "$IN_ROOT"/sub-*; do
        sub=$(basename "$subdir")
        if [[ -n "$SUBJECTS" ]] && ! grep -qw -- "$sub" <<< "$SUBJECTS"; then continue; fi
        for hemi in L R; do
            usable=()
            for sesdir in "$subdir"/ses-*; do
                ses=$(basename "$sesdir")
                p=$sesdir/${sub}_${ses}_hemi-${hemi}
                [[ -f "$p.sphere.surf.gii" ]] || continue
                grep -q "QC PASSED" "$p.qc.txt" 2>/dev/null || { echo "skip (QC not passed): $(basename "$p")" >&2; continue; }
                for t in $TEXTURES curv; do
                    [[ -f "$p.$t.func.gii" ]] || { echo "skip (no $t): $(basename "$p")" >&2; continue 2; }
                done
                usable+=("$p")
            done
            for ((k = 0; k + 1 < ${#usable[@]}; k++)); do
                n_pairs=$((n_pairs + 1))
                for c in "${CFGS[@]}"; do
                    for t in $TEXTURES; do
                        echo "$c $t forward ${usable[k]} ${usable[k+1]}" >> "$TASKLIST"
                        [[ "$DIRECTIONS" == both ]] && echo "$c $t reverse ${usable[k+1]} ${usable[k]}" >> "$TASKLIST"
                    done
                done
            done
        done
    done
    n=$(wc -l < "$TASKLIST")
    echo "$n_pairs session pairs x ${#CFGS[@]} configs x $(wc -w <<< "$TEXTURES") textures" \
         "($DIRECTIONS) = $n registrations -> $TASKLIST"
    exit 0
fi

if [[ "$mode" == submit ]]; then
    [[ -s "$TASKLIST" ]] || { echo "Run '$0 list' first" >&2; exit 1; }
    mkdir -p "$LOGDIR" "$SWEEP_ROOT/tasks"
    stamp=$(date +%Y%m%d_%H%M%S)
    pending=$SWEEP_ROOT/tasks/pending_$stamp.txt
    : > "$pending"
    while read -r c t d IN REF; do
        o=$(out_prefix "$c" "$t" "$IN" "$REF")
        if [[ "$REDO" == 1 || ! -f "$o.metrics.json" ]]; then echo "$c $t $d $IN $REF" >> "$pending"; fi
    done < "$TASKLIST"
    n=$(wc -l < "$pending")
    [[ "$n" -gt 0 ]] || { echo "Nothing to do: every task has a result (REDO=1 to rerun)"; exit 0; }
    split -l "$ARRAY_MAX" -d -a 3 "$pending" "$pending."
    for chunk in "$pending".[0-9][0-9][0-9]; do
        m=$(wc -l < "$chunk")
        sbatch --array=1-"$m"%"$MAX_RUNNING" \
               --job-name=msm_sweep \
               --cpus-per-task=1 --mem="$MEM" --time="$TIME" \
               --output="$LOGDIR/%x_%A_%a.out" \
               --export=ALL,TASKFILE="$chunk",SWEEP_ROOT="$SWEEP_ROOT",CODE_DIR="$CODE_DIR",CONF_DIR="$CONF_DIR",REDO="$REDO",KEEP_MSM_EXTRA="$KEEP_MSM_EXTRA" \
               "$0" task
        echo "submitted $m tasks from $(basename "$chunk")"
    done
    exit 0
fi

if [[ "$mode" == task ]]; then
    load_env
    read -r CFG TEX DIR IN REF <<< "$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$TASKFILE")"
    OUT=$(out_prefix "$CFG" "$TEX" "$IN" "$REF")
    CONF=$CONF_DIR/$CFG.conf
    hemi=${IN##*_hemi-}
    mkdir -p "$(dirname "$OUT")"
    if [[ -f "$OUT.metrics.json" && "$REDO" != 1 ]]; then echo "[sweep] already done: $OUT"; exit 0; fi
    rm -f "$OUT.failed" "$OUT.metrics.json"
    fail() { printf "%s\n" "$1" > "$OUT.failed"; [[ -f "$OUT.msm.log" ]] && tail -20 "$OUT.msm.log" >> "$OUT.failed"; echo "[sweep] FAILED: $1" >&2; exit 1; }
    tmp=$(mktemp -d "${TMPDIR:-/tmp}/sweep.XXXXXX")
    trap 'rm -rf "$tmp"' EXIT
    echo "[sweep] $CFG  $TEX  $DIR  $(basename "$IN") -> $(basename "$REF")"

    # input anatomy at the reference's total area (strain regulariser; harmless otherwise)
    "$PYTHON" "$SWEEP_DIR/sweep_metrics.py" scale-anat "$IN.anat.surf.gii" "$REF.anat.surf.gii" \
        "$tmp/in_anat.surf.gii" --hemi "$hemi" || fail "scale-anat failed"

    t0=$(date +%s)
    if ! msm --inmesh="$IN.sphere.surf.gii"   --refmesh="$REF.sphere.surf.gii" \
             --indata="$IN.$TEX.func.gii"     --refdata="$REF.$TEX.func.gii" \
             --inanat="$tmp/in_anat.surf.gii" --refanat="$REF.anat.surf.gii" \
             --conf="$CONF" --out="$OUT." --verbose > "$OUT.msm.log" 2>&1; then
        fail "msm exited with an error (config $CFG)"
    fi
    t1=$(date +%s)
    [[ -f "$OUT.sphere.reg.surf.gii" ]] || fail "msm wrote no sphere.reg"
    if [[ "$KEEP_MSM_EXTRA" != 1 ]]; then rm -f "$OUT".anat.reg.surf* "$OUT".STRAINS.func*; fi

    "$PYTHON" "$SWEEP_DIR/sweep_metrics.py" one --in "$IN" --ref "$REF" --texture "$TEX" \
        --out "$OUT" --config "$CFG" --direction "$DIR" --runtime $((t1 - t0)) \
        || fail "metrics failed"
    echo "[sweep] done in $((t1 - t0)) s -> $OUT.*"
    exit 0
fi

if [[ "$mode" == status ]]; then
    [[ -s "$TASKLIST" ]] || { echo "Run '$0 list' first" >&2; exit 1; }
    printf "%-30s %-8s %-8s %7s %7s %7s\n" config texture dir done failed pending
    while read -r c t d IN REF; do
        o=$(out_prefix "$c" "$t" "$IN" "$REF")
        if [[ -f "$o.metrics.json" ]]; then s=done; elif [[ -f "$o.failed" ]]; then s=failed; else s=pending; fi
        echo "$c $t $d $s"
    done < "$TASKLIST" | sort | uniq -c | awk '
        { key = $2 " " $3 " " $4; n[key, $5] = $1; keys[key] = 1 }
        END { for (k in keys) { split(k, a, " ");
              printf "%-30s %-8s %-8s %7d %7d %7d\n", a[1], a[2], a[3], n[k, "done"], n[k, "failed"], n[k, "pending"] } }' | sort
    echo "Failed tasks: see <prefix>.failed and $LOGDIR"
    exit 0
fi

if [[ "$mode" == collect ]]; then
    load_env
    extra=(); [[ "$DIRECTIONS" == both ]] && extra=(--ice)
    "$PYTHON" "$SWEEP_DIR/sweep_metrics.py" collect --root "$SWEEP_ROOT" \
        --manifest "$CONF_DIR/manifest.tsv" --inputs "$IN_ROOT" "${extra[@]}"
    exit 0
fi

if [[ "$mode" == figures ]]; then
    load_env
    "$PYTHON" "$SWEEP_DIR/sweep_figures.py" summary --root "$SWEEP_ROOT"
    if [[ -n "${EXAMPLE:-}" ]]; then
        read -r sub hemi sa sb <<< "$EXAMPLE"
        "$PYTHON" "$SWEEP_DIR/sweep_figures.py" configs --root "$SWEEP_ROOT" --inputs "$IN_ROOT" \
            --subject "$sub" --hemi "$hemi" --ses-in "$sa" --ses-ref "$sb"
        for c in $(config_names | grep -E '^(baboon_sx1|robinson18_aMSM_long|proposed_aMSM_baboon)$'); do
            for t in $TEXTURES; do
                "$PYTHON" "$SWEEP_DIR/sweep_figures.py" pair --root "$SWEEP_ROOT" --inputs "$IN_ROOT" \
                    --config "$c" --texture "$t" --subject "$sub" --hemi "$hemi" --ses-in "$sa" --ses-ref "$sb"
            done
        done
    fi
    exit 0
fi

echo "Usage: $0 {configs|check|list|submit|status|collect|figures}" >&2
exit 1
