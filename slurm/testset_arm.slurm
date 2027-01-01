#!/bin/bash
#SBATCH --job-name=garf-testset
#SBATCH --partition=sapphire
#SBATCH --gres=none
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=/data/gpfs/projects/punim2657/GARF/logs/testset_arm_%x_%j.out

# U21 ticket 15: GARF runner on the worn-pottery test sets. The top-level job
# submits one GPU array task per set; each task runs eval.py once per seed.
# Params in $RUN_DIR/run.json: inputs (absolute), sets (slash-joined; default all
# .hdf5 sets under inputs), seeds (1-10 or 1), draws (default 20), turn=1, short=1,
# after (slash-joined job ids: the GPU tasks wait until these have ended),
# adapter (folder under GARF/output whose last.ckpt goes on top of released GARF; default none).
set -euo pipefail
P=/data/gpfs/projects/punim2657
export PYTHONDONTWRITEBYTECODE=1
: "${RUN_DIR:?submit through new_run.sh}" "${SOURCE_COMMIT:?}" "${CANONICAL:?}"
param() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["params"].get(sys.argv[2], ""))' "$RUN_DIR/run.json" "$1"; }

INPUTS=$(param inputs)
SETS_RAW=$(param sets)
SEEDS_RAW=$(param seeds)
DRAWS=$(param draws)
TURN=$(param turn)
SHORT=$(param short)
AFTER=$(param after)
ADAPTER=$(param adapter)
[ -z "$ADAPTER" ] || [ -s "$P/GARF/output/$ADAPTER/last.ckpt" ] || { echo "no adapter GARF/output/$ADAPTER/last.ckpt" >&2; exit 2; }
[ -n "$DRAWS" ] || DRAWS=20
[ -n "$SEEDS_RAW" ] || SEEDS_RAW=1
[ -n "$INPUTS" ] || { echo "inputs must be an absolute path" >&2; exit 2; }
case "$INPUTS" in /*|[A-Za-z]:/*) ;; *) echo "inputs must be an absolute path" >&2; exit 2 ;; esac
if [ -z "$SETS_RAW" ]; then
    SETS_RAW=$(cd "$INPUTS" && for f in *.hdf5; do [ -f "$f" ] || continue; printf '%s\n' "${f%.hdf5}"; done | sort | paste -sd/ -)
fi
[ -n "$SETS_RAW" ] || { echo "no sets under $INPUTS" >&2; exit 2; }
IFS='/' read -r -a SETS <<< "$SETS_RAW"

expand_seeds() {
    local s="$1"
    if [[ "$s" =~ ^([0-9]+)-([0-9]+)$ ]]; then
        seq "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}"
    else
        printf '%s\n' $s | tr ', ' '\n\n' | sed '/^$/d'
    fi
}
mapfile -t SEEDS < <(expand_seeds "$SEEDS_RAW")
[ "${#SEEDS[@]}" -gt 0 ] || { echo "no seeds" >&2; exit 2; }

if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    case "$SHORT" in
        1) PART=gpu-a100-short; TL=03:00:00; MEM=64G ;;  # more is moved to gpu-a100
        *) PART=gpu-a100; TL=12:00:00; MEM=160G ;;
    esac
    mkdir -p "$RUN_DIR/logs"
    after_args=()
    [ -z "$AFTER" ] || after_args=("--dependency=afterany:${AFTER//\//:}")
    id=$($P/agent/pr-workspace/scripts/spartan-sbatch --parsable --export=ALL \
        --kill-on-invalid-dep=yes ${after_args[@]+"${after_args[@]}"} --job-name=garf-testset \
        --partition="$PART" --gres=gpu:1 --ntasks=1 --cpus-per-task=8 \
        --mem="$MEM" --time="$TL" --array="0-$(( ${#SETS[@]} - 1 ))" \
        --output="$RUN_DIR/logs/testset-%A_%a.out" "$RUN_DIR/submit.sbatch")
    id=${id%%;*}
    printf '%s\t%s\n' "sets" "$id" >> "$RUN_DIR/logs/chain.tsv"
    echo "$id"
    exit 0
fi

ds="${SETS[${SLURM_ARRAY_TASK_ID:?}]}"
source "$P/agent/pr-workspace/scripts/run_from_commit.sh" "$CANONICAL" "$SOURCE_COMMIT" "$RUN_DIR"
cd "$SRC"

GARF_WORK=$P/GARF
BASE=$GARF_WORK/output/GARF.ckpt
lora_args=()
[ -z "$ADAPTER" ] || lora_args=("+lora_ckpt_path=$GARF_WORK/output/$ADAPTER/last.ckpt")
echo "adapter: ${ADAPTER:-none}"
source $P/CRAG/.venv/bin/activate
export CUDA_HOME=/apps/easybuild-2022/easybuild/software/Core/CUDA/12.5.1
export PATH=$CUDA_HOME/bin:$PATH
export HYDRA_FULL_ERROR=1

for seed in "${SEEDS[@]}"; do
    outdir="$RUN_DIR/out/clouds/$ds/s$seed"
    if [ -e "$outdir/DONE" ]; then
        continue
    fi
    work="$RUN_DIR/work/${ds}_s${seed}"
    mkdir -p "$work" "$RUN_DIR/logs"
    log="$RUN_DIR/logs/model_${ds}_s${seed}.log"
    turn_args=()
    if [ "$TURN" = "1" ]; then
        turn_args=("++data.pot_turn_seed=$seed")
    fi
    start=$SECONDS
    if ! python "$SRC/eval.py" \
        seed="$seed" experiment=denoiser_flow_matching experiment_name="testset_${ds}_s${seed}" \
        loggers=csv loggers.csv.save_dir="$work" \
        trainer.num_nodes=1 trainer.devices=1 trainer.precision=bf16-mixed \
        data.data_root="$INPUTS/$ds.hdf5" "data.categories=['$ds']" \
        data.min_parts=2 data.max_parts=20 data.batch_size=1 data.num_workers=4 \
        data.multi_ref=False \
        model.feature_extractor_ckpt=null \
        ckpt_path="$BASE" ${lora_args[@]+"${lora_args[@]}"} \
        ++data.random_anchor=false \
        ++data.carry_meshes=false \
        ++model.inference_config.one_step_init=true \
        ++model.inference_config.n_generations="$DRAWS" \
        ++model.inference_config.save_clouds=true \
        ++model.inference_config.save_assembly=false \
        ++model.inference_config.write_to_json=false \
        ${turn_args[@]+"${turn_args[@]}"} > "$log" 2>&1; then
        echo "$log" >&2
        exit 1
    fi
    secs=$((SECONDS - start))
    mapfile -t files < <(python - "$work" <<'PY'
import sys
from pathlib import Path
for p in sorted(Path(sys.argv[1]).rglob("*.npz")):
    if p.parent.name == "clouds":
        print(p)
PY
)
    [ "${#files[@]}" -gt 0 ] || { echo "no cloud files for $ds s$seed under $work" >&2; exit 1; }
    mkdir -p "$outdir"
    mv "${files[@]}" "$outdir/"
    expected=$(python - "$INPUTS/$ds.hdf5" "$ds" <<'PY'
import h5py, sys
with h5py.File(sys.argv[1], "r") as f:
    print(len(f["data_split"][sys.argv[2]]["val"][:]))
PY
)
    shopt -s nullglob
    got=("$outdir"/*.npz)
    shopt -u nullglob
    [ "${#got[@]}" -eq "$expected" ] || { echo "$ds s$seed: ${#got[@]} cloud files, expected $expected" >&2; exit 1; }
    touch "$outdir/DONE"
    gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 || true)
    echo "GPU: $gpu"
    echo "$ds s$seed ${secs}s"
done
