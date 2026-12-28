#!/bin/bash
#SBATCH --job-name=garf-carry-meshes
#SBATCH --partition=sapphire,cascade
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/data/gpfs/projects/punim2657/GARF/logs/check_carry_meshes_%j.out

# Params in run.json: full, smoke (absolute input folders). First compares with and without on the 3-pot
# set, then loads the full b10_20_c3 set without meshes in the 64 GB the short GPU queue allows.
set -euo pipefail
P=/data/gpfs/projects/punim2657
export PYTHONDONTWRITEBYTECODE=1
: "${RUN_DIR:?submit through new_run.sh}" "${SOURCE_COMMIT:?}" "${CANONICAL:?}"
param() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["params"].get(sys.argv[2], ""))' "$RUN_DIR/run.json" "$1"; }
FULL=$(param full)
SMOKE=$(param smoke)
source "$P/agent/pr-workspace/scripts/run_from_commit.sh" "$CANONICAL" "$SOURCE_COMMIT" "$RUN_DIR"
cd "$SRC"
source $P/CRAG/.venv/bin/activate
export CUDA_HOME=/apps/easybuild-2022/easybuild/software/Core/CUDA/12.5.1
python scripts/check_carry_meshes.py "$SMOKE/b10_20_c3.hdf5" b10_20_c3
python scripts/check_carry_meshes.py "$FULL/b10_20_c3.hdf5" b10_20_c3 load-only
cat /sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup | tail -1)/memory.peak 2>/dev/null || true
