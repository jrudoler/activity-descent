#!/usr/bin/env bash
#SBATCH --job-name=transfer-cycle
#SBATCH --account=wharton-phd-students
#SBATCH --partition=genoa-std-mem
#SBATCH --qos=wharton-phd-student-genoa
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=5632M
#SBATCH --time=00:10:00
#SBATCH --array=0-3%4
#SBATCH --output=data/generated/inference/transfer-cycle/slurm-%A-%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the analysis repository}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
root=data/generated/inference/transfer-cycle
starts=(911000 911100 921000 921100)
prefix=run
options=()
if [[ "${1:-}" == history ]]; then
    starts=(931000 931100 941000 941100)
    prefix=history
    options+=(--history --trials 216 432 648)
fi
.venv/bin/python -m analysis.learning_rule_inference.transfer_cycle --first "${starts[SLURM_ARRAY_TASK_ID]}" --count 100 "${options[@]}" --output "$root/$prefix-${starts[SLURM_ARRAY_TASK_ID]}.csv"
