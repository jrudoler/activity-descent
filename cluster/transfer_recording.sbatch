#!/usr/bin/env bash
#SBATCH --job-name=transfer-recording
#SBATCH --account=wharton-phd-students
#SBATCH --partition=genoa-std-mem
#SBATCH --qos=wharton-phd-student-genoa
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=5632M
#SBATCH --time=00:08:00
#SBATCH --array=0-1%2
#SBATCH --output=data/generated/inference/transfer-cycle/bci-levels-%A-%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"
export PYTHONPATH="$PWD/data/generated/inference/optical-cohort/runtime:$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
options=(--levels)
name=levels
if [[ "$SLURM_ARRAY_TASK_ID" == 1 ]]; then
    options+=(--bounded)
    name=levels-bounded
fi
.venv/bin/python -m analysis.learning_rule_inference.transfer_bci_floor data/generated/inference/sequential-v1/T8.2015.03.24.mat "data/generated/inference/transfer-cycle/bci-$name.csv" "${options[@]}"
