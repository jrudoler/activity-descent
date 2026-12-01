#!/usr/bin/env bash
#SBATCH --job-name=optical-credit
#SBATCH --account=wharton-phd-students
#SBATCH --partition=genoa-std-mem
#SBATCH --qos=wharton-phd-student-genoa
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=5632M
#SBATCH --time=00:25:00
#SBATCH --array=0-21%4
#SBATCH --output=data/generated/inference/optical-cohort/slurm-%A-%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the activity-descent repository}"
root=data/generated/inference/optical-cohort
export PYTHONPATH="$PWD/$root/runtime:$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mapfile -t sessions < "$root/sessions.txt"
options=()
case "${1:-credit}" in
    credit) module=optical_cohort ;;
    timed) module=optical_cohort; options+=(--timed-only) ;;
    reward) module=optical_reward_check ;;
    replay) module=optical_reward_replay ;;
    *) exit 2 ;;
esac
.venv/bin/python -m "analysis.learning_rule_inference.$module" "$root" --session "${sessions[SLURM_ARRAY_TASK_ID]}" "${options[@]}"
