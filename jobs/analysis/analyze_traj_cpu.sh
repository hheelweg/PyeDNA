#!/usr/bin/env bash
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --job-name=analyze_cpu
#SBATCH --output=analyze_cpu_%j.log

# -----------------------------------------------------------------------------
# PyeDNA CPU trajectory analysis
# -----------------------------------------------------------------------------

export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=""

echo "Host: $(hostname)"
echo "CPU cores: ${SLURM_CPUS_PER_TASK:-unset}"

pyedna analysis trajectory "$@"