#!/bin/sh
#
#SBATCH --job-name="EXP3_tie+weight_empirical"
#SBATCH --partition=compute
#SBATCH --time=10:00:00
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=3900MB
#SBATCH --account=education-TPM-MSc-CoSEM
#SBATCH --mail-type=ALL

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

module load 2025
module load miniconda3
source $(conda info --base)/etc/profile.d/conda.sh
conda activate network_env

export PYTHONPATH=/home/mnwmin/thesis:$PYTHONPATH

cd /home/mnwmin/thesis
srun python experiments/batch_run_EXP3_tie+weight_empirical.py