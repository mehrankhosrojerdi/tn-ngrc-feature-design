#!/bin/bash
# Double scroll: the SLURM job that computes ../DS-data, the data of ../DoubleScroll_TN_NGRC_Analysis.ipynb.
#
#     cd DoubleScroll/cluster && mkdir -p logs && sbatch --array=0-19 job.sh
#
# Array task g = the delay depth k = 20 - g, with its 20 training windows:
#   1. run_linear_bond.py: NG-RC (quadratic library) and TN-NG-RC started exactly at it, then trained (SGD on the
#      cores in float32 on the GPU, exact ridge readout, at most 1500 rounds)  -> ../DS-data/cluster_results_tnngrc/
#   2. run_cubic_ngrc.py: the NG-RC article's odd cubic NG-RC on the same cases (CPU)
#                                                                              -> ../DS-data/cluster_results_cubic_ngrc/
# Both read the stored trajectory ../DS-data/truth.npz (RK45, rtol = atol = 1e-12); it is never integrated again.
# Cases already on disk are skipped, so the same command finishes an interrupted run; no case starts in the last
# 30 min and training stops 10 min before the end of the job.  PY: a python with numpy, scipy and CUDA torch.
#SBATCH --job-name=ds
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/ds_%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")}"
PY=${PY:-python3}
G=${SLURM_ARRAY_TASK_ID:?submit as an array job: sbatch --array=0-19 job.sh}
K=$(( 20 - G ))
BUDGET=$(( 86400 - 600 ))                       # the --time above, less 10 min
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "host=$(hostname) task=$G k=$K start=$(date '+%F %T')"
"$PY" run_linear_bond.py --check --device cuda | tail -3
"$PY" run_linear_bond.py --group "$G" --workers 10 --device cuda --max-rounds 1500 --a-dtype float32 \
    --skip-existing --time-budget "$BUDGET" --outdir ../DS-data/cluster_results_tnngrc
"$PY" run_cubic_ngrc.py --kmin "$K" --kmax "$K" --procs "${SLURM_CPUS_PER_TASK:-8}"
echo "end=$(date '+%F %T')"
