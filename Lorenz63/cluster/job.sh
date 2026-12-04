#!/bin/bash
# Lorenz 63: the SLURM job that computes ../L63-data, the data of ../Lorenz63_TNNGRC_Analysis.ipynb.
#
#     cd Lorenz63/cluster && mkdir -p logs && sbatch --array=0-38 job.sh
#
# Array task i = the sampling interval dt_i (run_linear_bond.dt_grid: linspace(0.001, 0.1, 20), then
# linspace(0.1, 0.2, 20)[1:]) with its 20 training windows: NG-RC (quadratic library, k = 2 delays) and TN-NG-RC
# started exactly at it, then trained (SGD on the cores in float32 on the GPU, exact ridge readout, at most 1500
# rounds), both run freely for 40 t.u.
#     i = 0 ... 19   ->  ../L63-data/cluster_results_tnngrc_0.0_to_0.1/
#     i = 20 ... 38  ->  ../L63-data/cluster_results_tnngrc_0.1_to_0.2/
# The truth is solve_ivp's RK45 at its default tolerance (as in the NG-RC article), integrated per case; it
# differs between machines, so the stored test truth is the reference.  Cases already on disk are skipped, so the
# same command finishes an interrupted run; no case starts in the last 30 min and training stops 10 min before the
# end of the job.  PY: a python with numpy, scipy and CUDA torch.
#SBATCH --job-name=l63
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/l63_%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")}"
PY=${PY:-python3}
I=${SLURM_ARRAY_TASK_ID:?submit as an array job: sbatch --array=0-38 job.sh}
if (( I < 20 )); then OUT=../L63-data/cluster_results_tnngrc_0.0_to_0.1; else OUT=../L63-data/cluster_results_tnngrc_0.1_to_0.2; fi
BUDGET=$(( 86400 - 600 ))                       # the --time above, less 10 min
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "host=$(hostname) task=$I out=$OUT start=$(date '+%F %T')"
"$PY" run_linear_bond.py --check --device cuda | tail -3
"$PY" run_linear_bond.py --group "$I" --workers 10 --device cuda --max-rounds 1500 --a-dtype float32 \
    --skip-existing --time-budget "$BUDGET" --outdir "$OUT"
echo "end=$(date '+%F %T')"
