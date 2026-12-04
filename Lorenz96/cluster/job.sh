#!/bin/bash
# Lorenz 96: the SLURM job that computes ../L96-data, the data of ../Lorenz96_TN_NGRC_Analysis.ipynb.
#
#     cd Lorenz96/cluster && mkdir -p logs && sbatch --array=0-121%8 job.sh
#     bash job.sh --list                    # the grids, their results folders and array tasks
#
# One driver, run_field_delay.py (k = 2 delays, tau = 0.25, velocity target, RK45 free runs of the learned delay
# equation): NG-RC (A), the uniform TN-NG-RC ring (C) and the non-uniform ring (B), from a local start, by geodesic
# Levenberg-Marquardt.  Each grid below is one study and writes one results folder; the array runs them all, task
# by task (the offsets of the table).  Within a grid, array task j runs every NT-th case (the heaviest first) as W
# processes on the GPU; how the cases are spread does not change them.  Every grid integrates its trajectories once
# into <folder>/truth (RK45, rtol = atol = 1e-12).  Cases already on disk are skipped, so the same command finishes
# an interrupted run; no case starts in the last 30 min of the job.  PY: a python with numpy, scipy and CUDA torch.
# main and adjacent set L96_JAC_MEM_N512 (the bytes of one Jacobian chunk at N = 512, tnngrc_local_model.DRing.jacobian)
# so that N = 512 is cut into the chunks of 544 samples their data were computed with (every other N keeps the
# default): the chunking changes the GPU round-off, and so the trained ring in its last digits.
#
#   grid            figure(s) of the notebook
#   main            2, 4         S = 1000, N = 6 ... 512, 20 windows
#   adjacent        1, 3         the same with the training states ending at the free-run start, N = 6, 14, 512
#   samples         5, 6         NG-RC and the uniform ring (least-squares start) against S = 100 ... 1500
#   samples_low     5, 6         the same at S = 10 ... 99
#   samples_nu      6            the non-uniform ring, S = 10 ... 1500
#   samples_rand    6            the uniform ring from a random readout, S = 10 ... 1500
#   thr_small       5            the training-size edge of the uniform ring, chi = 16, 24 at N = 8, 16
#   thr_small_low   5            the same below 0.5 P / N, chi = 24 at N = 8
#   thr_large       5            the edges of NG-RC and of the uniform ring chi = 8, 16, 24 at N = 32
#   fixS_AB         7            S = 100: NG-RC and the non-uniform ring, N = 4 ... 128, 10 windows
#   fixS_big        7            S = 100: NG-RC at N = 256, 512
#   fixS_rand       7            S = 100: the uniform ring from a random readout, N = 4 ... 512
#   fixS_huge_rand  7            S = 100: NG-RC and the uniform ring (random readout) at N = 1024, 2048
#SBATCH --job-name=l96
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/l96_%A_%a.out
set -euo pipefail
W10=0,1,2,3,4,5,6,7,8,9
GRIDS=(main adjacent samples samples_low samples_nu samples_rand thr_small thr_small_low thr_large fixS_AB fixS_big
       fixS_rand fixS_huge_rand)
grid_of() {     # grid -> OUT (results folder in ../L96-data), NT (array tasks), W (workers a task), ENV (the grid)
    case $1 in
    main)           OUT=cluster_results_main;           NT=16; W=4;  ENV="L96_JAC_MEM_N512=4.638e9" ;;
    adjacent)       OUT=cluster_results_adjacent;       NT=5;  W=4;  ENV="L96_DELAY_GRID=adjacent L96_JAC_MEM_N512=4.638e9" ;;
    samples)        OUT=cluster_results_samples;        NT=16; W=8;  ENV="L96_DELAY_GRID=samples L96_WINDOWS=0,1,2,3,4" ;;
    samples_low)    OUT=cluster_results_samples_low;    NT=8;  W=8;  ENV="L96_DELAY_GRID=samples_low L96_WINDOWS=0,1,2,3,4" ;;
    samples_nu)     OUT=cluster_results_samples_nu;     NT=24; W=6;  ENV="L96_DELAY_GRID=samples_nu L96_WINDOWS=0,1,2,3,4" ;;
    samples_rand)   OUT=cluster_results_samples_rand;   NT=8;  W=10; ENV="L96_DELAY_GRID=samples_nu L96_MODELS=C L96_INIT_READOUT=rand L96_WINDOWS=0,1,2,3,4" ;;
    thr_small)      OUT=cluster_results_thr_small;      NT=4;  W=6;  ENV="L96_DELAY_GRID=thresholds L96_THR_PART=small" ;;
    thr_small_low)  OUT=cluster_results_thr_small_low;  NT=1;  W=3;  ENV="L96_DELAY_GRID=thresholds L96_THR_PART=small L96_THR_F_C=0.25,0.35,0.42 L96_THR_ONLY=C24_N8" ;;
    thr_large)      OUT=cluster_results_thr_large;      NT=4;  W=4;  ENV="L96_DELAY_GRID=thresholds L96_THR_PART=large L96_NWIN=5 L96_THR_ONLY=A_N32,C8_N32,C16_N32,C24_N32" ;;
    fixS_AB)        OUT=cluster_results_fixS_AB;        NT=10; W=12; ENV="L96_DELAY_GRID=fixedS L96_FIX_MODELS=A,B L96_FIX_N=4,5,6,7,8,10,12,14,16,32,64,128 L96_FIX_B_MAX_N=128 L96_FIX_WINDOWS=$W10" ;;
    fixS_big)       OUT=cluster_results_fixS_big;       NT=10; W=2;  ENV="L96_DELAY_GRID=fixedS L96_FIX_MODELS=A,C L96_FIX_N=256,512 L96_FIX_WINDOWS=$W10" ;;
    fixS_rand)      OUT=cluster_results_fixS_rand;      NT=8;  W=6;  ENV="L96_DELAY_GRID=fixedS L96_FIX_MODELS=C L96_INIT_READOUT=rand L96_FIX_N=4,5,6,7,8,10,12,14,16,32,64,128,256,512 L96_FIX_WINDOWS=$W10" ;;
    fixS_huge_rand) OUT=cluster_results_fixS_huge_rand; NT=8;  W=2;  ENV="L96_DELAY_GRID=fixedS L96_FIX_MODELS=A,C L96_INIT_READOUT=rand L96_FIX_N=1024,2048 L96_FIX_WINDOWS=$W10" ;;
    *) echo "unknown grid $1" >&2; return 1 ;;
    esac
}
cd "${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")}"
if [[ ${1:-} == --list ]]; then
    k=0
    for g in "${GRIDS[@]}"; do grid_of "$g"; printf '%-15s tasks %3d-%-3d  ../L96-data/%s\n' "$g" $k $(( k + NT - 1 )) "$OUT"; k=$(( k + NT )); done
    echo "total: $k array tasks (--array=0-$(( k - 1 )))"
    exit 0
fi
I=${SLURM_ARRAY_TASK_ID:?submit as an array job: sbatch --array=0-121%8 job.sh}
k=$I
for g in "${GRIDS[@]}"; do grid_of "$g"; (( k < NT )) && break; k=$(( k - NT )); done
(( k < NT )) || { echo "array task $I beyond the table (bash job.sh --list)" >&2; exit 1; }
PY=${PY:-python3}
BUDGET=$(( 86400 - 600 ))                       # the --time above, less 10 min
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ -n $ENV ]]; then export $ENV; fi
echo "host=$(hostname) array task $I = grid $g task $k/$NT, $W workers, out ../L96-data/$OUT, settings: ${ENV:-default}" \
     "start=$(date '+%F %T')"
"$PY" run_field_delay.py --check --device cuda | tail -1
"$PY" run_field_delay.py --task "$k" --ntasks "$NT" --workers "$W" --device cuda --skip-existing \
    --time-budget "$BUDGET" --outdir "../L96-data/$OUT"
echo "end=$(date '+%F %T')"
