# TN-NG-RC in one page

**The idea.** NG-RC forecasts a dynamical system with a *fixed* polynomial library of a short delay window and a
linear ridge readout. TN-NG-RC writes that library as the environment of a ring of tensor cores. The cores are the
features, so the features can be trained.

![TN-NG-RC](algorithm.png)

Each variable's delay window $x^i_t, \dots, x^i_{t-k}$ is lifted site by site by a local map $\phi$ and contracted with
the cores $A^i_l$ into a block $M^i$. The blocks close into a ring, and output $i$ reads the ring opened at its own
block: $\hat y^i_t = \mathrm{Tr}(B^i E_i)$, $E_i = M^i M^{i+1} \cdots M^{i-1}$.

**One model, two starts.**

| | NG-RC start: `src/tnngrc_model.py` | local start: `src/tnngrc_local_model.py` |
|---|---|---|
| use it when | NG-RC's library fits the data | NG-RC has more features than training states |
| start | the exact construction: TN-NG-RC **is** the quadratic NG-RC (local map $(1, z, z^2)$, bond dimension $d + 2$) | a local map plus noise, random readout |
| train | SGD on the cores + exact ridge readout, on NG-RC's own objective | geodesic Levenberg–Marquardt on cores and readout, velocity target |
| size | grows with the window | uniform ring: one core per delay slot, shared by all variables: 448 parameters at any $N$ |

**What it buys** (valid prediction time, $\theta = 0.4$):

- **Lorenz 63**, sampling interval $\Delta t = 0.001 \dots 0.2$, 780 cases: NG-RC 1.35 t.u., TN-NG-RC 3.13 t.u.;
  at $\Delta t = 0.06 \dots 0.1$: 0.63 against 4.08 t.u.
- **Double scroll**, delay depth $k = 1 \dots 20$, 400 cases: quadratic NG-RC 4.95 t.u., TN-NG-RC 34.59 t.u.
  (the NG-RC article's cubic library: 36.87 t.u.).
- **Lorenz 96**, $N = 5 \dots 1024$ variables from 100 training states: NG-RC fails from $N = 6$; the uniform ring
  forecasts at every $N$ (about 6–12 Lyapunov times) and trains from about $P/N$ states ($S = 70$ at $N = 8$, 36 at
  $N = 16$, against NG-RC's 325 and 1225).

## The repository

```
src/                                   the models, three files
  ngrc_model.py                        NG-RC: quadratic and odd cubic libraries; Library / KLib (Lorenz 96)
  tnngrc_model.py                      TN-NG-RC started at NG-RC
  tnngrc_local_model.py                TN-NG-RC from a local start (uniform and non-uniform rings, LM)
Lorenz63/
  Lorenz63_TNNGRC_Analysis.ipynb       every figure and number of the experiment
  cluster/  run_linear_bond.py  job.sh the driver and the one SLURM job that computed the data
  L63-data/  L63_figures/              what the notebook reads, what it writes
DoubleScroll/
  DoubleScroll_TN_NGRC_Analysis.ipynb
  cluster/  run_linear_bond.py  run_cubic_ngrc.py  job.sh
  DS-data/  DoubleScroll_figures/
Lorenz96/
  Lorenz96_TN_NGRC_Analysis.ipynb
  cluster/  run_field_delay.py  job.sh
  L96-data/  L96-figures/
Methodology/                           this page and the algorithm figure
download_data.py                       fetches the three data folders from Zenodo
```

The data folders are not in git: `python download_data.py` fetches them from Zenodo (https://doi.org/10.5281/zenodo.24830191).
Every data folder holds only what its notebook reads: one JSON per case (settings, scores), the arrays it plots
(`.npz`), and the `config.json` of each run. `job.sh` writes exactly these results folders
(`cd <Experiment>/cluster && mkdir -p logs && sbatch --array=... job.sh`; the array range is in its header).
