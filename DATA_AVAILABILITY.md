# Data availability

All data of the article are synthetic: trajectories integrated from the equations of Lorenz 63, the double-scroll
circuit and Lorenz 96, and the NG-RC and TN-NG-RC models fitted to them. No external, measured or third-party data
is used.

**Archive.** The data are not in the git repository. The three data folders are archived on Zenodo,
https://doi.org/10.5281/zenodo.24830191 (Khosrojerdi and Žunkovič, version v1.0, 2026), as `L63-data.zip`, `DS-data.zip` and
`L96-data.zip` (936 MB in all, 4.4 GB unpacked; their MD5 checksums are in the record's `MD5SUMS.txt`). These are
the runs the figures of the article were made from. The data are licensed CC BY 4.0 (use them freely, citing the
article and the record); the code is MIT.

```bash
python download_data.py          # all three; or only some: python download_data.py L63 DS L96
```

`download_data.py` (standard library only) checks each archive's MD5 and unpacks it at the repository root, so every
folder lands where its notebook reads it. By hand: download the archives from the record and unzip them at the root
(each stores paths relative to it, e.g. `Lorenz63/L63-data/...`).

| Experiment | Data folder | Computed by | Read by |
|---|---|---|---|
| Lorenz 63 | `Lorenz63/L63-data/` (160 MB): `cluster_results_tnngrc_0.0_to_0.1/` and `..._0.1_to_0.2/`, 780 cases (39 sampling intervals × 20 windows) | `Lorenz63/cluster/job.sh` (`run_linear_bond.py`) | `Lorenz63/Lorenz63_TNNGRC_Analysis.ipynb` |
| Double scroll | `DoubleScroll/DS-data/` (3.9 GB): `truth.npz` (the trajectory), `cluster_results_tnngrc/` and `cluster_results_cubic_ngrc/`, 400 cases each (20 delay depths × 20 windows) | `DoubleScroll/cluster/job.sh` (`run_linear_bond.py`, `run_cubic_ngrc.py`) | `DoubleScroll/DoubleScroll_TN_NGRC_Analysis.ipynb` |
| Lorenz 96 | `Lorenz96/L96-data/` (390 MB): 13 results folders, one per grid of the job, and `lyapunov_max_l96.json` | `Lorenz96/cluster/job.sh` (`run_field_delay.py`) | `Lorenz96/Lorenz96_TN_NGRC_Analysis.ipynb` |

**Contents.** A results folder holds one `.json` per case (settings, ridge, training history summary, valid
prediction times), the `.npz` arrays its notebook reads (free runs, test truth, trained cores and readouts), and the
run's `config.json`, which fixes the protocol: a rerun into the same folder must reproduce it. The double scroll's
`.npz` also hold the matrix $M$ of every case (up to 35 MB at $k = 20$).

**Recomputing.** `job.sh` of each experiment is the one SLURM array job that computed its folders; the array range is
in its header, and a resubmission skips the cases on disk. The models are `src/ngrc_model.py`, `src/tnngrc_model.py`
(Lorenz 63, double scroll) and `src/tnngrc_local_model.py` (Lorenz 96).

**Determinism.** The protocols are deterministic: the trajectories, the walk-forward ridge selection and the seeds of
the mini-batch orders and of the local start are fixed by each case. Two effects make a rerun agree with the stored
runs statistically rather than bit for bit: the Lorenz 63 truth (RK45 at its default tolerance, as in the NG-RC
article) and the Lorenz 96 truth (RK45, rtol = atol = 1e-12) are integrated on the cluster node and differ between
machine types after tens of time units, and the TN-NG-RC training runs in float32 on GPUs. The double scroll reads its
stored trajectory and is never integrated again. The notebooks never re-integrate a stored truth.
