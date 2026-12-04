# Next Generation Reservoir Computing with Learnable Tensor Network Features

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24830191.svg)](https://doi.org/10.5281/zenodo.24830191)

Code and data of the article by Mehran Khosrojerdi and Bojan Žunkovič (Department of Computer and Information
Science, University of Ljubljana).

TN-NG-RC turns the fixed polynomial library of next-generation reservoir computing (NG-RC) into the trainable cores
of a tensor-network ring: started exactly at NG-RC, or from a local start where NG-RC runs out of training data.

<p align="center"><img src="Methodology/algorithm.png" alt="TN-NG-RC: delay windows lifted site by site, contracted into blocks, closed into a ring read out by Tr(B E)" width="90%"></p>

**→ [Methodology/README.md](Methodology/README.md): the method in one page, the results at a glance and the map of
the repository.**

## Run the analyses

The data are not in this repository: they are on Zenodo, [doi:10.5281/zenodo.24830191](https://doi.org/10.5281/zenodo.24830191) (CC BY 4.0).
`download_data.py` downloads the three archives (936 MB), checks their MD5 and unpacks them where the notebooks read
them (4.4 GB):

```bash
pip install -r requirements.txt
python download_data.py          # or only some experiments: python download_data.py L63 DS
jupyter lab
```

Open `Lorenz63/Lorenz63_TNNGRC_Analysis.ipynb`, `DoubleScroll/DoubleScroll_TN_NGRC_Analysis.ipynb` or
`Lorenz96/Lorenz96_TN_NGRC_Analysis.ipynb`. Each notebook reads only its own data folder (`L63-data/`, `DS-data/`,
`L96-data/`) and writes its figures (`L63_figures/`, `DoubleScroll_figures/`, `L96-figures/`).

## Recompute the data (SLURM, GPUs)

```bash
cd Lorenz63/cluster     && mkdir -p logs && sbatch --array=0-38 job.sh
cd DoubleScroll/cluster && mkdir -p logs && sbatch --array=0-19 job.sh
cd Lorenz96/cluster     && mkdir -p logs && sbatch --array=0-121%8 job.sh
```

One job per experiment; it writes exactly the results folders of that experiment's data folder (see
[DATA_AVAILABILITY.md](DATA_AVAILABILITY.md)). The models are the three files of `src/`.

## Cite, license

[CITATION.cff](CITATION.cff) · data: [doi:10.5281/zenodo.24830191](https://doi.org/10.5281/zenodo.24830191), CC BY 4.0 · code: MIT License ([LICENSE](LICENSE))
