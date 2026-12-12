# Decomposition of long-term observational time series

Code and numerical results accompanying the article *Decomposition of long-term observational time series: Towards a reference-free evaluation of external forcing impacts in complex systems*.

The study compares inverse Cholesky decomposition (ICD) and non-parametric Bayesian networks (NPBN) for climate correction of synthetic and observational tree-ring width (TRW) series.

## Notebooks

| Notebook | Purpose |
| --- | --- |
| `examples/ICD_Synt.ipynb` | Synthetic experiments: ICD and Re-ICD |
| `examples/NPBN_Synt.ipynb` | Synthetic experiments: NPBN and Re-NPBN |
| `examples/ICD_Obs.ipynb` | Observational experiments: ICD and Re-ICD |
| `examples/NPBN_Obs.ipynb` | Observational experiments: NPBN |
| `examples/Figures.ipynb` | Main figures (1–8) |
| `examples/Supplementary_Figures.ipynb` | Supplementary figures (S1–S10) |

Python modules are provided in `src/`. NOAA nClimDiv temperature and precipitation data are stored in `climdiv_data/`. The DMJ and EFK tree-ring datasets are obtained from the R package `dfoliatR`.

## Local installation and execution

### Initial setup

Install Miniforge and open a terminal with Conda initialized. From the repository root, run:

```sh
conda env create -f binder/environment.yml
conda activate trwpy
Rscript -e "install.packages('dfoliatR', repos='https://cloud.r-project.org')"
cd examples
jupyter lab
```

The environment file defines `PYTHONUTF8=1`, which is set automatically upon each activation of `trwpy`, including on Windows.

The environment specifies Python 3.11.13, R 4.4.3, and rpy2 3.6.4. Other dependencies are listed in `binder/environment.yml`. The numerical experiments reported in the article used `dfoliatR` version 0.3.0. Other versions of `dfoliatR` have not been verified and may affect reproducibility.

### Subsequent launches

Once the environment has been installed, run the following commands from the repository root:

```sh
conda activate trwpy
cd examples
jupyter lab
```

Use the Python 3 (ipykernel) kernel from the `trwpy` environment.

## Reproducing the results

### Figures

The `results/` directory contains the numerical results (NPZ) and figures (PDF) accompanying the article. Run `Figures.ipynb` and `Supplementary_Figures.ipynb` from `examples/` to regenerate the figures from the supplied numerical results without repeating the experiments. The generated PDFs are saved in `results/`.

### Numerical experiments

To repeat the experiments, run the corresponding method-specific notebooks. For observational experiments, set `SITE` to `DMJ` or `EFK` and execute the notebook separately for each site.

By default, `SAVE_OUTPUTS = False` preserves the supplied NPZ files. Set this parameter to `True` to save newly computed results. Numerical results from repeated NPBN experiments may differ from the supplied results because inference involves sampling. Existing notebook outputs are retained from previous executions.

## Binder

[![Binder](https://mybinder.org/badge_logo.svg)](https://2i2c.mybinder.org/v2/gh/AlexBasmanov/inverse_Cholesky_transform/main?urlpath=lab/tree/examples/ICD_Obs.ipynb)

The Binder environment is defined in `binder/environment.yml`. The R package `dfoliatR` is installed automatically by `binder/postBuild`. All notebooks are accessible in `examples/` through the JupyterLab file browser.

## License

Project code is distributed under the MIT License (see `LICENSE`). Third-party datasets and packages retain their original terms.
