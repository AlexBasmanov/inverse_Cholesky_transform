# inverse_Cholesky_transform

Reference-free climate correction of tree-ring width series using inverse Cholesky transform and Bayesian networks.

# Reproducible experiments

- `examples/Bootstrap.ipynb` — installs missing Python packages from inside Jupyter
- `examples/Real.ipynb` — real-data comparison for DMJ and EFK tree-ring datasets
- `examples/Synthetics.ipynb` — synthetic experiment with known intervention signal

The corresponding Python scripts are stored in:

- `scripts/Bootstrap.py`
- `scripts/Real.py`
- `scripts/Synthetics.py`

**Recommended Python:** 3.11.x (tested with 3.11.13)

# Launch in Binder

Bootstrap:  
[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/AlexBasmanov/inverse_Cholesky_transform/HEAD?labpath=examples%2FBootstrap.ipynb)

Real-data experiment:  
[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/AlexBasmanov/inverse_Cholesky_transform/HEAD?labpath=examples%2FReal.ipynb)

Synthetic experiment:  
[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/AlexBasmanov/inverse_Cholesky_transform/HEAD?labpath=examples%2FSynthetics.ipynb)

# Quick Start — Miniforge Promp:

conda create -n trwpy python=3.11.13

conda activate trwpy

conda install -c conda-forge jupyterlab

**You can skip this if you use Bootstrap later**

pip install numpy pandas matplotlib scipy py-banshee psutil tqdm sympy filterpy pybind11

pip install --no-deps FluctuationAnalysisTools

**Start JupyterLab**

jupyter lab
