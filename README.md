# Chemometric data analysis tutorials

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/Gscorreia89/chemometrics-tutorials/master)

This repository contains a series of tutorials on multivariate analysis of metabolic profiling datasets: 
 - Import, scaling & normalisation.ipynb: Introduction to normalisation, scaling and data transformations. [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Gscorreia89/chemometrics-tutorials/blob/master/Import%2C%20scaling%20%26%20normalisation.ipynb) [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/Gscorreia89/chemometrics-tutorials/blob/master/marimo_notebooks/import_scaling_normalisation.py)
 - Multivariate Analysis - PCA.ipynb: Multivariate chemometric analysis using Principal Component Analysis. [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Gscorreia89/chemometrics-tutorials/blob/master/Multivariate%20Analysis%20-%20PCA.ipynb) [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/Gscorreia89/chemometrics-tutorials/blob/master/marimo_notebooks/multivariate_analysis_pca.py)
 - Multivariate Analysis - Supervised Analysis with PLS-DA.ipynb: Discrimination of 2 classes with PLS-DA. [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Gscorreia89/chemometrics-tutorials/blob/master/Multivariate%20Analysis%20-%20Supervised%20Analysis%20with%20PLS-DA.ipynb) [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/Gscorreia89/chemometrics-tutorials/blob/master/marimo_notebooks/multivariate_analysis_plsda.py)
 - Univariate Analysis.ipynb: Univariate analysis with linear models [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Gscorreia89/chemometrics-tutorials/blob/master/Univariate%20Analysis.ipynb) [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/Gscorreia89/chemometrics-tutorials/blob/master/marimo_notebooks/univariate_analysis.py)
 - Power Analysis.ipynb: Power and sample size calculations by simulation, for univariate analysis and PLS-DA. [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Gscorreia89/chemometrics-tutorials/blob/master/Power%20Analysis.ipynb) [![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/Gscorreia89/chemometrics-tutorials/blob/master/marimo_notebooks/power_analysis_tutorial.py)
 
To run these tutorials download the contents of this repository and run the Jupyter Notebooks. Alternatively, these can be run on the browser via Binder, by clicking on the sticker above (subject to load on the Binder servers). 

Each notebook can also be opened in Google Colab with the "Open in Colab" sticker next to its name. Colab only opens the notebook itself, so before running it add a new cell at the top with the following lines, to download the data and install the packages which are not available in Colab by default:

    !git clone https://github.com/Gscorreia89/chemometrics-tutorials.git
    %cd chemometrics-tutorials
    !pip install pyChemometrics
    !pip install git+https://github.com/Gscorreia89/power-analysis-simulations.git

The last line is only required for the *Power Analysis* notebook.

A [marimo](https://marimo.io) version of each notebook is available in the `marimo_notebooks` folder, and can be opened in molab with the "Open in molab" sticker. To run them locally, install marimo (`pip install marimo`) and, from the main folder of the repository, run for example:

    marimo edit marimo_notebooks/multivariate_analysis_pca.py

The marimo notebooks are generated from the Jupyter notebooks with the `marimo_notebooks/convert_from_jupyter.py` script. They read the data from the `data` folder when it is available, and otherwise directly from this GitHub repository.

All the data required to run these notebooks is provided on the 'data' folder. The dataset used in this tutorial comes from the following publication:
- Blaise, Benjamin J. et al. “Metabotyping of Caenorhabditis elegans reveals latent phenotypes.” Proceedings of the National Academy of Sciences of the United States of America 104 50 (2007): 19808-12 .

It is a set of 139 proton high-resolution magic angle spinning NMR spectroscopy (1H HR-MAS NMR) spectra from 
C. elegans nematodes. There are two main biological sources of variation in the dataset:
- Genotype (1: wild-type, 2: *sod-2* mutants)
- Age/life stage (1: younger L2 worms, 2: L4 worms)


## Installation instructions:
To run these tutorials, first download and install the latest Anaconda Python 3.x distribution available. 
The following packages also need to be installed:
 - plotly: Available via conda (open an Anaconda prompt and type "conda install plotly")
After installing plotly, either clone this repository or download as .zip file. Access the notebooks contents via the Jupyter notebook environment. 

The *Import, scaling & normalisation*, *Multivariate Analysis - PCA* and *Multivariate Analysis - Supervised Analysis with PLS-DA* notebooks use the [pyChemometrics](https://github.com/Gscorreia89/pyChemometrics) package (version 0.14 or later, which requires Python 3.12 or later). It must be installed in the Python environment used to run the notebooks, from PyPI:

    pip install pyChemometrics

The *Power Analysis* notebook uses pyChemometrics and the [power-simulator](https://github.com/Gscorreia89/power-analysis-simulations) package (version 0.2 or later). It is not yet available on PyPI, and is installed from its GitHub repository:

    pip install git+https://github.com/Gscorreia89/power-analysis-simulations.git

The *Univariate Analysis* notebook does not use either of these packages.

For more information on how to use Jupyter notebooks see [Using the Jupyter notebook](https://docs.anaconda.com/ae-notebooks/user-guide/basic-tasks/apps/jupyter/)

