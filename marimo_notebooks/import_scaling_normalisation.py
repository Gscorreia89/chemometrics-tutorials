# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "numpy>=2.0",
#     "pandas>=2.2.3",
#     "matplotlib>=3.9",
#     "plotly>=6",
#     "pyChemometrics>=0.14",
# ]
# ///
# Generated from "Import, scaling & normalisation.ipynb" with convert_from_jupyter.py: do not edit directly.

import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Importing data, scaling and normalisation
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This notebook is intended as an introduction to some of the basic functionality of Jupyter Notebooks used throughout this set of tutorials. First, we demonstrate how to import external packages, read the raw study data and configure the plotting interface.

    We also demonstrate how to perform Probabilistic Quotient Normalisation, apply different types of scaling to the data matrix and visualise their impact on the raw data matrix and interpretation.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Package/code import and environment set up
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The following cell imports the various necessary python packages. This cell is run at the beginning of each notebook.
    """)


@app.cell
def _():
    import numpy as np
    import matplotlib.pyplot as plt
    import pandas as pds
    import plotly.graph_objects as go

    return go, np, pds, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The PCA and PLS/PLS-DA models used in these tutorial notebooks are provided by the **pyChemometrics** python package, which must be installed before running them (version 0.14 or later, see the README). As an example, the next cell imports the *pyChemometrics* scaler and PCA objects. The syntax and functions of these objects will be explained throughout the tutorials.
    """)


@app.cell
def _():
    # Example import
    from pyChemometrics import ChemometricsPCA, ChemometricsScaler

    # Other available objects
    # 1) ChemometricsPLS
    # 2) ChemometricsPLSDA
    # 3) ChemometricsPLS_Logistic
    # 4) ChemometricsPLS_LDA
    # 5) ChemometricsRobustScaler
    # 6) ChemometricsGLog
    return (ChemometricsScaler,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Import data and plot

    The following cell imports the NMR intensity matrix and chemical shift range $\delta$ (*x-axis*), in part-per-million (ppm). We also import another matrix (Y), which contains metadata for each observation.

    ### Metadata
    Y1 (first column of Y matrix) - represents the genotype (1: wild-type, 2: *sod-2* mutants, in original Y data matrix)

    Y2 (second column of Y matrix) - represents the age (1: younger L2 worms, 2: L4 worms, in original Y data matrix)
    """)


@app.cell
def _():
    # Location of the data files: the 'data' folder of the repository if it is available,
    # otherwise the files are read directly from the GitHub repository
    import os

    if os.path.isdir("./data"):
        data_dir = "./data/"
    elif os.path.isdir("../data"):
        data_dir = "../data/"
    else:
        data_dir = "https://raw.githubusercontent.com/Gscorreia89/chemometrics-tutorials/master/data/"
    return (data_dir,)


@app.cell
def _(data_dir, np, pds):
    X = np.genfromtxt(data_dir + "X_spectra.csv", delimiter=',', dtype=None)
    Y = pds.read_csv(data_dir + "worm_yvars.csv",delimiter=',',dtype=None, header=None)
    ppm = np.genfromtxt(data_dir + "ppm.csv", delimiter=',', dtype=None)

    # Use pandas Categorical type to generate the dummy encoding of the Y vector (0 and 1) 
    Y1 = pds.Categorical(Y.iloc[:, 0]).codes
    Y2 = pds.Categorical(Y.iloc[:, 1]).codes

    print('The X matrix contains {0} rows (observations/samples) and {1} columns (variables)'.format(X.shape[0], X.shape[1]))
    return X, Y1, Y2, ppm


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Note**: To apply the analyses exemplified in this notebook to any other dataset, just modify the cell above to import the data matrices and vectors X and Y from any other source file.

    The expected data types and formatting for **X** and **Y** are:

       **X**: Any data matrix with n rows (observations/samples) and p columns (variables/features). The matrix should be provided as a [numpy.ndarray](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html) object, with 2 dimensions, and with shape = (n, p). We recommend using the *numpy* function [numpy.genfromtxt](https://numpy.org/devdocs/reference/generated/numpy.genfromtxt.html) or the *pandas* [pandas.read_csv](https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.read_csv.html) function to read the data from a text file. When using the *pandas.read_csv* function, extract the data matrix as a *numpy.ndarray* from the pandas.DataFrame object using the `.values` attribute.
    ```
    X_DataFrame = pds.read_csv("./data/X_spectra.csv", header=None)
    X = X_DataFrame.values
    ```

       **Y** vectors: Each **Y** vector should be a 1-dimensional [numpy.ndarray](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html) object, with a number and ordering of elements matching the rows in **X**. For continuous variables, any regular *numpy.ndarray* with a data type of `int` (integers only) or `float` can be used.
       ```
       Y_continuous = numpy.array([23.4, 24, 0.3, -1.23], dtype='float')
       ```
    To encode binary class labels, a *numpy.ndarray* of dtype `int`, with 0 and 1 as labels (e.g., 0 = Control, 1 = Case) must be used. The way in which classes are encoded will affect the model interpretation: the class labelled as 1 is used as the "positive/case" class by the *pyChemometrics* objects.

       In the example above, we used the *pandas* [Categorical](https://pandas.pydata.org/pandas-docs/stable/user_guide/categorical.html) datatype to handle the conversion of the original numerical values (1, 2) to the required (0, 1) labels. After converting a column to a `Categorical` datatype, the `.codes` attribute returns a vector with the same length of the original Y, but where each value is replaced by their integer (`int`) code. The correspondence between code and category can be inspected with the `categories` attribute. The order of the labels in `.codes` is the same as the order of the `categories` attribute (i.e. 0 is the first element in `categories`, 1 the second and so on).
       ```
       Y1 = pds.Categorical(Y.iloc[:, 0])
       Y1.codes # The numerical label
       Y1.categories # Original text or numerical description of the category
       ```
       [get_dummies](https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.get_dummies.html) is another helpful function to perform dummy (0-1) encoding of variables.

    The *pyChemometrics* objects also accept a pandas.DataFrame directly. The results are still returned as *numpy.ndarray*, with samples and variables in the same order as the input.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Plot the raw data
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The plot in the next cell displays the raw NMR data. The X axis corresponds to the chemical shift in $\delta_H$ ppm (part-per-million). The TSP chemical shift reference and the water peak region ($\delta_H$ 5-4.6 ppm) have been previously removed, as these regions are not biologically informative. Since this is an NMR spectroscopy dataset we follow the convention of presenting the $\delta$ppm scale with 0 on the right of the axis.
    """)


@app.cell
def _(X, plt, ppm):
    plt.figure()
    plt.plot(ppm, X.T)
    plt.title("Raw data")
    plt.xlabel(r"$\delta_H$ in ppm")
    plt.ylabel("Intensity (a.u.)")
    plt.gca().invert_xaxis()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The raw data can also be explored in an interactive plot, made with the *plotly* package. Drag over a region of the spectrum to zoom into it (double-click to reset), and hover over a line to see the chemical shift and the intensity. Click on a sample in the legend to hide or show it, and double-click to show only that sample.

    To keep the plot responsive only some of the spectra of each group (genotype and age combination) are drawn. Increase `n_per_group` to see more.
    """)


@app.cell
def _(X, Y1, Y2, go, np, ppm):
    # Number of spectra to draw from each group
    n_per_group = 5
    groups = [(0, 0, 'Wild-type, L2', 'steelblue'), (0, 1, 'Wild-type, L4', 'navy'), (1, 0, 'sod-2 mutant, L2', 'salmon'), (1, 1, 'sod-2 mutant, L4', 'firebrick')]
    _fig = go.Figure()
    for _genotype, _age, _name, _colour in groups:
        for _sample in np.where((Y1 == _genotype) & (Y2 == _age))[0][:n_per_group]:
            _fig.add_trace(go.Scattergl(x=ppm, y=X[_sample, :], mode='lines', line=dict(color=_colour, width=1), name='{0} (row {1})'.format(_name, _sample), opacity=0.8, hovertemplate='ppm: %{x:.4f}<br>Intensity: %{y:.3g}'))
    _fig.update_layout(template='plotly_white', title='Raw data', xaxis_title='ppm', yaxis_title='Intensity (a.u.)', xaxis_autorange='reversed')
    _fig.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A single region of the spectrum can be compared across all the samples. The next cell plots all the spectra between two chemical shift values (`ppm_range`), coloured by genotype.
    """)


@app.cell
def _(X, Y1, go, np, ppm):
    # Region of the spectrum to plot
    ppm_range = (2.0, 2.2)
    region = (ppm >= ppm_range[0]) & (ppm <= ppm_range[1])
    _fig = go.Figure()
    for _genotype, _name, _colour in [(0, 'Wild-type', 'steelblue'), (1, 'sod-2 mutant', 'firebrick')]:
        for position, _sample in enumerate(np.where(Y1 == _genotype)[0]):
            _fig.add_trace(go.Scatter(x=ppm[region], y=X[_sample, region], mode='lines', line=dict(color=_colour, width=1), name=_name, legendgroup=_name, showlegend=position == 0, opacity=0.5, text=['Sample (row): {0}'.format(_sample)] * int(np.sum(region)), hovertemplate='%{text}<br>ppm: %{x:.4f}<br>Intensity: %{y:.3g}<extra></extra>'))
    _fig.update_layout(template='plotly_white', title='All spectra, {0} to {1} ppm'.format(*ppm_range), xaxis_title='ppm', yaxis_title='Intensity (a.u.)', xaxis_autorange='reversed')
    _fig.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Normalisation

    The main purpose of normalisation is to account for systematic experimental differences in the overall intensity of observations (rows of the data matrix) that can confound the analysis. For example, different amount of material per sample, urinary dilution or an instrumental intensity drift caused by a batch or run-order effect.

    One of the first decisions in the statistical analysis of metabolic profile data is whether or not to apply
    normalisation, and which method to use. Mathematically, normalisation procedures estimate and apply an individual scaling factor to each observation in the data matrix (row-wise scaling of the data matrix).

    Here we will demonstrate and use the Probabilistic Quotient Normalisation ([Dieterle et al. 2006](https://www.ncbi.nlm.nih.gov/pubmed/16808434)) method.

    The PQN algorithm requires the selection of a reference spectrum. A robust default choice is to select the median or mean spectrum as normalisation reference.
    """)


@app.cell
def _(X, np, plt, ppm):
    # Get reference median spectra
    median_spectra = np.median(X, axis=0)

    plt.figure()
    plt.title("Median Spectra")
    plt.xlabel(r"$\delta_H$ in ppm")
    plt.ylabel("Intensity (a.u.)")
    plt.plot(ppm, median_spectra)
    plt.gca().invert_xaxis()
    plt.show()
    return (median_spectra,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The interactive plot in the next cell shows the median spectrum together with the range of intensities in the dataset (the band between the 5th and the 95th percentiles of each variable).
    """)


@app.cell
def _(X, go, median_spectra, np, ppm):
    lower, upper = np.percentile(X, [5, 95], axis=0)
    _fig = go.Figure()
    _fig.add_trace(go.Scattergl(x=ppm, y=upper, mode='lines', line=dict(color='lightsteelblue', width=1), name='95th percentile', hovertemplate='ppm: %{x:.4f}<br>Intensity: %{y:.3g}'))
    _fig.add_trace(go.Scattergl(x=ppm, y=lower, mode='lines', line=dict(color='lightsteelblue', width=1), name='5th percentile', hovertemplate='ppm: %{x:.4f}<br>Intensity: %{y:.3g}'))
    _fig.add_trace(go.Scattergl(x=ppm, y=median_spectra, mode='lines', line=dict(color='navy', width=1.5), name='Median spectrum', hovertemplate='ppm: %{x:.4f}<br>Intensity: %{y:.3g}'))
    _fig.update_layout(template='plotly_white', title='Median spectrum and range of the dataset', xaxis_title='ppm', yaxis_title='Intensity (a.u.)', xaxis_autorange='reversed')
    _fig.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    After selecting a reference, each data point (variable) in each observation (row) is divided by the corresponding value of the same variable in the reference, to obtain a matrix of ratios to reference (*foldChangeMatrix*). The PQN coefficients (*pqn_coef*) corresponding to each observation are then estimated by taking the median across all variables row-wise. These coefficients are then used to normalise the data.
    """)


@app.cell
def _(X, median_spectra, np):
    # Calculate the ratio to the reference per variable for all spectra, to obtain a matrix of "fold changes"
    foldChangeMatrix = X / median_spectra[None, :]

    # Estimate the median fold change per row (spectrum), which is the PQN normalisation coefficient. 
    # We use the nanmedian function to automatically ignore NA's when estimating this factor
    pqn_coef = np.nanmedian(foldChangeMatrix, axis=1)

    # Normalise the spectra using the median ratio
    norm_X = X / pqn_coef[:, None]
    return foldChangeMatrix, norm_X, pqn_coef


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We can now plot the PQN coefficients, to assess the range of overall intensity/dilution/concentration ranges in the dataset which will be corrected by the normalisation procedure.

    In the next histogram, these have been re-expressed as a scaling factor, $\frac{1}{PQN coefficient}$, for ease of interpretation: values smaller than one represent samples with an overall intensity higher than the median which will be downscaled, and the opposite for samples with value above 1.
    """)


@app.cell
def _(foldChangeMatrix, plt, pqn_coef):
    plt.figure()
    plt.hist(1/pqn_coef, bins=25)
    plt.xlabel("1/PQN Coefficient")
    plt.ylabel('Counts')
    plt.title("Distribution of Normalisation factors")
    plt.show()

    # Distribution of the ratios to the reference for one sample. Its median is the PQN coefficient of the sample
    # Truncate extreme values to narrow histogram range
    sample_to_plot = 10
    idx_to_plot = ((foldChangeMatrix[sample_to_plot, :] <= 5) & (foldChangeMatrix[sample_to_plot, :] >= -5 ))

    plt.figure()
    plt.title('Fold change to reference for sample: {0}'.format(sample_to_plot))
    plt.xlabel("Fold Change to median")
    plt.ylabel("Counts")
    plt.hist(foldChangeMatrix[sample_to_plot, idx_to_plot], bins=100)
    plt.axvline(pqn_coef[sample_to_plot], color='r', linestyle='--', label='PQN coefficient')
    plt.legend()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In the interactive plot of the next cell each point is a sample. Hovering over a point shows its row number in the data matrix, so that the samples with the most extreme normalisation coefficients can be identified.
    """)


@app.cell
def _(Y1, Y2, go, np, pqn_coef):
    group_names = {(0, 0): 'Wild-type, L2', (0, 1): 'Wild-type, L4', (1, 0): 'sod-2 mutant, L2', (1, 1): 'sod-2 mutant, L4'}
    _fig = go.Figure()
    for (_genotype, _age), _name in group_names.items():
        samples = np.where((Y1 == _genotype) & (Y2 == _age))[0]
        _fig.add_trace(go.Scatter(x=samples, y=pqn_coef[samples], mode='markers', name=_name, hovertemplate='Sample (row): %{x}<br>PQN coefficient: %{y:.3f}'))
    _fig.add_hline(y=1, line_dash='dash', line_color='grey')
    _fig.update_layout(template='plotly_white', title='PQN coefficient of each sample', xaxis_title='Sample (row number)', yaxis_title='PQN coefficient')
    _fig.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We can now compare the original non-normalised data, plotted in blue, with the normalised spectra, in red.
    """)


@app.cell
def _(X, data_dir, norm_X, np, plt, ppm):
    _fig, ax = plt.subplots()
    # Only the first line of each set is given a label, to have one legend entry per set
    ax.plot(ppm, X.T, c='b', alpha=0.4, label=['Original'] + [None] * (X.shape[0] - 1))
    ax.plot(ppm, norm_X.T, c='r', alpha=0.4, label=['Normalised'] + [None] * (X.shape[0] - 1))
    ax.set_title('Normalised spectra')
    ax.set_xlabel('$\\delta_H$ in ppm')
    ax.set_ylabel('Intensity (a.u.)')
    ax.invert_xaxis()
    ax.legend()
    plt.show()
    if not data_dir.startswith('http'):
        np.savetxt(data_dir + 'X_norm.csv', norm_X, delimiter=',')


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The differences are easier to see in the interactive plot of the next cell, which shows the spectra with the largest and the smallest normalisation coefficient, before (dashed line) and after normalisation. Zoom into any peak to compare them.
    """)


@app.cell
def _(X, go, norm_X, np, ppm, pqn_coef):
    _fig = go.Figure()
    for _sample, _colour in [(np.argmax(pqn_coef), 'firebrick'), (np.argmin(pqn_coef), 'steelblue')]:
        _fig.add_trace(go.Scattergl(x=ppm, y=X[_sample, :], mode='lines', line=dict(color=_colour, width=1, dash='dash'), name='Sample {0} original'.format(_sample), hovertemplate='ppm: %{x:.4f}<br>Intensity: %{y:.3g}'))
        _fig.add_trace(go.Scattergl(x=ppm, y=norm_X[_sample, :], mode='lines', line=dict(color=_colour, width=1), name='Sample {0} normalised (coefficient = {1:.2f})'.format(_sample, pqn_coef[_sample]), hovertemplate='ppm: %{x:.4f}<br>Intensity: %{y:.3g}'))
    _fig.update_layout(template='plotly_white', title='Original and normalised spectra', xaxis_title='ppm', yaxis_title='Intensity (a.u.)', xaxis_autorange='reversed')
    _fig.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Note**: The spectra in this dataset (the *X_spectra.csv* file) had already been normalised to a constant total area (the intensities of each spectrum add up to 1), which is the usual first step before PQN. The other notebooks in this tutorial series use the data in *X_spectra.csv* directly. The PQN normalised data matrix is saved in the *X_norm.csv* file, and can be used in its place by changing the name of the file in the data import cell of each notebook.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Scaling

    The choice of scaling is an important parameter choice when modelling the data with PCA and PLS regression algorithms. The scaling parameter impacts on the predictive performance of the model, the trends recovered from the data and model interpretation (i.e., loading vectors).

    Scaling consists in dividing each variable (column of the data matrix) by a constant value. Variables with a higher intensity tend to have a higher variance. Since PCA and PLS maximise the recovery of variance and covariance, on non-scaled datasets the model will be biased towards features with higher signal intensity. Biologically, it is more reasonable to ensure all variables should be given equal weight independent of their signal intensity. Scaling the data matrix can remove this bias and enhance recovery of important trends from lower intensity signals.

    For more information about data scaling and transformation in metabolomics, we recommend [Berg et al. 2006](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC1534033/)

    The following 3 types of scaling choices are commonly used with multivariate PCA and PLS analyses:

    Mean centring (MC) = $\frac{X - \mu}{\sigma^{0}}$, *scale_power* = 0. Mean centre all variables and apply no scaling.

    Pareto scaling = $\frac{X - \mu}{\sigma^{1/2}}$, *scale_power* = 1/2. Mean centre all variables and divide each variable by the square root of its standard deviation ($\sigma$)

    Unit variance (UV) scaling = $\frac{X - \mu}{\sigma^{1}}$, *scale_power* = 1. Mean centre all variables and scale each variable by its standard deviation.

    In the *pyChemometrics.ChemometricsScaler* objects we use the *scale_power* argument to represent the exponent of standard deviation used in scaling.

    These three kinds of scaling are demonstrated below, followed by two other data transformation options, the logarithm and the square root transformation.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1) Mean-centring only (no scaling)

    Removal of the column-wise mean from the data matrix (each variable is recentred around its own mean). Mean centring is usually recommended, although it is not a hard requirement.

    We will apply the different scaling methods using the *pyChemometrics.ChemometricsScaler* object. We start by initialising a *ChemometricsScaler* object. The *fit* method extracts the scaling parameters (mean and standard deviation vectors) from a data matrix, while the *transform* method takes a data matrix as input and applies to it the scaling using the parameters estimated when the *fit* method was last used.
    """)


@app.cell
def _(ChemometricsScaler, norm_X):
    mc_scaler = ChemometricsScaler(scale_power=0)
    mc_scaler.fit(norm_X)
    mc_X = mc_scaler.transform(norm_X)
    return (mc_X,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In the next cell we plot the mean centred data matrix. The main features of the spectrum are still relatively easy to pinpoint (which will aid interpretation of multivariate parameters), but the wide range of values still means that higher intensity variables will dominate the analysis. This *penalises* the detection of trends in low intensity signals, which is not ideal, but it also ensures that spurious variation in the noise regions has little influence on the model.
    """)


@app.cell
def _(mc_X, plt, ppm):
    plt.figure()
    plt.plot(ppm, mc_X.T)
    plt.xlabel(r"$\delta_H$ in ppm")
    plt.ylabel("Intensity (a.u.)")
    plt.title("Mean centring")
    plt.gca().invert_xaxis()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2) Unit-variance (UV) scaling: Mean-centring followed by division of each variable (column) by its own standard deviation

    The spectroscopic peaks and signals of the spectrum are now barely recognisable (difficult interpretation), but now the latent variables detected will not be biased towards variation in the high intensity variables, which biologically is a more reasonable criteria. Low intensity noise values are more likely to be picked up, including baseline artefacts, and the magnitude of most variables is now equalised, making it harder to recognise the spectral profile.

    In the next example we use the *fit_transform* method, which learns the scaling parameters and returns a scaled data matrix in one go.
    """)


@app.cell
def _(ChemometricsScaler, norm_X):
    uv_scaler = ChemometricsScaler(scale_power=1)
    uv_X = uv_scaler.fit_transform(norm_X)
    return (uv_X,)


@app.cell
def _(plt, ppm, uv_X):
    plt.figure()
    plt.plot(ppm, uv_X.T)
    plt.title("Unit variance scaling")
    plt.xlabel(r"$\delta_H$ in ppm")
    plt.ylabel("Intensity (a.u.)")
    plt.gca().invert_xaxis()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3) Pareto scaling: Mean-centring followed by division of each variable (column) by the square root of its own standard deviation

    Pareto scaling provides a balance between the mean centring (no scaling) and UV scaling.
    """)


@app.cell
def _(ChemometricsScaler, norm_X):
    par_scaler = ChemometricsScaler(scale_power=1/2)
    pa_X = par_scaler.fit_transform(norm_X)
    return (pa_X,)


@app.cell
def _(pa_X, plt, ppm):
    plt.figure()
    plt.plot(ppm, pa_X.T)
    plt.title("Pareto scaling")
    plt.xlabel(r"$\delta_H$ in ppm")
    plt.ylabel("Intensity (a.u.)")
    plt.gca().invert_xaxis()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4) Logarithmic and square root transformation

    Another option is to apply non-linear transformations to the data matrix, such as the logarithmic transform and the square-root transformation.

    Log-transformation is a non-linear transformation, which has the advantage of removing the effect of heteroskedasticity between and within variables, when the coefficient of variation of the methods is constant (variance increasing with the mean). The scaling effect it has on variables is somewhat similar to Pareto scaling. They are also recommended for univariate analysis.
    The logarithm is not defined for zero or negative values, and the square root is not defined for negative values. NMR spectra contain negative values (noise around the baseline), so we first add an offset to the data. The size of the offset matters: it should be of the same order of magnitude as the values in the data. With an offset which is much larger than the data (for example 1, when the intensities are of the order of 0.001), the logarithm is practically a linear function of the data and the transformation has no effect. Here the offset is twice the absolute value of the minimum of the dataset for the logarithm, and the absolute value of the minimum for the square root. Any offset or other transformation should be carefully recorded.

    Logarithmic and square-root transformations are not implemented in the *pyChemometrics.ChemometricsScaler* object, but can be applied by transforming the data as shown below. The package also provides the *ChemometricsGLog* object, a variance stabilising generalised logarithm (glog) transform whose parameters are estimated from replicate samples (for example, quality control samples), which is not covered in this tutorial. After applying these transformations, the data should still be mean centred before PCA and PLS modelling.
    """)


@app.cell
def _(norm_X, np, plt, ppm):
    # Logarithmic transformation

    # The logarithm is only defined for values greater than 0, and this dataset has negative values (noise
    # around the baseline). An offset is added to make all the values positive. The offset must be of the same
    # order of magnitude as the data: here, twice the absolute value of the minimum.
    log_offset = 2 * np.abs(np.min(norm_X))
    log_X = np.log(norm_X + log_offset)
    mean_logvec = np.mean(log_X, axis=0)
    mclogX = (log_X - mean_logvec)

    plt.figure()
    plt.plot(ppm, mclogX.T)
    plt.title("Logarithmic transformation")
    plt.xlabel(r"$\delta_H$ in ppm")
    plt.ylabel("Intensity (a.u.)")
    plt.gca().invert_xaxis()
    plt.show()

    # Square root transformation

    # The square root is not defined for negative values: the offset moves the minimum of the dataset to 0.
    sqrt_offset = np.abs(np.min(norm_X))
    sqrt_X = np.sqrt(norm_X + sqrt_offset)
    mean_sqrvec = np.mean(sqrt_X, axis=0)
    mcsqrt_X = (sqrt_X - mean_sqrvec)

    plt.figure()
    plt.plot(ppm, mcsqrt_X.T)
    plt.title("Square root transformation")
    plt.xlabel(r"$\delta_H$ in ppm")
    plt.ylabel("Intensity (a.u.)")
    plt.gca().invert_xaxis()
    plt.show()


if __name__ == "__main__":
    app.run()
