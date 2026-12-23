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
# Generated from "Multivariate Analysis - PCA.ipynb" with convert_from_jupyter.py: do not edit directly.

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
    # Multivariate Analysis - PCA
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In this notebook we will perform an unsupervised *multivariate* exploratory analysis with principal component analysis (PCA).

    The notebook is divided in the following steps:

    1) Model fitting basics: Fit PCA models to the dataset with different scaling options.

    2) Model Cross-validation and component selection: Describe model cross-validation routines, and best practices for model performance benchmarking and parameter selection.

    3) Outlier detection and model interpretation: Use PCA to explore the main trends in the dataset and detect potential outliers.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Code import

    Import all the packages and configure notebook plotting mode.
    """)


@app.cell
def _():
    # Import the required python packages including 
    # the custom Chemometric Model objects
    import numpy as np
    from sklearn import preprocessing
    import pandas as pds
    import matplotlib.pyplot as plt

    from pyChemometrics import ChemometricsPCA, ChemometricsScaler

    # Use to obtain same values as in the text
    np.random.seed(350)
    return ChemometricsPCA, ChemometricsScaler, np, pds, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Data import
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We will now import the NMR data and the metadata (Y variables).

    X - NMR data matrix

    Y - Matrix with the 2 metadata outcomes

    ppm - Chemical shift axis for the NMR data in H $\delta$ppm.

    #### Metadata
    Y1 - represents the genotype (1: wild-type, 2: *sod-2* mutants, in original Y data matrix)

    Y2 - represents the age (1: younger L2 worms, 2: L4 worms, in original Y data matrix)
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
    # Import the datasets from the /data directory
    # X for the NMR spectra and Y for the 2 outcome variables
    X = np.genfromtxt(data_dir + "X_spectra.csv", delimiter=',', dtype=None)
    Y = pds.read_csv(data_dir + "worm_yvars.csv",delimiter=',',dtype=None, header=None)
    ppm = np.loadtxt(data_dir + "ppm.csv",delimiter=',')

    # Use pandas Categorical type to generate the dummy encoding of the Y vector (0 and 1) 
    Y1 = pds.Categorical(Y.iloc[:, 0]).codes
    Y2 = pds.Categorical(Y.iloc[:, 1]).codes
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
    To encode binary class labels, a *numpy.ndarray* of dtype `int`, with 0 and 1 as labels (e.g., 0 = Control, 1 = Case) must be used. The way in which classes are encoded will affect the model interpretation: the class labeled as 1 is used as the "positive/case" class by the *pyChemometrics* objects.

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
    Plot the spectra in the dataset.
    """)


@app.cell
def _(X, plt, ppm):
    # Plot the spectra in the dataset
    plt.figure()
    plt.plot(ppm, X.T)
    plt.title("X matrix of spectra")
    plt.xlabel(r"$\delta$ppm")
    plt.gca().invert_xaxis()
    plt.ylabel("Intensity")
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Exploratory Unsupervised analysis using PCA
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In this tutorial we will fit a PCA model to explore the general trends in the dataset and assess if there are any potential outliers (caused by instrumental issues during data acquisition, for example). We start by describing the model syntax for fitting the PCA models.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1) PCA model fitting and scaling
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Scaling options and preliminary model fitting

    We will start by calculating a series of PCA models with 2 components, each with one of the 3 common scaling choices in chemometrics - mean centring (MC), Unit Variance (UV) and Pareto (Par) scaling. The choice of components to use in the modeling will be addressed properly in the next section.
    """)


@app.cell
def _(ChemometricsScaler):
    # Select the scaling options: 
    # Here we are generating 3 scaling objects to explore the effect of scaling in PCA:

    # Unit-Variance (UV) scaling:
    scaling_object_uv = ChemometricsScaler(scale_power=1)

    # Mean Centering (MC):
    scaling_object_mc = ChemometricsScaler(scale_power=0)

    # Pareto scaling (Par):
    scaling_object_par = ChemometricsScaler(scale_power=0.5)
    return scaling_object_mc, scaling_object_par, scaling_object_uv


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Each model keeps its own copy of the scaling object it is given, so the same scaling object can be passed to several models. The vectors of column means and standard deviations are estimated from the dataset passed to the *fit* method of the model (i.e., during "training"), and are stored in the copy kept by the model, available as its `scaler` attribute (for example, `PCA_model_uv.scaler.mean_` after fitting).
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Pass each scaling object to the PCA method.
    """)


@app.cell
def _(ChemometricsPCA, X, scaling_object_uv):
    # Create and fit the PCA model - starting with UV
    PCA_model_uv = ChemometricsPCA(ncomps=2, scaler=scaling_object_uv)
    PCA_model_uv.fit(X)
    return (PCA_model_uv,)


@app.cell
def _(ChemometricsPCA, X, scaling_object_mc):
    # Create and fit the PCA model - MC
    PCA_model_mc = ChemometricsPCA(ncomps=2, scaler=scaling_object_mc)
    PCA_model_mc.fit(X)
    return (PCA_model_mc,)


@app.cell
def _(ChemometricsPCA, X, scaling_object_par):
    # Create and fit the PCA model - Par
    PCA_model_par = ChemometricsPCA(ncomps=2, scaler=scaling_object_par)
    PCA_model_par.fit(X)
    return (PCA_model_par,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Effect of scaling on PCA Score plots
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    These plots show the effect that different scaling parameters have on the PCA scores. The scores plots are a useful summary of the multivariate similarity between samples, and will be used to inspect the main trends in the data. The components are numbered from 0, as in the arrays with the scores and loadings: `comps=[0, 1]` selects the first and second principal components.
    """)


@app.cell
def _(PCA_model_mc, plt):
    # PCA score plot for the mean centered model
    # To change a plot, create the matplotlib axes first and pass them with the ax argument
    _fig, _ax = plt.subplots()
    PCA_model_mc.plot_scores(comps=[0, 1], ax=_ax)
    _ax.set_title('Mean centering', loc='left')
    plt.show()


@app.cell
def _(PCA_model_par, plt):
    # Score plot for the Pareto scaled model
    # To change a plot, create the matplotlib axes first and pass them with the ax argument
    _fig, _ax = plt.subplots()
    PCA_model_par.plot_scores(comps=[0, 1], ax=_ax)
    _ax.set_title('Pareto scaling', loc='left')
    plt.show()


@app.cell
def _(PCA_model_uv, plt):
    # PCA score plot for UV scaled model
    # To change a plot, create the matplotlib axes first and pass them with the ax argument
    _fig, _ax = plt.subplots()
    PCA_model_uv.plot_scores(comps=[0, 1], ax=_ax)
    _ax.set_title('UV scaling', loc='left')
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Effect of scaling on PCA loadings
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    These plots show the effect that different scaling parameters have on the PCA loadings (also designated as $p$, when referring to a single loading vector or $P$ to the matrix containing the loading vectors for all components).

    Although different types of scaling can be used to investigate the structure of the dataset, each type of scaling results in different models, potentially with different interpretations. The *plot_scores* function automatically draws a 95% confidence Hotelling $T^{2}$ ellipse, and flags the points as potential outliers.

    The *plot_loadings* method draws the loadings in the way which suits the type of data. With `kind='nmr'` they are drawn as a line, with the $\delta$ppm scale from right to left. The colour of the line is the absolute correlation of each variable with the scores of the component, which highlights the signals reliably associated with it, independently of their intensity.
    """)


@app.cell
def _(PCA_model_mc, ppm):
    # Plot of first principal component (component 0) loadings of mean centering model
    _ax = PCA_model_mc.plot_loadings(0, kind='nmr', xaxis=ppm)


@app.cell
def _(PCA_model_par, ppm):
    # Plot of first principal component (component 0) loadings of Pareto scaled model
    _ax = PCA_model_par.plot_loadings(0, kind='nmr', xaxis=ppm)


@app.cell
def _(PCA_model_uv, ppm):
    # Plot of first principal component (component 0) loadings of Unit Variance scaled model
    _ax = PCA_model_uv.plot_loadings(0, kind='nmr', xaxis=ppm)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This example highlights the effects of different scaling approaches on PCA scores, loadings, their interpretation and the structure recovered by the model.

    We will now proceed with the exploratory analysis of this dataset using UV scaling.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Direct plots of the loading vectors can be hard to interpret, especially when using UV scaling. A better way to visualize these quantities is to back-scale them: with `back_scale=True` each loading is multiplied by the scaling factor of its variable, which recovers the shape of the spectra, while the colourscale still shows the correlation of each variable with the scores of the component.

    The second cell draws the interactive version of the same plot. Drag over a region of the spectrum to zoom into it (double-click to reset), and hover over the line to see the chemical shift, loading and correlation of each variable.
    """)


@app.cell
def _(PCA_model_uv, ppm):
    # Plot of first principal component loadings, back-scaled to recover the shape of the spectra - UV
    _ax = PCA_model_uv.plot_loadings(0, kind='nmr', xaxis=ppm, back_scale=True)


@app.cell
def _(PCA_model_uv, ppm):
    # Interactive version of the same plot (requires plotly)
    PCA_model_uv.plot_loadings(0, kind='nmr', xaxis=ppm, back_scale=True, interactive=True)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2) Model cross-validation and component selection
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    When generating a PCA model, the number of components is the main parameter that must be chosen.

    Ideally, we want to select enough components to capture as much structured variation in the data as possible, but not so many that random noise starts to be also incorporated in the PCA model.

    A suggestion to select the number of components is to use the $Q^{2}X$ measure, and pick the number of components after this metric reaches a plateau (e.g. less than 5% increase compared to previous number of components).
    """)


@app.cell
def _(PCA_model_uv, X):
    PCA_model_uv.scree_plot(X, total_comps=10)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This suggestion should suffice for exploratory data analysis with PCA. However, the $Q^{2}X$ measure obtained for K-Fold cross validation is sensitive to row permutation of the X matrix. A more robust alternative is to use repeated cross-validation, shuffle the rows in the X matrix each time, and see the distribution of $Q^{2}X$ values per component. This should give a more comprehensive overview of each component's robustness.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Note**: In an exploratory PCA analysis, the selection of the number of components is not as critical as in a PLS-DA model, and the user can simply select a set of components to explore the data and interactively adjust. Nevertheless, it's still important to benchmark the cross-validated performance of the model, to avoid interpreting or inferring biological conclusions from non-robust principal components.
    """)


@app.cell
def _(PCA_model_uv, X):
    _rep_cv = PCA_model_uv.repeated_cv(X, repeats=5)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Refit the model for further exploration with the selected number of components. Here we use 7 components, the number suggested by the scree plot: adding an 8th component increases $Q^{2}X$ by less than 5%. The suggested number can change slightly with the random division of the samples in the cross-validation.
    """)


@app.cell
def _(ChemometricsPCA, X, scaling_object_uv):
    # Create and fit the PCA model - UV scaling
    PCA_model_uv_1 = ChemometricsPCA(ncomps=7, scaler=scaling_object_uv)
    PCA_model_uv_1.fit(X)
    PCA_model_uv_1.cross_validation(X)
    return (PCA_model_uv_1,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    If the *cross_validation* method has been called before for a PCA model object, the plot_loadings method can also show the uncertainty of the loading parameters, with the argument `cross_val=True`. The line is then the average of the loadings obtained in the cross validation rounds, and the band around it their jackknife standard error, estimated during the cross validation procedure. The default value of $sigma = 2$ means that the plot uses the average $\pm2$ standard errors to draw the bands.
    """)


@app.cell
def _(PCA_model_uv_1, ppm):
    _ax = PCA_model_uv_1.plot_loadings(0, kind='nmr', xaxis=ppm, cross_val=True, sigma=2)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3) Outlier detection and model interpretation
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Outlier detection

    PCA can be used to detect potential outliers, and screen samples where potential problems might have occurred during data acquisition. The main outlier detection tool is the Hotelling $T^{2}$ statistic, a multivariate generalization of the Student's t-distribution. The *plot_scores* function automatically draws a 95% confidence ellipse for $T^{2}$ in the score plot. Samples outside the ellipse are candidate outliers and warrant further investigation.

    **Note**: Bear in mind that outlier exclusion can affect the model performance, and therefore every outlier removed during analysis should be justified and always recorded.
    """)


@app.cell
def _(PCA_model_uv_1):
    _ax = PCA_model_uv_1.plot_scores(comps=[0, 1])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In the interactive version of the score plot, hovering over a point shows the name of the sample (by default its row index, or the names given in the *labels* argument) and its scores, which makes it easier to identify the candidate outliers.
    """)


@app.cell
def _(PCA_model_uv_1):
    # Interactive version of the score plot
    PCA_model_uv_1.plot_scores(comps=[0, 1], interactive=True)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The PCA score plot highlighted a set of candidate outliers, but using only the 2 principal components plotted instead of the full model with 7 components. There is a cluster of 5 outliers in component 1 and 2.

    The *.outlier* function can be used to automatically obtain the indices for candidate outlying samples using all or only a set of selected components. This syntax can be used to obtain outliers matching any given visualization or alongside a single PC component, or to obtain an assessment of which samples are potential outliers using the whole model.

    If using Hotelling T2, the significance level can be adjusted to control for the proportion of false positives in outlier detection.
    """)


@app.cell
def _(PCA_model_uv_1, X):
    outlier_idx = PCA_model_uv_1.outlier(X)
    print('Outliers for the full 7 component model : {0}'.format(outlier_idx))
    outlier_idx = PCA_model_uv_1.outlier(X, comps=[1])
    print('Outliers for the 2nd principal component : {0}'.format(outlier_idx))
    return (outlier_idx,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The next step is to identify the reason for the outlying scores. This can be done by
    inspection of the raw data (or a subset of it), analysis of the loading vectors, and by comparing the model predictions/data reconstruction performed by the model. One of the outliers has a very large peak close to 3.3 ppm.
    """)


@app.cell
def _(X, np, outlier_idx, plt, ppm):
    # plot the mean spectrum calculated from the raw data (blue) and the outlying spectra (red)
    plt.figure()
    # Only the first outlier is given a label, to have a single legend entry for all of them
    plt.plot(ppm, X[outlier_idx, :].T, 'r', label=['Outliers'] + [None] * (len(outlier_idx) - 1))
    plt.plot(ppm, np.mean(X, axis=0), 'b', label='Mean spectrum')
    plt.title("Outlying spectra and mean spectrum")
    plt.xlabel(r"$\delta$ppm")
    plt.ylabel("Intensity")
    plt.gca().invert_xaxis()
    plt.legend()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The PCA score plot should be interpreted using the loading vectors for the corresponding components.
    """)


@app.cell
def _(PCA_model_uv_1, ppm):
    _ax = PCA_model_uv_1.plot_loadings(0, kind='nmr', xaxis=ppm)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Direct inspection of the loadings plot obtained from the UV scaled model is not very straightforward...

    Another way to investigate outliers is to use score values (from actual samples or artificially created) to generate reconstructed spectra. We can explore the PCA model space in this way, and compare spectra representative of any desired region of the score plot.
    We backtransform the reconstructed samples obtained to the original dataspace (reverse the scaling and mean centering) for plotting and comparison.
    """)


@app.cell
def _(PCA_model_uv_1, X, np, plt, ppm):
    # Use the center of the model as control 
    # The scores must be a matrix with one row per sample and one column per component
    model_center_sample = PCA_model_uv_1.inverse_transform(np.zeros((1, PCA_model_uv_1.ncomps)))
    # Reconstruct spectra from the 5 outliers in PC2
    outlier_idx_1 = PCA_model_uv_1.outlier(X, comps=[1])
    out_scores = PCA_model_uv_1.scores[outlier_idx_1, :]
    outliers = PCA_model_uv_1.inverse_transform(out_scores)
    # Reconstruct a spectrum for the "mean" of these outliers
    mean_outlier = PCA_model_uv_1.inverse_transform(out_scores.mean(axis=0, keepdims=True))
    plt.figure()
    plt.plot(ppm, model_center_sample.T, 'b', label='Model center')
    # "center" representative "normal" sample plotted in blue
    plt.plot(ppm, outliers.T, 'r--', label=['Outliers (reconstructed)'] + [None] * (len(outlier_idx_1) - 1))
    # The outliers plotted in dashed red line
    plt.plot(ppm, mean_outlier.T, 'g', label='Mean outlier (reconstructed)')
    # The mean outlier plotted in green
    plt.title('Spectra reconstructed from the PCA model')
    plt.xlabel('$\\delta$ppm')
    plt.ylabel('Intensity')
    plt.gca().invert_xaxis()
    plt.legend()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The outlier samples have a baseline distortion next to the water peak region (4.6-6 $\delta_{H}$), potentially caused by bad phasing of the NMR spectrum during data pre-processing. We will remove these in future analyses.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Another useful measure for outlier detection is the DmodX (Distance to model X) measure. It is calculated based on the model residuals, and can be used to screen for samples which are poorly modelled by the PCA model.
    A DmodX plot shows the DmodX value for each sample. Higher values mean more unexplained variation (residual) for that particular sample. An exclusion criterion is delineated by using the F-statistic to discern if each sample seems to have a higher amount of unexplained variation than overall in the population of samples modelled.

    The DmodX outliers are more useful to decide whether or not a sample is overall well "explained" by the model. In this case we have quite a few samples above the critical line, but only 5 which seem to be strongly outlying in DmodX (values of approximately 2 or higher).

    It is expected that in a variable biological population many observations will contain features not incorporated in a multivariate model fitted on the entire dataset. Adding more principal components could in theory add the residual variability not modelled which is responsible for the DmodX values. In this particular instance we do not take any decision based on the DmodX metric.
    """)


@app.cell
def _(PCA_model_uv_1, X):
    # The DmodX plot. The samples above the critical line are marked with a red cross
    PCA_model_uv_1.plot_dmodx(X)


@app.cell
def _(PCA_model_uv_1, X):
    # The outlier function can also be used to obtain the DmodX measure and outliers detected with it
    outlier_idx_2 = PCA_model_uv_1.outlier(X, measure='DmodX', alpha=0.05)
    print(outlier_idx_2)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Model interpretation

    We now refit the model without the outliers, and re-assess the findings. The *outlier* method returns the indexes of outlying observations. In the next cell we call it with the *comps* argument = [1], to estimate outliers in the 2nd Principal Component.
    """)


@app.cell
def _(PCA_model_uv_1, X, Y1, Y2, np):
    outlier_idx_3 = PCA_model_uv_1.outlier(X, comps=[1])
    print('The following samples (row index) have been detected as outliers: {0}'.format(outlier_idx_3))
    X_rem = np.delete(X, outlier_idx_3, axis=0)
    #Delete the outlier observations (rows)
    Y1_rem = np.delete(Y1, outlier_idx_3, axis=0)
    Y2_rem = np.delete(Y2, outlier_idx_3, axis=0)
    return X_rem, Y1_rem, Y2_rem


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    After removing outliers, it is recommended to re-assess the model performance using cross validation, and to check whether a model with the same number of components as chosen before is still reliable.
    """)


@app.cell
def _(ChemometricsPCA, X_rem, scaling_object_uv):
    # Create and fit the PCA model - UV scaling
    PCA_model_uv_2 = ChemometricsPCA(ncomps=6, scaler=scaling_object_uv)
    PCA_model_uv_2.fit(X_rem)
    PCA_model_uv_2.scree_plot(X_rem, total_comps=10)
    return (PCA_model_uv_2,)


@app.cell
def _(PCA_model_uv_2, X_rem):
    _rep_cv = PCA_model_uv_2.repeated_cv(X_rem, repeats=5, total_comps=10)


@app.cell
def _(PCA_model_uv_2, X_rem):
    PCA_model_uv_2.cross_validation(X_rem)
    print('The estimated Q2X from the model is {0}'.format(PCA_model_uv_2.cvParameters['Q2X']))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Applying the same criterion as before, the scree plot now suggests 6 components, which is the number used in the model fitted above. We use this model in the rest of the notebook.
    """)


@app.cell
def _(PCA_model_uv_2):
    _ax = PCA_model_uv_2.plot_scores()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Note**: Excluding outliers and re-fitting the model can uncover new candidate outliers. It is not the purpose of this exploratory analysis to obtain a completely *outlier* free dataset for subsequent modelling. We recommend using PCA to screen mainly for large outliers associated with the main Principal components (those who explain a large proportion of the dataset variance) and investigate whether these could be a potential problem in other analyses. If that is the case, further actions might be suggested by the model interpretation, for example, applying some type of batch effect correction or repeating data-preprocessing steps. Although some samples might be outliers due to biological reasons, we do not recommend their automatic exclusion from any further statistical analysis without a strong rationale behind it.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Exploring the trends in score plots

    The *plot_scores* method can use the values of a covariate (discrete or continuous) to colour the scores for each observation. Class labels and continuous variables are recognised automatically, and the *color_label* argument gives the name shown in the legend. In the next plots we will use the Age and Genotype information to see if there are any biological trends detected in the first PCA components.
    """)


@app.cell
def _(PCA_model_uv_2, Y2_rem):
    _ax = PCA_model_uv_2.plot_scores(color=Y2_rem, color_label='Age')


@app.cell
def _(PCA_model_uv_2, Y2_rem):
    # Interactive version. Click on a class in the legend to hide or show its samples
    PCA_model_uv_2.plot_scores(color=Y2_rem, color_label='Age', interactive=True)


@app.cell
def _(PCA_model_uv_2, ppm):
    _ax = PCA_model_uv_2.plot_loadings(0, kind='nmr', xaxis=ppm)


@app.cell
def _(PCA_model_uv_2, ppm):
    # Interactive version: zoom into the signals with the largest loadings
    PCA_model_uv_2.plot_loadings(0, kind='nmr', xaxis=ppm, interactive=True)


@app.cell
def _(PCA_model_uv_2, Y1_rem):
    _ax = PCA_model_uv_2.plot_scores(color=Y1_rem, color_label='Genotype', comps=[1, 2])


@app.cell
def _(PCA_model_uv_2, Y1_rem):
    # Interactive version, for genotype
    PCA_model_uv_2.plot_scores(color=Y1_rem, color_label='Genotype', comps=[1, 2], interactive=True)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### PCA is a very useful exploratory data analysis tool, especially valuable to visualise the main trends in complex multivariate datasets. It can be very useful for outlier detection and for preliminary data quality assessment and presence of batch or run-order effects.

    **Note**: Always investigate as thoroughly as possible why an observation is an outlier, and record all samples that were excluded from an analysis.

    Although it can also be used to investigate biological differences, supervised methods are more appropriate for that purpose, because they can specifically measure the "strength" and effect size of metabolome/phenotype associations.

    In the next notebook, *Multivariate Analysis - PLS-DA* we will use a supervised model to explicitly investigate metabolic profile differences according to genotype or age, and discuss PLS-DA model interpretation.
    """)


if __name__ == "__main__":
    app.run()
