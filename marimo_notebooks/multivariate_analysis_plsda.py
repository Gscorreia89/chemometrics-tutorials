# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "numpy>=2.0",
#     "pandas>=2.2.3",
#     "matplotlib>=3.9",
#     "plotly>=6",
#     "pyChemometrics>=0.14",
#     "scikit-learn>=1.8",
# ]
# ///
# Generated from "Multivariate Analysis - Supervised Analysis with PLS-DA.ipynb" with convert_from_jupyter.py: do not edit directly.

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
    # Multivariate Analysis - PLS-DA
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In this notebook we will perform a supervised *multivariate* PLS-DA analysis of the *C. elegans* dataset. It is recommended to finish first the notebook *Multivariate Analysis - PCA*.

    The notebook is divided in the following steps:

    1) Model fitting basics: Fit PLS-DA models to predict genotype from the metabolic profile data, using different types of scaling.

    2) Model cross-validation and component selection: Describe model cross-validation, parameter selection and performance assessment, including permutation testing.

    3) Model interpretation: Describe some of the available variable importance metrics for PLS-DA, and highlight which variables might be important for the discrimination. Compare the selected variables with the results of a univariate analysis (performed using the notebook **Univariate Analysis**)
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
    import warnings
    from sklearn.exceptions import DataConversionWarning, UndefinedMetricWarning

    from pyChemometrics import ChemometricsPLS, ChemometricsPLSDA, ChemometricsOrthogonalPLSDA, ChemometricsScaler

    # Use to obtain same values as in the text
    np.random.seed(350)
    return (
        ChemometricsOrthogonalPLSDA,
        ChemometricsPLS,
        ChemometricsPLSDA,
        ChemometricsScaler,
        DataConversionWarning,
        UndefinedMetricWarning,
        np,
        pds,
        plt,
        warnings,
    )


@app.cell
def _(DataConversionWarning, UndefinedMetricWarning, warnings):
    # Set the data conversion warnings to appear only once to avoid repetition during CV
    warnings.filterwarnings("ignore", category=DataConversionWarning)
    # In the permutation test, some of the models with permuted Y assign all the samples to the same class
    warnings.filterwarnings("ignore", category=UndefinedMetricWarning)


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
    # Load the dataset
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
    Plot all the spectra in the dataset.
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
    # PLS-DA modelling
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1) Model fitting basics

    In this section we will fit a PLS-DA model to classify *C.elegans* samples based on their genotype, and assess the metabolic differences between *sod-2* mutants and the parent wild-type (N2).

    As an example, we start by fitting a PLS-DA model with 2 components and with unit-variance (UV) scaling. The choice of components to use in the modelling will be addressed properly in the next section, the objective of this first section is to introduce the model syntax.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Similar to PCA, we start by choosing a scaling method for the X data matrix. The choice of scaling method will influence the results and interpretation.
    """)


@app.cell
def _(ChemometricsScaler):
    # Select the scaling options: 

    # Unit-Variance (UV) scaling:
    scaling_object_uv = ChemometricsScaler(scale_power=1)

    # Pareto scaling:
    scaling_object_par = ChemometricsScaler(scale_power=1/2)

    # Mean Centring:
    scaling_object_mc = ChemometricsScaler(scale_power=0)
    return (scaling_object_uv,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    For this example we will use Unit-Variance scaling (UV scaling), and start by fitting a PLS-DA model with 2 components.
    """)


@app.cell
def _(ChemometricsPLSDA, X, Y1, scaling_object_uv):
    # Create and fit PLS-DA model
    pls_da = ChemometricsPLSDA(ncomps=2, xscaler=scaling_object_uv)
    pls_da.fit(X, Y1)
    return (pls_da,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    PLS models perform dimensionality reduction in a manner similar to PCA. The main difference (besides the criteria in which the components are found) is that as well as the projections for the X matrix ($T$ scores) we also have projections for the Y matrix ($U$ scores).

    Model visualisation of PLS/PLS-DA models is typically performed by plotting the $T$ scores (X matrix scores).
    The score plot gives an overview of the relationships between samples, their similarities and dissimilarities within the model space.

    <br>

    **Warning**: PLS-DA models can easily overfit, and the degree of separation or clustering of samples from distinct classes or Y outcome in the score plot is not a reliable measure of model validity. We recommend focusing on model validation before exploring the relationships in the scores plot. See the next section.
    """)


@app.cell
def _(Y1, pls_da):
    # Plot the scores
    _ax = pls_da.plot_scores(color=Y1, color_label='Genotype')


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The *plot_scores* methods from `ChemometricsPLS` and `ChemometricsPLSDA` objects share the same functionality as `ChemometricsPCA.plot_scores`. Score plot data points can be coloured by levels of a continuous or discrete covariate by using the `color` argument (the type of covariate is recognised automatically), with its name given in `color_label`. The samples outside the Hotelling $T^{2}$ ellipse are marked with a circle and labelled with their index (row index of the data matrix **X**), or with the names given in the `labels` argument. To change the plot, for example its title, create the matplotlib axes first and pass them in the `ax` argument.

    The next cell draws the interactive version of the same plot, where hovering over a point shows the sample and its scores.
    """)


@app.cell
def _(Y1, pls_da):
    # Interactive version of the score plot
    pls_da.plot_scores(color=Y1, color_label='Genotype', interactive=True)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The main directions associated with each component in the score plots can be interpreted in terms of the original X variables using the loading vector, just like in PCA. Each component has an associated loading vector $p$ and weight vector $w$.
    """)


@app.cell
def _(pls_da, ppm):
    # Plot the weights and loadings.
    # w for weights, p for loadings,
    # ws for X rotations (rotated version of w)
    # The components are numbered from 0
    _ax = pls_da.plot_loadings(0, kind='nmr', parameter='p', xaxis=ppm)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Besides the loading vectors, PLS models have another important set of parameters, the weight vectors. There is one weight vector ($w$) corresponding to the X matrix and another ($c$) to the Y variables.

    The weight vector ($w$) relates the original X variables with the Y outcome we are predicting. These vectors (and metrics based on them, such as VIP) are important to assess the relationship between X and Y and which X variables are more associated with Y. This will be discussed in more detail later in this tutorial.

    The larger the magnitude of the variable coefficient in the weight vector, the more "associated" that variable is with the response.
    """)


@app.cell
def _(pls_da, ppm):
    # Plot the weights and loadings.
    # w for weights, p for loadings,
    # ws for X rotations (rotated version of w)
    _ax = pls_da.plot_loadings(0, kind='nmr', parameter='w', xaxis=ppm)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    With UV scaling, the shape of the spectra is hard to recognise in these plots. With `back_scale=True`, the loading and weight vectors are multiplied by the scaling factor of each variable, which recovers the shape of the spectra. The colourscale is the absolute correlation of each variable with the scores of the component.
    """)


@app.cell
def _(pls_da, ppm):
    # Plot of weights from PLS component 1, back-scaled
    _ax = pls_da.plot_loadings(0, kind='nmr', parameter='w', xaxis=ppm, back_scale=True)


@app.cell
def _(pls_da, ppm):
    # Plot of loadings from PLS component 1, back-scaled
    _ax = pls_da.plot_loadings(0, kind='nmr', parameter='p', xaxis=ppm, back_scale=True)


@app.cell
def _(pls_da, ppm):
    # Interactive version of the back-scaled weights: drag over a region of the spectrum to zoom into it
    pls_da.plot_loadings(0, kind='nmr', parameter='w', xaxis=ppm, back_scale=True, interactive=True)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2) Model Selection - Number of components

    Selection of the number of components for a PLS model follows a very similar logic to the PCA case.
    Since the goal is to predict the Y variable, the main criteria used are the $R^{2}Y$/$Q^{2}Y$ as opposed to $R^{2}X$/$Q^{2}X$.

    Ideally, we want to select enough components to predict as much of the variation in Y as possible using the data in X, while avoiding overfitting.

    We apply a similar criterion to the one used with PCA: choosing the number of components after which the $Q^{2}Y$ value reaches a plateau (less than 5% increase compared to previous number of components).

    The methods used to select the number of components, *scree_plot* and *double_cross_validation*, belong to the PLS regression object, `ChemometricsPLS`. With 2 classes, a PLS-DA model is a PLS regression of the class labels (0 and 1): the scores, weights, loadings and $Q^{2}Y$ are exactly the same. We therefore create a `ChemometricsPLS` object with the same scaling to select the number of components, and return to the `ChemometricsPLSDA` object afterwards.
    """)


@app.cell
def _(ChemometricsPLS, X, Y1, scaling_object_uv):
    # PLS regression object with the same scaling as the PLS-DA model
    pls_reg = ChemometricsPLS(ncomps=2, xscaler=scaling_object_uv)
    _scree = pls_reg.scree_plot(X, Y1, total_comps=10)
    return (pls_reg,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Just like in the case of PCA, the $Q^{2}Y$ and other validation metrics obtained during K-Fold cross validation are sensitive to row permutation of the X and Y matrices. Another problem is that the $Q^{2}Y$ of the selected model is optimistic, because the same samples were used to choose the number of components and to assess the predictions.

    The *double_cross_validation* method addresses both, with a repeated double (nested) cross-validation. For each test set, the number of components is chosen using only the remaining samples (with an inner cross-validation and the same criterion as above), and the test set is then predicted with that number. This is repeated with different random splits of the samples. The suggestion is the number of components chosen most often, and the $Q^{2}Y$ reported is an estimate of the performance on new samples of the whole procedure, including the selection of the number of components.

    **Note**: Model cross-validation, especially the *double_cross_validation* call in the next cell requires fitting the model multiple times, and can take a few minutes.
    """)


@app.cell
def _(X, Y1, pls_reg):
    # Repeated double cross-validation
    _double_cv = pls_reg.double_cross_validation(X, Y1, total_comps=10, repeats=5)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Outlier detection

    The outlier detection measures available for PCA (Hotelling $T^{2}$ and DmodX) are also available for PLS/PLS-DA models. Outlier interpretation is also performed in the same way.
    """)


@app.cell
def _(X, pls_da):
    _ax = pls_da.plot_scores()
    print('Outliers (Hotelling T2, all components): {0}'.format(pls_da.outlier(X)))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The strongest outliers in this case are the 5 samples with more negative PLS component 2 scores. These are actually the same samples identified as outliers during the preliminary PCA analysis. We will remove them before proceeding.
    """)


@app.cell
def _(X, Y1, Y2, np):
    pca_outliers = np.array([36, 100, 106, 113, 117])
    X_1 = np.delete(X, pca_outliers, axis=0)
    Y1_1 = np.delete(Y1, pca_outliers, axis=0)
    Y2_1 = np.delete(Y2, pca_outliers, axis=0)
    return X_1, Y1_1, Y2_1


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We now re-check the optimal number of components after exclusion of outliers.
    """)


@app.cell
def _(X_1, Y1_1, pls_reg):
    _scree = pls_reg.scree_plot(X_1, Y1_1, total_comps=10)


@app.cell
def _(X_1, Y1_1, pls_reg):
    _double_cv = pls_reg.double_cross_validation(X_1, Y1_1, total_comps=10, repeats=5)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The suggestions from the cross-validation and the repeated double cross-validation depend on the random splits of the samples, and are usually 5 or 6 components for this dataset. The increase in $Q^{2}Y$ after the 4th component is modest, and in this tutorial we select 4 as the final number of components, to keep the model simpler.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Refit the model
    Refit the model without outliers and use the number of components selected.
    """)


@app.cell
def _(ChemometricsPLSDA, X_1, Y1_1, scaling_object_uv):
    # Refit the model with the selected number of components
    pls_da_1 = ChemometricsPLSDA(ncomps=4, xscaler=scaling_object_uv)
    pls_da_1.fit(X_1, Y1_1)
    return (pls_da_1,)


@app.cell
def _(Y1_1, pls_da_1):
    _ax = pls_da_1.plot_scores(color=Y1_1, color_label='Genotype')


@app.cell
def _(Y1_1, pls_da_1):
    # Interactive version
    pls_da_1.plot_scores(color=Y1_1, color_label='Genotype', interactive=True)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Although we used the $Q^{2}Y$ metric to perform model selection, this metric is easier to interpret for regression problems, and it is not straightforward to assess the performance of a classifier model using $Q^{2}Y$ or $R^{2}Y$ and similar goodness of fit metrics. The performance in a classification task is more effectively described by confusion matrices and related metrics, such as accuracy/balanced accuracy, f1, ROC curves and their respective area under the curve.

    To obtain more reliable estimates we can calculate the cross-validation estimates of any of these metrics, including cross-validated ROC curves. This ROC curve was estimated using the left-out samples (the test sets) during cross-validation.
    """)


@app.cell
def _(X_1, Y1_1, pls_da_1):
    pls_da_1.cross_validation(X_1, Y1_1)
    _ax = pls_da_1.plot_roc()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The *cross_validation* method also keeps the $T$ scores predicted for each sample when it was held-out, which can be plotted with `held_out=True`. As mentioned before, the scores of the samples used to fit the model can separate the classes even when the model is overfitted. The held-out scores do not have this problem, and give a more realistic picture of the separation between the classes.
    """)


@app.cell
def _(Y1_1, pls_da_1):
    _ax = pls_da_1.plot_scores(color=Y1_1, color_label='Genotype', held_out=True)


@app.cell
def _(pls_da_1):
    # Interactive version of the ROC curve
    pls_da_1.plot_roc(interactive=True)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Permutation Testing
    A final and very important method for model validation is the permutation randomisation test. In a permutation randomisation test, the model will be refitted and assessed multiple times, but each time with the Y randomly permuted to destroy any relationship between X & Y. This allows us to assess what sort of model we can get when there really is no relationship between the two data matrices, and calculate the likelihood of obtaining a model with predictive performance as good as the non-permuted model by chance alone.

    During this test, the number of components, scaling, type of cross-validation employed, and any other modelling choice is kept constant. In each randomisation, the model is refitted, and the AUC, $Q^{2}Y$ or any other validation metric is recorded. This enables the generation of permuted null distributions for any parameter, which can be used to obtain an empirical *p-value* for their significance.

    **Note** Running the permutation test with a large number of permutation randomisations (for example, 1000) is expected to take a considerable amount of time (approximately 30 mins on a laptop).
    """)


@app.cell
def _(X_1, Y1_1, pls_da_1):
    permt = pls_da_1.permutation_test(X_1, Y1_1, nperms=1000)
    return (permt,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Optional: Save and load the results
    The results of the permutation test can be saved to a file, to avoid repeating the calculation. They include the model parameters of every permutation, so the file is large (about 1 GB for 1000 permutations of this dataset). To use the next cell, remove the comment signs (#).
    """)


@app.cell
def _(permt, pls_da_1):
    _ax = pls_da_1.plot_permutation_test(permt, metric='AUC')
    print('Permutation p-value for the AUC: {0}'.format(permt[1]['AUC']))


@app.cell
def _(permt, pls_da_1):
    _ax = pls_da_1.plot_permutation_test(permt, metric='Q2Y')
    print('Permutation p-value for the Q2Y: {0}'.format(permt[1]['Q2Y']))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The *p-value* obtained is < 0.05, so the model AUC and Q2Y values are significantly different from what is expected by chance alone at a level of $\alpha$ = 0.05. The *p-value* is the proportion of permutations with a value at least as good as the one of the model with the real Y (counting the real one as well), so the smallest possible *p-value* is 1/(number of permutations + 1).
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3) Model interpretation and variable importance

    The main parameters to assess in terms of variable importance for the prediction of Y from X are the weights ($w$), the VIP metric and regression coefficients.

    The values in a weight vector vary between -1 (strong negative-covariance) and 1 (strong covariance), with 0 meaning no association/covariance. The weight vector of the first component (which explains the most variation in Y) is the primary weight vector to analyse when interpreting the main variables of X associated with Y.

    The variable importance for prediction (VIP) metric is the square root of a sum of the squared weight values, weighted by the amount of variance of Y explained by each respective component. It provides a summary of the importance of a variable accounting for all weight vectors. VIPs are bounded between 0 (no effect) and infinity. Because it is calculated from the weights $w$, for PLS models with a single component these are directly proportional to the absolute value of the weights, $|w|$. The VIP metric has the disadvantage of pooling together $w$ vectors from components which contribute a very small magnitude to the model's $R^{2}Y$.

    The regression coefficients ($\beta$) have a similar interpretation as regression coefficients in a multivariate/multiple linear regression.

    In the next plots, the line is the average of each parameter in the cross-validation rounds, and the band around it 2 jackknife standard errors, estimated during the cross-validation.
    """)


@app.cell
def _(pls_da_1, ppm):
    _ax = pls_da_1.plot_loadings(0, kind='nmr', parameter='w', xaxis=ppm, cross_val=True, sigma=2)


@app.cell
def _(pls_da_1, ppm):
    _ax = pls_da_1.plot_loadings(kind='nmr', parameter='VIP', xaxis=ppm, cross_val=True, sigma=2)


@app.cell
def _(pls_da_1, ppm):
    _ax = pls_da_1.plot_loadings(kind='nmr', parameter='beta', xaxis=ppm, cross_val=True, sigma=2)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Unfortunately, assessment of variable importance in PLS-DA/PLS multivariate models is not straightforward, given the multiple choice of parameters and their different interpretation, especially in models with more than 1 PLS component. To obtain a ranking of variables from the data matrix X associated with Y, we recommend starting with the weights $w$ of the first component, which contributes the most to $R^{2}Y$.

    However, it must be mentioned that the weights of the first PLS component are equal to the normalised (so that the weight vector has norm equal to 1) vector of the univariate covariances estimated between each X column or variable, and the Y vector. This implies there is no advantage in using a PLS model and $w$ when compared to a series of univariate analyses for variable ranking and selection.
    """)


@app.cell
def _(X_1, Y1_1, np, pls_da_1, plt):
    _fig, _ax = plt.subplots(1, 2, figsize=(8, 5))
    X_scaled = pls_da_1.x_scaler.transform(X_1)
    cov_x_y = np.dot(Y1_1.T - Y1_1.mean(), X_scaled) / (Y1_1.shape[0] - 1)
    cov_x_y = cov_x_y / np.linalg.norm(cov_x_y)
    _ax[0].plot(cov_x_y, 'orange')
    _ax[1].plot(pls_da_1.weights_w[:, 0], 'green')
    _ax[0].set_xlabel('Normalised $Cov(X_{i}, Y)$')
    _ax[1].set_xlabel('$w$ for PLS component 1')
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Another set of quantities which can be used to assess variable importance are the $\beta$ regression coefficients. However, as with other multivariate regression models, the final $\beta$ vector encodes information about the correlation structure of X and how it relates to Y, and the magnitude and sign of $\beta$ coefficient express how to derive a "good" prediction of Y using X. Taking the magnitude of each $\beta$ and using it to rank variables can be misleading.

    This does not mean necessarily that PLS should only be used as a predictive "black box" regressor/classifier and model interpretation avoided altogether. The strength of PLS for exploratory data analysis and interpretation resides on the latent variable projections. The scores $T$ or $U$ can be plotted and associated with other metadata variables, or even correlated or regressed against them, and the corresponding loading $p$ can be visualised to assess the signals which make up the latent variable signature.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    For example, if we inspect the scores plot for components 2 and 3 it becomes apparent that although we have not added information about the Age covariate to the model, the PLS component number 3 seems to be associated with it. This hints that this component is accounting for some of the variability related with Age to improve the prediction. The loadings of this component can then be used to visualise which regions of the spectrum are correlated.

    **Note**: We recommend referring to loadings $p$ and not weights $w$ when interpreting latent variable signatures, especially in PLS components after the 1st component.
    """)


@app.cell
def _(Y2_1, pls_da_1, ppm):
    _ax = pls_da_1.plot_scores(comps=[1, 2], color=Y2_1, color_label='Age')
    _ax = pls_da_1.plot_loadings(2, kind='nmr', parameter='p', xaxis=ppm)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Orthogonal PLS
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The orthogonal PLS modelling technique can be used to assist interpretation of PLS latent variables.
    After obtaining a reliable PLS model, we generate an Orthogonal PLS/PLS-DA model with the same number of components as the PLS model. In an orthogonal PLS model, the first component is called predictive, and the subsequent components "orthogonal" because they are uncorrelated to the response Y. Compared to the equivalent PLS model, Orthogonal PLS models shuffle away variation from the loading vector $p$ of the first component to subsequent components, which can aid in interpretation of the latent variables.
    """)


@app.cell
def _(ChemometricsOrthogonalPLSDA, X_1, Y1_1, scaling_object_uv):
    # Generate an Orthogonal PLS-DA version of the PLS-DA model fitted
    orthogonal_pls_da = ChemometricsOrthogonalPLSDA(ncomps=4, xscaler=scaling_object_uv)
    orthogonal_pls_da.fit(X_1, Y1_1)
    return (orthogonal_pls_da,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The Orthogonal PLS model we just fitted has 1 predictive component and 3 orthogonal components. The predictive component encodes the information in X directly associated with Y.
    The orthogonal components can be investigated and associated with other known covariates, to assist in understanding the sources of variation that the PLS model/Orthogonal PLS model is "learning" from the data to improve the prediction of Y (measured by the $R^{2}Y$)

    In the following plot, we investigate the scores on the predictive ($T_{pred}$) and first orthogonal component ($T_{ortho[1]}$), coloured by genotype.
    """)


@app.cell
def _(Y1_1, orthogonal_pls_da):
    _ax = orthogonal_pls_da.plot_scores(color=Y1_1, color_label='Genotype', orthogonal_component=1)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The analysis of orthogonal component 2 hints that age (Y2) contributes orthogonal variation to the data. Note: in the plot below, the data points are coloured by age (Y2).
    """)


@app.cell
def _(Y2_1, orthogonal_pls_da):
    _ax = orthogonal_pls_da.plot_scores(color=Y2_1, color_label='Age', orthogonal_component=2)


@app.cell
def _(Y2_1, orthogonal_pls_da):
    # Interactive version
    orthogonal_pls_da.plot_scores(color=Y2_1, color_label='Age', orthogonal_component=2, interactive=True)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The interpretation of the Orthogonal PLS model score plots should be made using the predictive and orthogonal loading vectors ($p$) for all components. Only the weight vector $w$ for the predictive component should be evaluated.

    In the *plot_loadings* method of the Orthogonal PLS objects, component 0 is the predictive component, and components 1, 2, ... are the orthogonal ones.
    """)


@app.cell
def _(orthogonal_pls_da, plt, ppm):
    # Loadings of the predictive component
    _fig, _ax = plt.subplots(figsize=(9, 4))
    orthogonal_pls_da.plot_loadings(0, kind='nmr', parameter='p', xaxis=ppm, ax=_ax)
    _ax.set_title('Loadings (p), predictive component', loc='left')
    plt.show()
    _fig, _ax = plt.subplots(figsize=(9, 4))
    # Loadings of the second orthogonal component
    orthogonal_pls_da.plot_loadings(2, kind='nmr', parameter='p', xaxis=ppm, ax=_ax)
    _ax.set_title('Loadings (p), orthogonal component 2', loc='left')
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Permutation p-values for variable ranking

    The permutation test we ran before is also useful to obtain permuted null distributions for most of the model parameters. These can be used to obtain empirical confidence intervals and potentially permutation *p-values* for hypothesis testing.

    To illustrate this, the next cells generate histograms for the permuted distribution of the $w$ and $p$ for the first PLS component and regression coefficients for 2 randomly selected variables.
    Notice the differences between the permuted null distributions of weights, loadings and regression coefficients.
    """)


@app.cell
def _(permt, plt, ppm):
    # Plot empirical null distributions for weights
    plt.figure()
    plt.hist(permt[0]['Weights_w'][:, 3000, 0], 100)
    plt.title(r"Permuted null distribution for weights (w), component 1, {0} $\delta$ppm".format(ppm[3000]))
    plt.xlabel("Weight (w)")
    plt.ylabel("Number of permutations")
    plt.show()

    plt.figure()
    plt.hist(permt[0]['Weights_w'][:, 10, 0], 100)
    plt.title(r"Permuted null distribution for weights (w), component 1, {0} $\delta$ppm".format(ppm[10]))
    plt.xlabel("Weight (w)")
    plt.ylabel("Number of permutations")
    plt.show()


@app.cell
def _(permt, plt, ppm):
    # Plot empirical null distributions for loadings
    # Notice how these are not unimodal and distributed around 0...
    plt.figure()
    plt.hist(permt[0]['Loadings_p'][:, 3000, 0], 100)
    plt.title(r"Permuted null distribution for loadings (p), component 1, {0} $\delta$ppm".format(ppm[3000]))
    plt.xlabel("Loading (p)")
    plt.ylabel("Number of permutations")
    plt.show()

    plt.figure()
    plt.hist(permt[0]['Loadings_p'][:, 10, 0], 100)
    plt.title(r"Permuted null distribution for loadings (p), component 1, {0} $\delta$ppm".format(ppm[10]))
    plt.xlabel("Loading (p)")
    plt.ylabel("Number of permutations")
    plt.show()


@app.cell
def _(permt, plt, ppm):
    # Plot empirical null distributions for regression coefficients
    plt.figure()
    plt.hist(permt[0]["Beta"][:, 3000], 100)
    plt.title(r"Permuted null distribution for $\beta$, {0} $\delta$ppm".format(ppm[3000]))
    plt.xlabel(r"Regression coefficient ($\beta$)")
    plt.ylabel("Number of permutations")
    plt.show()

    plt.figure()
    plt.hist(permt[0]['Beta'][:, 10], 100)
    plt.title(r"Permuted null distribution for $\beta$, {0} $\delta$ppm".format(ppm[10]))
    plt.xlabel(r"Regression coefficient ($\beta$)")
    plt.ylabel("Number of permutations")
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Both the regression coefficients and weights have a null distribution centred around 0. Conversely, for the loadings, the centre of the distribution is shifted. Loadings encode information about the variance and covariance (with the latent variable score) of each variable, and their magnitude is harder to interpret in terms of importance for prediction. The permutation performed in this manner does not change the correlation between variables in X, and therefore is not adequate to obtain permuted null distributions of the loading parameters.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We can now calculate empirical p-values for the regression coefficients...
    """)


@app.cell
def _(np, permt, pls_da_1):
    # Always set *nperms* equal to the number of permutations used before
    nperms = permt[0]['R2Y'].size
    perm_indx = abs(permt[0]['Beta'].squeeze()) >= abs(pls_da_1.beta_coeffs.squeeze())
    counts = np.sum(perm_indx, axis=0)
    beta_pvals = (counts + 1) / (nperms + 1)
    perm_indx_W = abs(permt[0]['Weights_w'][:, :, 0].squeeze()) >= abs(pls_da_1.weights_w[:, 0].squeeze())
    counts = np.sum(perm_indx_W, axis=0)
    w_pvals = (counts + 1) / (nperms + 1)
    return beta_pvals, w_pvals


@app.cell
def _(beta_pvals, plt, w_pvals):
    plt.figure()
    plt.title(r"p-value distribution for the regression coefficients $\beta$ ")
    z = plt.hist(beta_pvals, bins=100, alpha=0.8)
    plt.axvline(x=0.05, ymin=0, ymax=max(z[0]), color='r', linestyle='--') 
    plt.xlabel("Permutation p-value")
    plt.ylabel("Number of variables")
    plt.show()

    plt.figure()
    plt.title(r"p-value distribution for the weights corresponding to the first component")
    z = plt.hist(w_pvals, bins=100, alpha=0.8)
    plt.axvline(x=0.05, ymin=0, ymax=max(z[0]), color='r', linestyle='--') 
    plt.xlabel("Permutation p-value")
    plt.ylabel("Number of variables")
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ... and use the permutation test to obtain a list of statistically significant variables.
    """)


@app.cell
def _(beta_pvals, np):
    signif_bpls_idx = np.where(beta_pvals <= 0.05)[0]

    print("Number of significant values: {0}".format(len(signif_bpls_idx)))
    return (signif_bpls_idx,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    It is worth noting that a selection procedure of this kind is also a type of multiple testing, and it is recommended to apply false discovery rate or any other multiple testing correction to the *p-values* obtained in this manner. Also, formal inferential procedures to derive *p-values* and confidence intervals are not established for PLS models. Although *ad-hoc* solutions like a permutation test can be implemented as shown, some issues still remain - for example, the *p-value* distribution obtained for the regression coefficients is clearly non-uniform and care must be exercised when performing multiple testing correction or even interpreting the *p-values* obtained in this manner.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The latent variable and dimensionality reduction provided by PLS/PLS-DA can be very useful to visualise general trends in the data. However, interpreting which variables are important to the model and how they contribute to the explanation/separation between classes is not easy. We suggest complementing the inspection of multivariate model parameters with univariate analysis.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Comparison between variables highlighted in a multivariate PLS-DA analysis with a univariate analysis.

    The following cells should be run after completing the analyses described in the **Univariate Analysis** Jupyter Notebook.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Load the results of an equivalent univariate analysis of associations between metabolic signals and genotype.
    """)


@app.cell
def _(data_dir, np, pds):
    #load the results of the univariate testing procedure
    univ_gen = pds.read_csv(data_dir + 'UnivariateAnalysis_Genotype.csv')

    # Select significant peaks from univariate analysis 
    signif = np.where(univ_gen['genotype_q-value'] < 0.05)[0]
    return (signif,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We then plot the overlap between the PLS-DA classifier for Genotype and the results of a univariate analysis against genotype.
    """)


@app.cell
def _(np, signif, signif_bpls_idx):
    # p-values significant for association with genotype in both the PLS analysis and linear regression
    common_idx = np.array([x for x in signif_bpls_idx if x in signif])
    # p-values significant only in PLS
    pls_idx = np.array([x for x in signif_bpls_idx if x not in signif])
    # p-values significant only for linear regression
    reg_idx = np.array([x for x in signif if x not in signif_bpls_idx])
    return common_idx, pls_idx, reg_idx


@app.cell
def _(X_1, common_idx, pls_idx, plt, ppm, reg_idx):
    plt.figure()
    plt.plot(ppm, X_1.mean(axis=0))
    #plt.scatter(ppm[signif], X.mean(axis=0)[signif], c='red', s=30)
    plt.scatter(ppm[reg_idx], X_1.mean(axis=0)[reg_idx], c='red', s=30)
    plt.scatter(ppm[pls_idx], X_1.mean(axis=0)[pls_idx], c='orange', s=30)
    plt.scatter(ppm[common_idx], X_1.mean(axis=0)[common_idx], c='green', s=30)
    plt.xlabel('$\\delta$ppm')
    plt.ylabel('Intensity')
    plt.gca().invert_xaxis()
    plt.legend(['Mean Spectrum', 'Linear regression only', 'PLS only', 'Both'])
    plt.show()


if __name__ == "__main__":
    app.run()
