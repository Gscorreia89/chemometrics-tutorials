# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "numpy>=2.0",
#     "pandas>=2.2.3",
#     "matplotlib>=3.9",
#     "plotly>=6",
#     "statsmodels>=0.14",
# ]
# ///
# Generated from "Univariate Analysis.ipynb" with convert_from_jupyter.py: do not edit directly.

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
    # Univariate Analysis
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In this notebook we will perform a *univariate* analysis of the *C. elegans* dataset, as an alternative to the multivariate PLS-DA analysis.

    This analysis is comprised of the following steps:

    1) For each signal in a given chemical shift position (ppm) we fit a linear regression model explaining variance in signal intensity based on a set of fixed covariates (age and genotype). This model will be used to test for significant differences in signal intensity between genotypes.

    2) After obtaining the *p-values* and regression coefficient estimates from step 1), multiple testing correction is applied to control the number of false positives.

    3) As an extra step to assess robustness of findings, we also perform bootstrap resampling of the models fitted in 1), to obtain confidence intervals for the regression coefficients.

    4) Visualisation of the regions of the spectrum associated with each covariate of interest, using Manhattan and volcano plots, and of the signal intensities behind the strongest associations.

    In this example we use linear regression to fit a model and then perform statistical hypothesis tests, but these analyses can be performed also by using *t-tests*, one-way and two-way ANOVA models directly, or even their non-parametric equivalent.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Package import and environment setup
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Import all the packages and configure notebook plotting mode.
    """)


@app.cell
def _():
    # Import the required python packages
    import numpy as np
    import pandas as pds
    import matplotlib.pyplot as plt
    import statsmodels.formula.api as smf
    import plotly.graph_objects as go

    from statsmodels.stats.multitest import multipletests

    return go, multipletests, np, pds, plt, smf


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Data Import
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
    # The files have no header row: header=None keeps the first sample
    X = pds.read_csv(data_dir + "X_spectra.csv", header=None).values
    Y = pds.read_csv(data_dir + "worm_yvars.csv", delimiter=',', header=None)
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

    For the linear regression models, we will also generate a pandas DataFrame containing the metabolic and class variables. This is done to take advantage of the more explicit `formula` syntax from the *statsmodels* package.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Outlier removal

    Five samples were identified as outliers in the exploratory analysis (see the *Multivariate Analysis - PCA* notebook), due to a baseline distortion next to the water peak region. They are removed here as well, so that the results can be compared with the ones of the PLS-DA model, which was fitted without them.
    """)


@app.cell
def _(X, Y1, Y2, np):
    # Row index of the outliers identified in the PCA notebook
    pca_outliers = np.array([36, 100, 106, 113, 117])
    X_1 = np.delete(X, pca_outliers, axis=0)
    Y1_1 = np.delete(Y1, pca_outliers, axis=0)
    Y2_1 = np.delete(Y2, pca_outliers, axis=0)
    print('Number of samples after outlier removal: {0}'.format(X_1.shape[0]))
    return X_1, Y1_1, Y2_1


@app.cell
def _(X_1, Y1_1, Y2_1, pds):
    dataset = pds.DataFrame(X_1)
    dataset.insert(0, 'Y', Y1_1)
    dataset.insert(1, 'Y2', Y2_1)
    dataset.columns = dataset.columns.astype(str)
    # Prepare the dataframe for use with model fitting
    varnames = 'ppm_' + dataset.columns[2:]
    newnames = ['Genotype', 'Age']
    newnames.extend(varnames)
    dataset.columns = newnames
    return (dataset,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Plot the spectra in the dataset.
    """)


@app.cell
def _(X_1, plt, ppm):
    # Plot the dataset
    plt.figure()
    plt.plot(ppm, X_1.T)
    plt.title('X matrix of spectra')
    plt.xlabel('$\\delta$ppm')
    plt.gca().invert_xaxis()
    plt.ylabel('Intensity')
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Linear regression modelling - effect of genotype
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We start by assessing the effect of genotype on the intensity of each individual spectral signal using linear regression.

    This model is equivalent to a 2-sample (each of the genotypes) *t-test* on signal intensity or a 1-way ANOVA with Genotype as a single discrete covariate/factor. Other modelling alternatives are possible, for example, logistic regression.

    The results from this model should be comparable with a PLS-DA model regressing the genotype (Y) on the metabolic profile variables (X). Note how the $R^{2}Y$ in the PLS-DA model refers to how well the metabolic profile is able to predict genotype, while for the linear models $r^{2}$ measures how much of "metabolite" variability is explained by genotype.

    In the next cell we will iteratively fit the same regression model, Metabolite(y) ~ Genotype for each metabolic profile variable (a given point in the chemical shift *x-axis* in $\delta$ppm) value.

    For each model, we obtain the calculated $r^{2}$ (variance explained),
    regression coefficients ($\beta$) for each covariate (Genotype only for this first model) and the *p-value* of a two-tailed Wald test ($\beta$ significantly different from 0).
    """)


@app.cell
def _(dataset, np, smf):
    # Lists to store the information
    # p-value for the genotype effect
    pval_genonly = list()
    # regression coefficient for the genotype effect
    beta_genonly = list()
    # P-value for the F-test 
    fpval_genonly = list()
    # r2 for the regression model
    r2_genonly = list()
    for _curr_variable in dataset.iloc[:, 2:]:
    # Fit each column with a spectral variable
        _fm = _curr_variable + ' ~ C(Genotype)'
        _mod = smf.ols(formula=_fm, data=dataset)  # Formula for current variable 
        _res = _mod.fit()
        pval_genonly.append(_res.pvalues.iloc[1])
        beta_genonly.append(_res.params.iloc[1])
        fpval_genonly.append(_res.f_pvalue)
        r2_genonly.append(_res.rsquared)
    pval_genonly = np.array(pval_genonly)
    beta_genonly = np.array(beta_genonly)
    r2_genonly = np.array(r2_genonly)
    fpval_genonly = np.array(fpval_genonly)
    return beta_genonly, fpval_genonly, pval_genonly, r2_genonly


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Linear modelling per variable - with adjustment for age
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Adjustment for other covariates and potential confounders can be easily incorporated in linear regression.
    In this case, genotype and age will be modelled together. The confounding variation caused by Age will be separated from the effect of genotype.

    In the next cell we will iteratively fit the same regression model, Metabolite(y) ~ Genotype + Age for each metabolic profile variable (ppm) value.

    For each model, we obtain the calculated $r^{2}$ (variance explained),
    regression coefficients ($\beta$) for each covariate (Genotype and Age) and the *p-value* of a two-tailed Wald test ($\beta$ significantly different from 0).
    """)


@app.cell
def _(dataset, np, smf):
    # Generate lists to store the results for each variable. 
    pval_gen = list()
    pval_age = list()
    # beta_gen = the values for the genotype regression coefficients
    # pval_gen = the p-values for the genotype regression coefficient
    # beta_age = the values for the age regression coefficients 
    # pval_age = the p-values for the age regression coefficient 
    beta_gen = list()
    # r2 = r-squared value for the entire regression model
    # fpval = the p-value for the F-test of the model's r-squared
    beta_age = list()
    fpval = list()
    r2 = list()
    for _curr_variable in dataset.iloc[:, 2:]:
        _fm = _curr_variable + ' ~ C(Genotype) + C(Age)'
        _mod = smf.ols(formula=_fm, data=dataset)
        _res = _mod.fit()
        pval_gen.append(_res.pvalues.iloc[1])
        pval_age.append(_res.pvalues.iloc[2])
        beta_gen.append(_res.params.iloc[1])  # Fit each column
        beta_age.append(_res.params.iloc[2])
        fpval.append(_res.f_pvalue)
        r2.append(_res.rsquared)
    pval_gen = np.array(pval_gen)
    beta_gen = np.array(beta_gen)
    pval_age = np.array(pval_age)
    beta_age = np.array(beta_age)
    r2 = np.array(r2)
    fpval = np.array(fpval)
    return beta_age, beta_gen, fpval, pval_age, pval_gen, r2


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Linear modelling per variable - genotype and age interaction
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The model above assumes that the effect of genotype is the same in younger and older worms. This assumption can be tested by adding an *interaction* term between the two covariates: Metabolite(y) ~ Genotype + Age + Genotype $\times$ Age.

    The regression coefficient of the interaction term measures how much the difference between genotypes changes with age. If it is significantly different from 0, the effect of genotype on that signal depends on the age of the worms, and a single "genotype effect" does not describe it well.

    **Note**: when an interaction term is present, the interpretation of the other coefficients changes. The Genotype coefficient is no longer an average effect of genotype: it is the difference between genotypes in the reference age group only (the younger worms, encoded as 0).
    """)


@app.cell
def _(dataset, np, smf):
    # pval_int = the p-value for the genotype x age interaction term
    # beta_int = the regression coefficient for the interaction term
    pval_int = list()
    beta_int = list()
    for _curr_variable in dataset.iloc[:, 2:]:
        _fm = _curr_variable + ' ~ C(Genotype) * C(Age)'
        _mod = smf.ols(formula=_fm, data=dataset)
        _res = _mod.fit()  # Fit each column. 'A * B' in a formula is expanded to A + B + A:B
        pval_int.append(_res.pvalues.iloc[3])
        beta_int.append(_res.params.iloc[3])
    pval_int = np.array(pval_int)
    beta_int = np.array(beta_int)  # Coefficient order: intercept, genotype, age, genotype:age interaction
    return beta_int, pval_int


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Multiple testing correction

    One of the problems associated with carrying out a large amount of sequential univariate tests is the potentially high number of false positives. In this instance, we have performed 8600 tests, and at an $\alpha$ threshold of 0.05 the expected number of false positives due to chance alone is equal to $8600~\textrm{(number of tests)} \times 0.05~(\alpha) = 430$

    The set of *p-values* obtained by this multiple testing strategy should be corrected to restrict the expected large number of false positives.

    In this example we use the Benjamini-Yekutieli procedure to control the false discovery
    rate (FDR) of the sequential univariate testing procedure, the proportion of "false discoveries" (false positives) in the metabolic signature uncovered (the set of positive results/rejected null hypotheses from the 8600 univariate tests).

    Alternatively, Family-Wise error rate (FWER) correction methods, such as the Bonferroni correction can be used. These re-calibrate the significance threshold so that the FWER, the probability of having one or more false positives in the entirety of the analysis, is kept at a nominal $\alpha$ level (typically 0.05). FWER correction methods tend to be more stringent than FDR correction methods, but the concept of False discovery rate control is particularly suited for metabolic profiling analyses, because FDR control methods aim at controlling the general "quality" (proportion of false positives) of the uncovered signatures.

    **Note**: When using FWER adjustment, we use the original *p-values* and simply adjust the $\alpha$ significance level to meet the FWER requirements. The Benjamini-Hochberg and Benjamini-Yekutieli adjustment procedures return new quantities, a set of *q-values* (one per original *p-value*). This new *q-value* should be interpreted in the context of the entire signature, and it specifies the estimated false discovery rate if all features with a *q-value* smaller than or equal to the cut-off are selected as hits. For example, setting a 0.05 cut-off implies that the obtained signature has an estimated false discovery rate of 5%.
    """)


@app.cell
def _(multipletests, pval_genonly):
    # Adjusting the first analysis without age
    by_res_gen_only = multipletests(pval_genonly, alpha=0.05, method='fdr_by')
    p_genonly_byadj = by_res_gen_only[1]
    return by_res_gen_only, p_genonly_byadj


@app.cell
def _(fpval, multipletests, pval_age, pval_gen):
    # Adjusting the analysis with genotype and age
    by_res_gen = multipletests(pval_gen, alpha=0.05, method='fdr_by')
    p_gen_byadj = by_res_gen[1]

    by_res_f = multipletests(fpval, alpha=0.05, method='fdr_by')
    p_byadj_f = by_res_f[1]

    by_res_age = multipletests(pval_age, alpha=0.05, method='fdr_by')
    p_age_byadj = by_res_age[1]
    return by_res_gen, p_age_byadj, p_gen_byadj


@app.cell
def _(multipletests, pval_int):
    # Adjusting the genotype x age interaction term
    by_res_int = multipletests(pval_int, alpha=0.05, method='fdr_by')
    p_int_byadj = by_res_int[1]
    return by_res_int, p_int_byadj


@app.cell
def _(by_res_gen, by_res_gen_only):
    #Number of significant features
    print("Number of features significantly associated with genotype")

    print("Without adjustment for age: {0}".format(sum(by_res_gen_only[0])))

    print("With adjustment for age: {0}".format(sum(by_res_gen[0])))


@app.cell
def _(by_res_int):
    print("Number of features with a significant genotype x age interaction: {0}".format(sum(by_res_int[0])))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    For the features with a significant interaction term, the difference between genotypes is not the same in younger and older worms, and the genotype coefficient from the additive model (Genotype + Age) is only an average of two different effects. These signals are worth inspecting separately for each age group (see the box plots at the end of this notebook).
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Comparison of multiple testing correction methods

    The number of significant features depends strongly on the correction method. The next cell applies three common methods to the same set of *p-values* (genotype effect, adjusted for age):

    - Bonferroni: controls the FWER, and is the most stringent.
    - Benjamini-Hochberg (BH): controls the FDR when the tests are independent or positively correlated.
    - Benjamini-Yekutieli (BY): controls the FDR under any type of dependency between tests, at the cost of statistical power.
    """)


@app.cell
def _(multipletests, pds, pval_gen):
    correction_methods = {'Bonferroni (FWER)': 'bonferroni',
                          'Benjamini-Hochberg (FDR)': 'fdr_bh',
                          'Benjamini-Yekutieli (FDR)': 'fdr_by'}

    correction_comparison = pds.DataFrame(
        {'Significant features': [multipletests(pval_gen, alpha=0.05, method=method)[0].sum()
                                  for method in correction_methods.values()]},
        index=list(correction_methods.keys()))
    correction_comparison


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Neighbouring points in an NMR spectrum are highly (and mostly positively) correlated, because each peak spans many data points. This is the type of dependency under which the Benjamini-Hochberg procedure is still valid, and it is therefore the most common choice in metabolic profiling. The Benjamini-Yekutieli procedure used in the remainder of this notebook is a more conservative option.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Features are spectral data points, not metabolites

    The numbers above count *data points* in the spectrum, not peaks or metabolites. A single peak spans many consecutive data points, and a single metabolite usually gives rise to several peaks. The number of metabolites associated with genotype is therefore much smaller than the number of significant features.

    A simple way to get a more realistic idea of the size of the signature is to count the contiguous regions of the spectrum where all points are significant.
    """)


@app.cell
def _(by_res_gen, np):
    # Count the contiguous runs of significant data points
    _significant = by_res_gen[0]
    # A region starts wherever a significant point follows a non-significant one
    region_starts = np.flatnonzero(np.diff(np.r_[False, _significant].astype(int)) == 1)
    print('Significant data points: {0}'.format(_significant.sum()))
    print('Contiguous significant regions: {0}'.format(region_starts.size))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Even this is an upper bound for the number of metabolites, since each metabolite can contribute multiple peaks, and peaks from different metabolites overlap. Assigning the significant regions to metabolites requires the statistical results to be interpreted together with the spectra.
    """)


@app.cell
def _(
    beta_genonly,
    data_dir,
    fpval_genonly,
    np,
    p_genonly_byadj,
    pds,
    ppm,
    pval_genonly,
    r2_genonly,
):
    results_dframe_genonly = pds.DataFrame(np.c_[ppm, pval_genonly, beta_genonly, p_genonly_byadj, r2_genonly, fpval_genonly], 
                                   columns=['ppm', 'genotype_p-value', 
                                            'genotype_beta', 'genotype_q-value', 'r2', 'f-test_pval'])
    if not data_dir.startswith('http'):
        results_dframe_genonly.to_csv(data_dir + 'UnivariateAnalysis_Genotype.csv', index=False)


@app.cell
def _(
    beta_age,
    beta_gen,
    data_dir,
    fpval,
    np,
    p_age_byadj,
    p_gen_byadj,
    pds,
    ppm,
    pval_age,
    pval_gen,
    r2,
):
    results_dframe = pds.DataFrame(np.c_[ppm, pval_gen, beta_gen, p_gen_byadj, pval_age, beta_age, p_age_byadj,
                                         r2, fpval], 
                                   columns=['ppm', 'genotype_p-value', 
                                            'genotype_beta', 'genotype_q-value', 'age_p-value', 'age_beta', 
                                            'age_q-value', 'r2', 'f-test_pval'])
    if not data_dir.startswith('http'):
        results_dframe.to_csv(data_dir + 'UnivariateAnalysis_Genotype_Age.csv', index=False)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A histogram of the *p-value* distribution. If there were no association between genotype and any of the signals, the *p-values* would be uniformly distributed between 0 and 1. Here the distribution is strongly skewed towards 0, which shows that genotype is associated with a large proportion of the spectrum.
    """)


@app.cell
def _(plt, pval_gen):
    plt.figure()
    plt.hist(pval_gen, 50)
    plt.xlabel("p-value (genotype effect, adjusted for age)")
    plt.ylabel("Number of variables")
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Saving the results for comparison with the PLS-DA modelling results. The steps for this comparison are in the **Multivariate analysis with PLS-DA notebook.**
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Model resampling - bootstrapping
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In the multivariate modelling steps, cross-validation was used during model validation to obtain uncertainty estimates for the quality of the PLS model and its parameters.

    In univariate analysis using linear regression or any other statistical test, jackknifing, bootstrapping and other cross-validation and resampling techniques can also be used to obtain confidence intervals for model parameters and statistics which do not rely on the distributional assumptions of the model (for example, normally distributed residuals with equal variance in all groups).

    Here we use the non-parametric bootstrap of cases: the samples (rows of the dataset) are resampled with replacement to generate a new dataset of the same size, and the model is fitted again. Repeating this many times gives the *bootstrap distribution* of each regression coefficient. The 2.5 and 97.5 percentiles of this distribution are a 95% confidence interval for the coefficient (the *percentile* bootstrap interval).
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Model bootstrapping
    Fitting 8600 models for each one of 1000 bootstrap resamples with the loop used above would take hours. Instead, we use the fact that the same design matrix (intercept, genotype and age) is shared by all the variables, and solve the least squares problem for all the 8600 variables at once with *numpy*. The regression coefficients obtained are exactly the same as the ones estimated by *statsmodels* for the Metabolite(y) ~ Genotype + Age model.

    Run time is less than 1 minute.
    """)


@app.cell
def _(X_1, Y1_1, Y2_1, beta_age, beta_gen, np):
    # Design matrix for the Metabolite(y) ~ Genotype + Age model: intercept, genotype and age
    design_matrix = np.c_[np.ones(X_1.shape[0]), Y1_1, Y2_1]

    def fit_coefficients(design, data):
        return np.linalg.lstsq(design, data, rcond=None)[0]  # Least squares fit of all the columns in data at once.
    coefficients = fit_coefficients(design_matrix, X_1)  # Returns one row per model term and one column per variable
    print('Same genotype coefficients: {0}'.format(np.allclose(coefficients[1], beta_gen)))
    # Check that this gives the same coefficients as the statsmodels fits above
    print('Same age coefficients: {0}'.format(np.allclose(coefficients[2], beta_age)))
    return design_matrix, fit_coefficients


@app.cell
def _(X_1, design_matrix, fit_coefficients, np):
    n_boot = 1000
    _rng = np.random.default_rng(seed=2023)
    n_samples = X_1.shape[0]
    boot_beta_gen = np.zeros((n_boot, X_1.shape[1]))
    boot_beta_age = np.zeros((n_boot, X_1.shape[1]))
    for boot_iter in range(n_boot):
        boot_sample = _rng.integers(0, n_samples, n_samples)
        boot_coefficients = fit_coefficients(design_matrix[boot_sample, :], X_1[boot_sample, :])
        boot_beta_gen[boot_iter, :] = boot_coefficients[1]
        boot_beta_age[boot_iter, :] = boot_coefficients[2]
    return boot_beta_age, boot_beta_gen


@app.cell
def _(boot_beta_age, boot_beta_gen, np):
    # 95% percentile bootstrap confidence intervals for the regression coefficients
    ci_gen_lower, ci_gen_upper = np.percentile(boot_beta_gen, [2.5, 97.5], axis=0)
    ci_age_lower, ci_age_upper = np.percentile(boot_beta_age, [2.5, 97.5], axis=0)

    # Bootstrap estimate of the standard error
    se_beta_gen = boot_beta_gen.std(axis=0, ddof=1)
    se_beta_age = boot_beta_age.std(axis=0, ddof=1)
    return ci_gen_lower, ci_gen_upper


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A 95% confidence interval which does not contain 0 corresponds to a two-tailed test at $\alpha$ = 0.05 *without* multiple testing correction. We can use this to check how well the bootstrap agrees with the Wald test *p-values* of the linear regression models.
    """)


@app.cell
def _(ci_gen_lower, ci_gen_upper, np, pval_gen):
    ci_excludes_zero = (ci_gen_lower > 0) | (ci_gen_upper < 0)

    print("Genotype coefficients with a bootstrap 95% CI excluding 0: {0}".format(ci_excludes_zero.sum()))
    print("Genotype coefficients with an uncorrected p-value < 0.05: {0}".format((pval_gen < 0.05).sum()))
    print("Agreement between the two: {0:.1f}%".format(100*np.mean(ci_excludes_zero == (pval_gen < 0.05))))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The two approaches agree for the vast majority of variables, which indicates that the conclusions of the linear models are not strongly affected by deviations from their distributional assumptions.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Visualisation of results
    We can now assess the regression coefficients obtained for each factor and the *p-value* corresponding to the two-tailed Wald t-test of $\beta \neq 0$
    """)


@app.cell
def _(beta_gen, ci_gen_lower, ci_gen_upper, plt, ppm):
    # Visualisation of regression coefficients with their bootstrap 95% confidence intervals
    _fig, _ax = plt.subplots()
    _ax.plot(ppm, beta_gen, linewidth=0.8, label='$\\beta$ estimate')
    _ax.fill_between(ppm, ci_gen_lower, ci_gen_upper, alpha=0.3, color='red', label='Bootstrap 95% CI')
    _ax.axhline(0, color='black', linewidth=0.5)
    _ax.set_xlabel('$\\delta$ppm')
    _ax.set_ylabel('$\\beta$ for genotype')
    _ax.invert_xaxis()
    _ax.legend()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A Manhattan plot combines the regression coefficient estimate with the magnitude of the *q-value* (the *p-value* adjusted for multiple testing). The first (estimated $\beta$) is encoded on the colourscale, while the negative base 10 logarithm of the *q-value* multiplied by the sign of the regression coefficient is plotted in the y axis. The dashed lines mark the significance threshold.

    The next cell defines a function to draw this plot.
    """)


@app.cell
def _(np, plt):
    def manhattan_plot(qvalues, beta, sig=0.05, xvalues=None, title="Manhattan plot"):
        # qvalues: p-values or adjusted p-values (q-values), one per variable
        # beta: regression coefficients (or other effect size estimate)
        # sig: significance threshold to draw
        # xvalues: position of each variable in the x axis (the ppm scale)
        if xvalues is None:
            xvalues = np.arange(qvalues.size)
        # Symmetric colourscale centred at 0. The limit is set at the 99th percentile of the
        # absolute coefficients, otherwise a few very intense peaks would dominate the colourscale
        max_beta = np.percentile(np.abs(beta), 99)

        fig, ax = plt.subplots()
        scatter_plot = ax.scatter(xvalues, np.sign(beta) * -np.log10(qvalues), s=10, c=beta,
                                  cmap='coolwarm', vmin=-max_beta, vmax=max_beta)
        ax.axhline(-np.log10(sig), linestyle='--', color='grey')
        ax.axhline(np.log10(sig), linestyle='--', color='grey')
        ax.set_title(title, loc='left')
        ax.set_ylabel(r"Sign($\beta$) $\times$ $-log_{10}$ q-value")
        ax.set_xlabel(r"$\delta$ppm")
        fig.colorbar(scatter_plot, label=r"$\beta$", extend='both')
        ax.invert_xaxis()
        plt.show()

    return (manhattan_plot,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The next figures contain a Manhattan plot style visualisation for the effect of the Age covariate...
    """)


@app.cell
def _(beta_age, manhattan_plot, p_age_byadj, ppm):
    manhattan_plot(p_age_byadj, beta_age, xvalues=ppm, title="Age")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ... for the effect of genotype...
    """)


@app.cell
def _(beta_gen, manhattan_plot, p_gen_byadj, ppm):
    manhattan_plot(p_gen_byadj, beta_gen, xvalues=ppm, title="Genotype (adjusted for age)")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ... and for the genotype $\times$ age interaction.
    """)


@app.cell
def _(beta_int, manhattan_plot, p_int_byadj, ppm):
    manhattan_plot(p_int_byadj, beta_int, xvalues=ppm, title=r"Genotype $\times$ age interaction")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    An interactive version of the Manhattan plot can be made with *plotly*. Hovering over a point shows its chemical shift, regression coefficient and *q-value*, and the plot can be zoomed to inspect individual peaks. It is here exemplified for the age covariate.
    """)


@app.cell
def _(beta_age, go, np, p_age_byadj, ppm):
    def interactive_manhattan(qvalues, beta, sig=0.05, xvalues=None, title="Manhattan plot"):
        if xvalues is None:
            xvalues = np.arange(qvalues.size)
        max_beta = np.percentile(np.abs(beta), 99)

        fig = go.Figure(go.Scattergl(
            x=xvalues, y=np.sign(beta) * -np.log10(qvalues), mode='markers',
            marker=dict(color=beta, size=5, colorscale='Bluered', cmin=-max_beta, cmax=max_beta,
                        showscale=True, colorbar=dict(title='beta')),
            customdata=np.c_[beta, qvalues],
            hovertemplate='ppm: %{x:.4f}<br>beta: %{customdata[0]:.3g}<br>q-value: %{customdata[1]:.3g}<extra></extra>'))
        # Significance threshold lines
        fig.add_hline(y=-np.log10(sig), line_dash='dash', line_color='grey')
        fig.add_hline(y=np.log10(sig), line_dash='dash', line_color='grey')
        fig.update_layout(template='plotly_white', title=title, xaxis_title='ppm', yaxis_title='Sign(beta) x -log10 q-value',
                          xaxis_autorange='reversed')
        return fig

    interactive_manhattan(p_age_byadj, beta_age, sig=0.05, xvalues=ppm, title="Age")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Volcano plot

    The volcano plot is another common way to display the results of a univariate analysis. Each variable is plotted according to its effect size (the regression coefficient, in the x axis) and its statistical significance (the negative base 10 logarithm of the *q-value*, in the y axis). The variables of most interest, with both a large effect and high significance, are found in the top left and top right corners.

    **Note**: the regression coefficients are in the units of signal intensity, so they are larger for the more intense peaks. A small coefficient with a very low *q-value* corresponds to a small but very consistent difference in a low intensity signal.
    """)


@app.cell
def _(beta_gen, np, p_gen_byadj, plt):
    _fig, _ax = plt.subplots()
    _significant = p_gen_byadj < 0.05
    _ax.scatter(beta_gen[~_significant], -np.log10(p_gen_byadj[~_significant]), s=8, color='grey', label='Not significant')
    _ax.scatter(beta_gen[_significant], -np.log10(p_gen_byadj[_significant]), s=8, color='red', label='q-value < 0.05')
    _ax.axhline(-np.log10(0.05), linestyle='--', color='grey')
    _ax.axvline(0, color='black', linewidth=0.5)
    _ax.set_title('Volcano plot - genotype (adjusted for age)', loc='left')
    _ax.set_xlabel('$\\beta$ for genotype')
    _ax.set_ylabel('$-log_{10}$ q-value')
    _ax.legend()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Signal intensity for the strongest associations

    A *q-value* and a regression coefficient are summaries, and it is good practice to always look at the data behind the strongest results. The next cell shows the signal intensity in the four groups of worms (genotype and age combinations) for the variables with the lowest *q-value* for the genotype effect, for the age effect and for the genotype $\times$ age interaction.

    For the variable with the strongest interaction, notice how the difference between the genotypes is not the same in the two age groups.
    """)


@app.cell
def _(X_1, Y1_1, Y2_1, np, p_age_byadj, p_gen_byadj, p_int_byadj, plt, ppm):
    top_variables = {'Genotype': np.argmin(p_gen_byadj), 'Age': np.argmin(p_age_byadj), 'Genotype $\\times$ age': np.argmin(p_int_byadj)}
    groups = [(0, 0), (1, 0), (0, 1), (1, 1)]
    group_labels = ['Wild-type\nL2', 'sod-2\nL2', 'Wild-type\nL4', 'sod-2\nL4']
    group_colors = ['tab:blue', 'tab:orange', 'tab:blue', 'tab:orange']
    _rng = np.random.default_rng(seed=0)
    _fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for _ax, (effect, variable) in zip(axes, top_variables.items()):
        group_data = [X_1[(Y1_1 == genotype) & (Y2_1 == age), variable] for genotype, age in groups]
        _ax.boxplot(group_data, showfliers=False)
        for position, (values, color) in enumerate(zip(group_data, group_colors), start=1):
            _ax.scatter(position + _rng.uniform(-0.15, 0.15, values.size), values, s=10, alpha=0.6, color=color)
        _ax.set_xticks(range(1, 5))
        _ax.set_xticklabels(group_labels)
        _ax.set_title('{0}\n{1:.4f} ppm'.format(effect, ppm[variable]), loc='left')
        _ax.set_xlabel('Genotype and age')
        _ax.set_ylabel('Intensity')
    _fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    app.run()
