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
#     "power-simulator @ git+https://github.com/Gscorreia89/power-analysis-simulations.git",
# ]
# ///
# Generated from "Power Analysis.ipynb" with convert_from_jupyter.py: do not edit directly.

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
    # Power Analysis
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In this notebook we use the simulation method described in [Blaise et al.](https://pubmed.ncbi.nlm.nih.gov/27116637/) to perform power and study design calculations for the statistical analysis methods shown in the other notebooks.

    This notebook contains simulation routines for power and sample size calculation for the following types of analyses:

    **Mass univariate analysis as shown in the "Univariate Analysis" notebook:** Estimate the power to identify all variables whose mean is different between controls and cases, conditional on sample size, effect size, $\alpha$, class size imbalance and multiple testing correction method employed.

    **PLS-DA models**: Determine how sample size, effect size, number of variables affected (size of the metabolic signature) and class imbalance affect the classification performance for a PLS-DA model.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Code import

    Import all the packages and configure notebook plotting mode. The power calculations use the [power-simulator](https://github.com/Gscorreia89/power-analysis-simulations) package, which must be installed together with pyChemometrics (see the README file).
    """)


@app.cell
def _():
    # Import the required python packages
    import numpy as np
    import pandas as pds
    import matplotlib.pyplot as plt
    import plotly.graph_objects as go
    import warnings
    from sklearn.exceptions import DataConversionWarning

    # Power analysis and plotting functions from the power-simulator package
    from power_simulator import (power_analysis, simulateLogNormal,
                                 plot_metric_heatmap, plot_metric_spectrum)

    # Seed for the random number generators, to obtain reproducible results
    random_seed = 350
    return (
        DataConversionWarning,
        go,
        np,
        pds,
        plot_metric_heatmap,
        plot_metric_spectrum,
        plt,
        power_analysis,
        random_seed,
        simulateLogNormal,
        warnings,
    )


@app.cell
def _(DataConversionWarning, warnings):
    # Set the data conversion warnings to appear only once to avoid repetition during CV
    warnings.filterwarnings("ignore", category=DataConversionWarning)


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
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Outlier removal

    Five samples were identified as outliers in the exploratory analysis (see the *Multivariate Analysis - PCA* notebook), due to a baseline distortion next to the water peak region. They are removed here as well, as in the other notebooks, so that they are not used to fit the generative model.
    """)


@app.cell
def _(X, Y1, Y2, np):
    # Row index of the outliers identified in the PCA notebook
    pca_outliers = np.array([36, 100, 106, 113, 117])
    X_1 = np.delete(X, pca_outliers, axis=0)
    Y1_1 = np.delete(Y1, pca_outliers, axis=0)
    Y2_1 = np.delete(Y2, pca_outliers, axis=0)
    print('Number of samples after outlier removal: {0}'.format(X_1.shape[0]))
    return X_1, Y1_1


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Plot all the spectra in the dataset.
    """)


@app.cell
def _(X_1, plt, ppm):
    # Plot the spectra in the dataset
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
    An interactive version of this plot can be made with *plotly*. Drag over a region to zoom into it (double-click to reset), and hover over a line to see the chemical shift and intensity. Click on a sample in the legend to hide or show it. To keep the plot responsive, only the first 10 spectra of each genotype are drawn.
    """)


@app.cell
def _(X_1, Y1_1, go, np, ppm):
    _fig = go.Figure()
    for genotype, name, colour in [(0, 'Wild-type', 'steelblue'), (1, 'sod-2 mutant', 'firebrick')]:
        for sample in np.where(Y1_1 == genotype)[0][:10]:
            _fig.add_trace(go.Scattergl(x=ppm, y=X_1[sample, :], mode='lines', line=dict(color=colour, width=1), name='{0} (row {1})'.format(name, sample), opacity=0.7, hovertemplate='ppm: %{x:.4f}<br>Intensity: %{y:.3g}'))
    _fig.update_layout(template='plotly_white', title='X matrix of spectra', xaxis_title='ppm', yaxis_title='Intensity', xaxis_autorange='reversed')
    _fig.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Power Analysis
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1) Univariate analysis

    In the next cells, an implementation of the simulation-based method described in [Blaise et al.](https://pubmed.ncbi.nlm.nih.gov/27116637/) is used to perform power calculations and sample size determination for a 2-group case-control study design, analysed with the univariate analysis scheme shown in the "Univariate Analysis" notebook. Power calculations are helpful to benchmark and explore the limitations of the study design and data analysis strategy used, and assist in the planning of a validation study.

    The method used here for power calculations in a mass univariate analysis setting contains the following steps:

     **1) Estimate a generative model for the metabolic profile data:** A log-normal distribution is fitted to each variable, and the empirical covariance matrix estimated from the data. These can be used to generate an arbitrary number of simulated "fake" samples, with distributional characteristics and correlation structure similar to the original data.

     **2) Introduce an artificial difference between cases and controls:** Using the generative model fitted in step 1, generate a series of artificial samples and randomly assign them to the case or control groups. To simulate class imbalance, `class_balance=` can be set to any value between 0 and 1.  Then, introduce a difference between the two groups by adding to the case group a value with a magnitude set by the user in the `effect_size=` argument. The effect size magnitude is parametrised using the *Cohen's d* measure $d = \frac{\mu_{cases} - \mu_{controls}}{\sigma_{pooled}}$.

    If `modification_type` is "correlation" (the default), all variables whose correlation with the variables to be modified has an absolute value equal to or higher than `weight_threshold` are modified as well. This option can be used to more realistically represent the expected patterns of change for a metabolic profiling dataset (e.g., all high resolution points corresponding to an NMR resonance are changed together).

     **3) Analyse the data using the statistical analysis and score the results:** Apply the statistical analysis procedure to be benchmarked (in this case, a one-way ANOVA test, which in this context is equivalent to the regression model used in the "Univariate Analysis" notebook) and estimate the differences between case and control and the corresponding one-way ANOVA *p-values*. The ANOVA test is applied to all variables in the metabolic matrix. The obtained *p-values* or *q-values* and the selected $\alpha$ rejection cut-off are used to score variables as "hits", if p-value or q-value < $\alpha$, or otherwise "non-hits". Together with the information of which variables were modified in step 2, the results are assigned as true positives (TP), false positives (FP), true negatives (TN) or false negatives (FN). The TP/FP/TN/FN counts are then used to estimate a series of metrics, such as the True Positive Rate (= statistical power) or False Discovery Rate.

     **4) Repeat the process multiple times and average results over all iterations:** The previous steps are repeated multiple times (set by the `n_repeats=` parameter; higher values improve the precision of the estimates) and the results averaged across the repeats to obtain Monte Carlo estimates for power and all other metrics estimated in step 3.
    """)


@app.cell
def _(X_1, Y1_1, data_dir, np, pds):
    #load the results of the univariate testing procedure
    univ_gen = pds.read_csv(data_dir + 'UnivariateAnalysis_Genotype.csv')
    signif = np.where(univ_gen['genotype_q-value'] < 0.05)[0]
    # Select significant peaks from univariate analysis 
    univ_signature_size = len(signif)
    X_controls = X_1[Y1_1 == 0, :]
    # Get the total size of the metabolic signature uncovered
    print('Number of wild-type samples used to fit the generative model: {0}'.format(X_controls.shape[0]))
    # Select only the samples with genotype = wild-type
    # (wild-type is encoded as 0 in the Y1 vector)
    print('Number of variables in the univariate signature: {0}'.format(univ_signature_size))
    return X_controls, signif


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Simulate the artificial samples

    Since all the power calculations in this notebook use the same pilot data, we fit the generative model and simulate the artificial samples only once, with the *simulateLogNormal* function, and reuse the same simulated samples in every calculation.

    The number of artificial samples to simulate must be large enough for the largest study to be tested. The univariate (ANOVA) calculations need 2 $\times$ the largest sample size per group, and the PLS-DA calculations twice as much, because an independent test set of the same size is also drawn. For the largest sample size used below (1000 per group) this means 4000 samples.
    """)


@app.cell
def _(X_controls, random_seed, simulateLogNormal):
    # Fit the generative model to the wild-type samples and simulate the artificial samples.
    # 'Estimate' means that the sample covariance matrix is used.
    # The correlation matrix of the simulated data is not needed here, and is not calculated
    simulated_data, _ = simulateLogNormal(X_controls, 'Estimate', 4500, random_state=random_seed,
                                          return_correlation=False)

    print("Simulated data: {0} samples and {1} variables".format(simulated_data.shape[0], simulated_data.shape[1]))
    return (simulated_data,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    To perform power calculations, use the *power_analysis* function. This function requires a "pilot" study data matrix (we will use the data from the wild-type in this example).

    List of arguments for the *power_analysis*:

    `data`: Data matrix to use (e.g. the data matrix from the pilot study). The generative model is fitted to it, and a new set of artificial samples simulated, every time the function is called. Can be None when `simulated_data` is given.

    `simulated_data`: Matrix of artificial samples simulated beforehand, to draw the samples from. When it is given, `data`, `simmodel` and `fakedata_size` are not used.

    `effect_size`: List of effect sizes to test.

    `sample_size`: List of sample sizes to test. Each value is the number of samples **per group**: with a balanced design, a sample size of 50 means 50 controls and 50 cases (100 samples in total).

    `n_repeats`: Number of times to repeat the simulation. A higher number of repeats improves the precision of the estimates, but can significantly increase the run-time of the simulations.

    `alpha`: Significance level $\alpha$ used to reject null-hypotheses when applicable.

    `variables_to_calculate`: `list` or `numpy.ndarray` containing the set of variables to modify. If None (default), the simulation is performed for all variables individually in the data.

    `fakedata_size`: Number of artificial samples to simulate from `data`. If this value is too small for the largest sample size requested, `fakedata_size` will be automatically adjusted.

    `model`: Type of method to benchmark. Either "ANOVA" (default) or "PLS-DA".

    `simmodel`: Generative model used to simulate the samples from `data`. "lognormal" (default), "zeroinflated" or "kdecopula".

    `random_state`: Seed for the random number generator. Set it to obtain the same results every time the simulation is run.

    `n_jobs`: Number of processes to use. The default (-1) is to use all the CPU cores available.

    The following arguments are passed on to the simulation routine of each model:

    `class_balance`: Proportion of cases in the entire dataset, used to model class imbalance. Default is 0.5.

    `multiple_testing_correction`: For the "ANOVA" model only. Multiple testing correction method to apply to the *p-values* ("fdr_by", "fdr_bh" or "bonferroni"). When set, the metrics are calculated both from the raw *p-values* and from the adjusted ones. Default is None (no correction).

    `modification_type`: Type of modification to perform. Default is "correlation", where all the variables whose correlation with the variables passed to `variables_to_calculate` has an absolute value equal to or higher than `weight_threshold` are also modified. The correlations are estimated automatically from the simulated data. Use `modification_type="specified"` to ignore the correlated variables, and modify only the variables requested.

    If `modification_type="correlation_weighted"` is chosen, the variables to modify are selected as in the correlation case, but the effect size added to each variable is multiplied by its correlation with the variables in `variables_to_calculate`.

    `weight_threshold`: Correlation threshold to decide whether or not a variable should be modified. Default is 0.8.

    The *power_analysis* routine can be used in multiple ways. In the next cell, we use it to examine the power achieved over multiple effect and sample size combinations for a single pre-specified variable.
    """)


@app.cell
def _(np, power_analysis, ppm, random_seed, simulated_data):
    # get the variable index corresponding to ppm = 2.0725
    which_var = np.array([np.argmin(np.abs(ppm - 2.0725))])

    power_simulation_1Var = power_analysis(None, effect_size=np.array([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]),
                          sample_size=np.array([25, 50, 75, 100, 125, 150, 175, 200, 225, 250, 1000]), alpha=0.05, model='ANOVA',
                          simulated_data=simulated_data, n_repeats=20,
                          variables_to_calculate=which_var, multiple_testing_correction='fdr_by',
                          random_state=random_seed)
    return (power_simulation_1Var,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Use the *plot_metric_heatmap* to visualise the performance estimates for a given variable or "signature" (set of variables modified in tandem).

    The first argument passed to *plot_metric_heatmap* should be an output of the *power_analysis* function.
    `which_var` specifies which of the variables/signatures in that output to plot (0 for the first one).

    The following metrics are automatically calculated by the *power_analysis* function:

        "True Positive Rate" (same as power, recall or sensitivity)
        "False Positive Rate"
        "True Negative Rate" (same as specificity)
        "False Negative Rate"
        "False Discovery Rate"
        "Positive Predictive Value" (same as precision)
        "Negative Predictive Value"
        "False Omission Rate"
        "Accuracy"
        "F1" (F1 score)

    The default value for `metric` is the "True Positive Rate". If `plot_multiple_testing=True`, the multiple testing adjusted results are plotted (these are only available when `multiple_testing_correction` was set in the *power_analysis* call), otherwise (`=False`, the default value) the metric value plotted is the one estimated from the raw unadjusted results.

    The `interpolation` argument is passed directly to the `matplotlib.pyplot.imshow` function. For a list of accepted arguments see [matplotlib.pyplot.imshow](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.imshow.html)
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The contour line marks the regions where power = 0.8 (can be modified with the `contour_level` argument).

    Inspection of the plot shows that with 25 samples per group, power levels above 80% are only achieved for large effect sizes (approximately 0.9 or more). Between 50 and 100 samples per group are needed for an effect size of 0.5, and approximately 175 to 200 per group for an effect size of 0.3. Small effect sizes (0.2 or less) require a very large study (more than 250 samples per group for an effect size of 0.2) to reach power = 80%, and an effect size of 0.1 is not reliably detected even with 1000 samples per group.

    **Note**: The estimates in this plot are averages over a small number of repeats (`n_repeats=20`) and of variables, so the contour line is not smooth. Increase `n_repeats` to obtain more precise estimates.
    """)


@app.cell
def _(plot_metric_heatmap, plt, power_simulation_1Var):
    _ax = plot_metric_heatmap(power_simulation_1Var, which_var=0, interpolation='none', metric='True Positive Rate', contour_level=0.8, plot_multiple_testing=False)
    _ax.set_xlabel('Sample size (per group)')
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    If `plot_multiple_testing=True` the metrics estimated from the multiple testing adjusted values are plotted instead. The Benjamini-Yekutieli FDR-correction method is particularly stringent, and severely reduces statistical power. An effect size of 1 now requires approximately 75 samples per group to be reliably detected (instead of 25 or fewer), an effect size of 0.5 more than 250 per group, and an effect size of 0.3 close to 1000 per group.
    """)


@app.cell
def _(plot_metric_heatmap, plt, power_simulation_1Var):
    _ax = plot_metric_heatmap(power_simulation_1Var, which_var=0, plot_multiple_testing=True, metric='True Positive Rate', interpolation='bicubic')
    _ax.set_xlabel('Sample size (per group)')
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The same results can be shown as an interactive heatmap with *plotly*, where hovering over a cell shows the exact effect size, sample size and estimated power. The function defined in the next cell accepts any output of the *power_analysis* function, and is used here for the results without and with the multiple testing correction.
    """)


@app.cell
def _(go, np, power_simulation_1Var):
    def interactive_heatmap(analysis_output, which_var=0, metric='True Positive Rate', plot_multiple_testing=False,
                            title=None):
        results = analysis_output[which_var]
        if plot_multiple_testing:
            results = results['Adjusted']
        # Mean of the metric over the repeats: effect sizes in rows, sample sizes in columns
        metric_mean = np.mean(results[metric], axis=2)

        fig = go.Figure(go.Heatmap(z=metric_mean,
                                   x=[str(size) for size in results['Sample Size']],
                                   y=[str(np.round(effect, 2)) for effect in results['Effect Size']],
                                   colorscale='Blues', zmin=0, zmax=1, colorbar=dict(title=metric),
                                   hovertemplate='Sample size (per group): %{x}<br>Effect size: %{y}<br>'
                                                 + metric + ': %{z:.2f}<extra></extra>'))
        fig.update_layout(template='plotly_white', title=title, xaxis_title='Sample size (per group)', yaxis_title='Effect Size',
                          xaxis_type='category', yaxis_type='category')
        return fig

    interactive_heatmap(power_simulation_1Var, title='Single variable, without multiple testing correction').show()
    return (interactive_heatmap,)


@app.cell
def _(interactive_heatmap, power_simulation_1Var):
    interactive_heatmap(power_simulation_1Var, plot_multiple_testing=True,
                        title='Single variable, Benjamini-Yekutieli correction').show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The `variables_to_calculate` argument can also accept a 2D array (i.e., np.array([[2, 43, 5], [2, 356, 247]])), where each row contains integers representing the column index of variables to test.

    In this case, all of the variables in each row of the array will be modified together. This option is useful to assess the power to detect changes in entire signatures as opposed to a single variable only. In the cell below we apply this functionality to perform power calculations for the detection of the entire signature uncovered in the "Univariate Analysis" notebook.
    """)


@app.cell
def _(np, power_analysis, random_seed, signif, simulated_data):
    power_simulation_univariate_signature = power_analysis(None, np.array([0, 0.1, 0.2, 0.3, 0.4, 0.5]),
                          np.array([25, 50, 75, 100, 150, 200, 250]), alpha=0.05, model='ANOVA',
                          simulated_data=simulated_data, n_repeats=50,
                          variables_to_calculate=np.array([signif]), random_state=random_seed)
    return (power_simulation_univariate_signature,)


@app.cell
def _(plot_metric_heatmap, plt, power_simulation_univariate_signature):
    _ax = plot_metric_heatmap(power_simulation_univariate_signature, which_var=0, plot_multiple_testing=False, metric='True Positive Rate', interpolation='bicubic')
    _ax.set_xlabel('Sample size (per group)')
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Setting `variables_to_calculate` to None will evaluate all of the variables.

    **Note**: The run-time of the simulation depends on the combination of number of variables, sample sizes, effect sizes and number of repeats. For this dataset (8600 variables, a single effect and sample size combination) it takes several minutes.
    """)


@app.cell
def _(np, power_analysis, random_seed, simulated_data):
    power_simulation_whole_set = power_analysis(None, np.array([0.35]),
                          np.array([175]), alpha=0.05, model='ANOVA',
                          simulated_data=simulated_data, n_repeats=15,
                          variables_to_calculate=None, random_state=random_seed)
    return (power_simulation_whole_set,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The *plot_metric_spectrum* plots the levels of power or other metric over a representative spectrum.
    """)


@app.cell
def _(
    X_controls,
    np,
    plot_metric_spectrum,
    plt,
    power_simulation_whole_set,
    ppm,
):
    _ax = plot_metric_spectrum(power_simulation_whole_set, ref_spectrum=np.median(X_controls, axis=0), xvar=ppm, plot_multiple_testing=False)
    _ax.set_xlabel('$\\delta$ppm')
    _ax.invert_xaxis()
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The interactive version of this plot can be made with *plotly*. Drag over a region of the spectrum to zoom into it (double-click to reset), and hover over a point to see its chemical shift, intensity and estimated power.
    """)


@app.cell
def _(X_controls, go, np, power_simulation_whole_set, ppm):
    # Mean power over the repeats, for each variable
    power_per_variable = np.array([np.mean(res['True Positive Rate']) for res in power_simulation_whole_set])
    median_spectrum = np.median(X_controls, axis=0)
    _fig = go.Figure()
    _fig.add_trace(go.Scattergl(x=ppm, y=median_spectrum, mode='lines', line=dict(color='lightgrey', width=1), hoverinfo='skip', showlegend=False))
    _fig.add_trace(go.Scattergl(x=ppm, y=median_spectrum, mode='markers', showlegend=False, marker=dict(color=power_per_variable, size=4, colorscale='Blues', cmin=0, cmax=1, showscale=True, colorbar=dict(title='Power')), customdata=power_per_variable, hovertemplate='ppm: %{x:.4f}<br>Intensity: %{y:.3g}<br>Power: %{customdata:.2f}<extra></extra>'))
    _fig.update_layout(template='plotly_white', title='Power for each variable (effect size = 0.35, 175 samples per group)', xaxis_title='ppm', yaxis_title='Intensity (a.u.)', xaxis_autorange='reversed')
    _fig.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Note:** When using pre-existing datasets and their analysis results to infer power and sample size calculations, it is recommended to explore a wide range of effect sizes different from the ones found in the original analysis. Small sample sizes can lead to detection of inflated effect sizes in statistical analysis, and a post-hoc power analysis assuming these effect sizes to be genuine will give optimistic power and sample size estimates.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2) PLS-DA

    The simulation scheme used in the next cells to perform design calculations for a PLS-DA analysis of a 2-group case-control design is similar to the one used in the univariate case:

     **1) Estimate a generative model for the metabolic profile data:** This step is performed in the same manner as in the univariate case.

     **2) Introduce an artificial difference between cases and controls:** The effect size modification is also parametrised using the *Cohen's d* measure. However, to benchmark a PLS-DA model, the modifications are repeated for a training and an independent test set.

     **3) Analyse the data using the statistical analysis and score the results:** The PLS-DA model is fitted using only data from the training set. It is then used to classify the samples on the test set. The performance metrics for the PLS-DA simulation are calculated based on the test set samples classification results, and not on retrieval of modified variables.

     **4) Repeat the process multiple times and average results over all iterations:** Same as in the univariate case.

    The main difference is that the results are scored based on the sample classification performance (quality of the prediction) and not on the retrieval of the modified variables. All options and variable modification schemes shown for the univariate case apply (one variable at a time, signature modification, *etc*).
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The following arguments are specific to a PLS-DA model:

    `n_components_criteria`: If 'fixed', fit PLS-DA models with a set number of components. If 'scree' find the best number of components for each simulated dataset using cross-validation and the Q2Y metric, as shown in the "Multivariate Analysis - Supervised Analysis with PLS-DA" notebook.

    `n_components`: Number of PLS components to use. If `n_components_criteria` is 'scree' this value is interpreted as the maximum number of components to try for each model during the parameter selection.

    `test_set_proportion`: Proportion of samples in the test set compared to the training set. By default it is set to 1 (test and training set sample sizes are identical).

    `xscaler`: Scaling object for the X matrix (for example, a pyChemometrics *ChemometricsScaler*). By default, unit variance scaling is used.

    The PLS-DA models are fitted with the *ChemometricsPLSDA* object from the pyChemometrics package.
    """)


@app.cell
def _(np, power_analysis, random_seed, signif, simulated_data):
    power_simulation_pls_da_signature = power_analysis(None, np.array([0, 0.1, 0.2, 0.3, 0.4, 0.5]),
                          np.array([25, 50, 75, 100, 150, 200, 250, 1000]), model='PLS-DA',
                          simulated_data=simulated_data, n_repeats=10,
                          variables_to_calculate=np.array([signif]), n_components=5, 
                          n_components_criteria='fixed', random_state=random_seed)
    return (power_simulation_pls_da_signature,)


@app.cell
def _(plot_metric_heatmap, plt, power_simulation_pls_da_signature):
    _ax = plot_metric_heatmap(power_simulation_pls_da_signature, which_var=0, plot_multiple_testing=False, metric='True Positive Rate', interpolation='bicubic')
    _ax.set_xlabel('Sample size (per group)')
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    For a PLS-DA multivariate model, the proportion of variables modified (size of the signature) also affects the performance of the method and its capacity to pick up the biological effect. Contrast the results below with the validation of the signature above. For similar effect and sample size combinations, with the same number of components, the power achieved is reduced when the size of the signature is smaller (5 variables, plus the variables correlated with them, which are also modified by default). For example, with 100 samples per group the full signature reaches a True Positive Rate of 80% for an effect size of approximately 0.15, while the 5 variable signature requires an effect size of approximately 0.35.

    **Note**: In the PLS-DA simulations the metrics are calculated using the sample classification. Since a random classifier has a 50% chance of picking the correct class on a balanced dataset, the lower expected null level for True Positive Rate/Power/Recall is 0.5 and not 0 as in the univariate case.
    """)


@app.cell
def _(X_controls, np, power_analysis, random_seed, simulated_data):
    # Randomly pick 5 variables, and pass them as a single signature.
    rng = np.random.default_rng(random_seed)
    random_vars = np.array([rng.choice(X_controls.shape[1], 5, replace=False)])

    power_simulation_pls_da_small_signature = power_analysis(None, np.array([0, 0.1, 0.2, 0.3, 0.4, 0.5]),
                          np.array([25, 50, 75, 100, 150, 200, 250, 1000]), model='PLS-DA',
                          simulated_data=simulated_data, n_repeats=10,
                          variables_to_calculate=random_vars, n_components=5, 
                          n_components_criteria='fixed', random_state=random_seed)
    return (power_simulation_pls_da_small_signature,)


@app.cell
def _(plot_metric_heatmap, plt, power_simulation_pls_da_small_signature):
    _ax = plot_metric_heatmap(power_simulation_pls_da_small_signature, which_var=0, plot_multiple_testing=False, metric='True Positive Rate')
    _ax.set_xlabel('Sample size (per group)')
    plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We recommend using the PLS-DA sample size determination model to design biomarker validation studies, where the predictive capacity of the biomarker signature is the main aspect to validate.
    """)


if __name__ == "__main__":
    app.run()
