"""
Generate the marimo versions of the tutorial notebooks from the Jupyter notebooks.

The Jupyter notebooks (.ipynb files in the main folder) are the reference version of the tutorials. Run this
script from the main folder of the repository, after changing any of them, to update the marimo versions:

    python marimo_notebooks/convert_from_jupyter.py

Requires the marimo package (pip install marimo).
"""
import json
import os
import re
import subprocess
import sys
import tempfile

NOTEBOOKS = {
    "Import, scaling & normalisation.ipynb": "import_scaling_normalisation.py",
    "Multivariate Analysis - PCA.ipynb": "multivariate_analysis_pca.py",
    "Multivariate Analysis - Supervised Analysis with PLS-DA.ipynb": "multivariate_analysis_plsda.py",
    "Univariate Analysis.ipynb": "univariate_analysis.py",
    "Power Analysis.ipynb": "power_analysis_tutorial.py",
}

DATA_URL = "https://raw.githubusercontent.com/Gscorreia89/chemometrics-tutorials/master/data/"

# Cell added before the first cell which reads the data. The marimo notebooks can be run from the main folder
# of the repository, from the marimo_notebooks folder, or without a local copy of the data (for example in molab)
DATA_DIR_CELL = '''# Location of the data files: the 'data' folder of the repository if it is available,
# otherwise the files are read directly from the GitHub repository
import os

if os.path.isdir("./data"):
    data_dir = "./data/"
elif os.path.isdir("../data"):
    data_dir = "../data/"
else:
    data_dir = "{0}"
'''.format(DATA_URL)

# Packages required by each notebook (inline script metadata, used by marimo to install them)
COMMON = ["marimo", "numpy>=2.0", "pandas>=2.2.3", "matplotlib>=3.9", "plotly>=6"]
DEPENDENCIES = {
    "Import, scaling & normalisation.ipynb": COMMON + ["pyChemometrics>=0.14"],
    "Multivariate Analysis - PCA.ipynb": COMMON + ["pyChemometrics>=0.14"],
    "Multivariate Analysis - Supervised Analysis with PLS-DA.ipynb": COMMON + ["pyChemometrics>=0.14", "scikit-learn>=1.8"],
    "Univariate Analysis.ipynb": COMMON + ["statsmodels>=0.14"],
    "Power Analysis.ipynb": COMMON + ["pyChemometrics>=0.14", "scikit-learn>=1.8",
                                      "power-simulator @ git+https://github.com/Gscorreia89/"
                                      "power-analysis-simulations.git"],
}


def prepare(notebook):
    """Changes to the code cells of a Jupyter notebook, before the conversion."""
    cells = []
    data_cell_added = False
    for cell in notebook["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code":
            if not source.strip():
                continue
            # the figures are always shown inside a marimo notebook
            source = re.sub(r"^%matplotlib.*$", "", source, flags=re.MULTILINE)
            if not re.sub(r"^\s*#.*$", "", source, flags=re.MULTILINE).strip():
                continue
            if "./data/" in source:
                if not data_cell_added:
                    cells.append({"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
                                  "source": DATA_DIR_CELL})
                    data_cell_added = True
                # results are only saved when there is a local data folder
                source = re.sub(r"^(\s*)(\S.*(?:savetxt|to_csv)\(.*)$",
                                r"\1if not data_dir.startswith('http'):\n\1    \2", source, flags=re.MULTILINE)
                source = re.sub(r"""(["'])\./data/""", r"data_dir + \1", source)
            cell = dict(cell, source=source, outputs=[], execution_count=None)
        elif re.fullmatch(r"The next cell sets up the figure display mode\..*", source.strip(), flags=re.DOTALL):
            # text about the Jupyter figure display mode
            continue
        cells.append(cell)
    return dict(notebook, cells=cells)


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(out_dir)
    for name, target in NOTEBOOKS.items():
        with open(os.path.join(root, name), encoding="utf-8") as handle:
            notebook = prepare(json.load(handle))
        with tempfile.TemporaryDirectory() as folder:
            temporary = os.path.join(folder, "notebook.ipynb")
            with open(temporary, "w", encoding="utf-8") as handle:
                json.dump(notebook, handle)
            converted = os.path.join(folder, "notebook.py")
            subprocess.run([sys.executable, "-m", "marimo", "convert", temporary, "-o", converted], check=True,
                           stdout=subprocess.DEVNULL)
            with open(converted, encoding="utf-8") as handle:
                code = handle.read()
        header = "# /// script\n# requires-python = \">=3.12\"\n# dependencies = [\n"
        header += "".join('#     "{0}",\n'.format(dependency) for dependency in DEPENDENCIES[name])
        header += "# ]\n# ///\n# Generated from \"{0}\" with convert_from_jupyter.py: do not edit directly.\n\n".format(name)
        with open(os.path.join(out_dir, target), "w", encoding="utf-8") as handle:
            handle.write(header + code)
        print("{0} -> marimo_notebooks/{1}".format(name, target))


if __name__ == "__main__":
    main()
