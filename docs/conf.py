"""Sphinx configuration for vemkit."""

import vemkit

project = "vemkit"
author = "Gianmarco Manzini"
copyright = "2026, Gianmarco Manzini"
version = vemkit.__version__
release = vemkit.__version__

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
]
napoleon_numpy_docstring = True
napoleon_google_docstring = False

exclude_patterns = ["_build"]

# shapes in "Returns" sections such as "(n_dofs,)" are read as type names;
# names shared by several classes would give ambiguity warnings
suppress_warnings = ["ref.python"]
html_theme = "alabaster"
