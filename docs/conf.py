"""Sphinx configuration for the cmenpy documentation.

The docs source lives in ``docs/`` and is written in Markdown (MyST), while the
API reference is generated from the installed package with ``sphinx.ext.autodoc``
plus ``sphinx.ext.napoleon`` for the Google-style docstrings. The site uses the
``alabaster`` theme; ``make latexpdf`` builds the same sources as a PDF.
"""

import sys
from pathlib import Path

# Put the repository root on the path so autodoc can import `cmenpy` itself.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cmenpy  # noqa: E402

# --------------------------------------------------------------------------- #
# Project                                                                     #
# --------------------------------------------------------------------------- #

project = "cmenpy"
author = "LTSIM"
copyright = "2026, LTSIM"
version = cmenpy.__version__
release = version

# --------------------------------------------------------------------------- #
# General configuration                                                       #
# --------------------------------------------------------------------------- #

needs_sphinx = "8.2"

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.githubpages",
]

language = "en"

root_doc = "index"
source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

templates_path = ["_templates"]

# --------------------------------------------------------------------------- #
# Markdown (MyST)                                                             #
# --------------------------------------------------------------------------- #

# `colon_fence` gives `:::{note}` style directives, the inline/block `attrs`
# extensions cover the `{ .class }` / `{#anchor}` syntax the pages already use.
myst_enable_extensions = [
    "colon_fence",
    "attrs_inline",
    "attrs_block",
    # LaTeX math: `$...$`, `$$...$$` and bare `\begin{align}` environments.
    "dollarmath",
    "amsmath",
]

# Heading anchors so the published `page.md#some-heading` links keep resolving.
myst_heading_anchors = 6

# Docstrings wrap identifiers in single backticks the Markdown way; render those
# as literals instead of letting docutils treat them as implicit references.
default_role = "literal"

# --------------------------------------------------------------------------- #
# API reference: autodoc + napoleon                                           #
# --------------------------------------------------------------------------- #

autodoc_member_order = "bysource"
autodoc_class_signature = "separated"
autodoc_typehints = "signature"
autodoc_preserve_defaults = True
add_module_names = False
python_use_unqualified_type_names = True

autodoc_default_options = {
    "member-order": "bysource",
    "show-inheritance": True,
}

napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_param = True
napoleon_use_rtype = True
# The class docstrings carry `Attributes:` blocks that describe the same members
# autodoc documents via `:members:`. Left as directives, napoleon registers those
# names a second time and Sphinx fails with "duplicate object description";
# rendering them as `:ivar:` fields keeps the text without the extra objects.
napoleon_use_ivar = True
napoleon_use_admonition_for_notes = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
}

# Type aliases and NumPy annotations that resolve to nothing in the inventories.
nitpick_ignore = [
    ("py:class", "numpy.ndarray"),
    ("py:class", "numpy.typing.NDArray"),
    ("py:class", "typing.Any"),
    ("py:class", "typing.Self"),
    ("py:obj", "numpy._typing._array_like._SupportsArray"),
]

# Class docstrings and their `__init__` docstring are shown as one block, which
# matches the merged initializer the previous site had.
autoclass_content = "both"

# --------------------------------------------------------------------------- #
# HTML output                                                                 #
# --------------------------------------------------------------------------- #

html_theme = "alabaster"
html_theme_options = {
    "description": "Compute Metaheuristic Engine for Python",
    "github_user": "ltsim",
    "github_repo": "cmenpy",
    # The button is a third-party iframe; the page's "Edit on GitHub" link is enough.
    "github_button": False,
    # Wide enough for the 88-column code samples next to the sidebar.
    "page_width": "1180px",
    "sidebar_width": "260px",
    "show_powered_by": False,
}
html_sidebars = {
    "**": [
        "about.html",
        "searchfield.html",
        "navigation.html",
        "relations.html",
        "sourcelink.html",
    ]
}

html_static_path = ["assets"]
html_css_files = ["cmenpy.css"]
html_js_files = []

html_title = "cmenpy"
html_short_title = "cmenpy"
html_baseurl = "https://ltsim.github.io/cmenpy/"

html_context = {
    "display_github": True,
    "github_user": "ltsim",
    "github_repo": "cmenpy",
    "github_version": "main",
    "doc_path": "docs",
}

html_show_sphinx = False
html_show_copyright = True
html_permalinks = True

# No generated index/modindex pages: the old site never had them.
html_use_index = False
html_domain_indices = False

# GitHub Pages serves the project 404 from `<site>/404.html`, and the `dirhtml`
# builder would otherwise put the page at `/404/`. A self-contained file copied
# verbatim is what the host needs, so it goes in `html_extra_path`.
html_extra_path = ["_extra"]

# --------------------------------------------------------------------------- #
# LaTeX / PDF output                                                          #
# --------------------------------------------------------------------------- #

# XeLaTeX reads the arrows, box drawings and IPA symbols the guides use.
latex_engine = "xelatex"
latex_use_xindy = False
latex_documents = [
    # `toctree_only`: skip the web landing page, so each toctree entry is a
    # chapter instead of nesting under the home page's last heading.
    (root_doc, "cmenpy.tex", "cmenpy documentation", author, "manual", True),
]
latex_elements = {
    "papersize": "a4paper",
    # DejaVu instead of Sphinx's default GNU FreeFont, which is often missing.
    "fontpkg": r"""
\setmainfont{DejaVu Serif}
\setsansfont{DejaVu Sans}
\setmonofont{DejaVu Sans Mono}[Scale=MatchLowercase]
""",
    # No `fncychap` dependency: plain chapter headings.
    "fncychap": "",
}

# --------------------------------------------------------------------------- #
# epub / other builders                                                       #
# --------------------------------------------------------------------------- #

epub_title = project
epub_exclude_files = ["search.html"]
