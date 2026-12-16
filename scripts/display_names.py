"""
Shared, publication-quality display-name mapping, used by every figure
script in this paper so that no plotted text (legend, axis label, tick
label, title) ever shows a raw snake_case identifier like "mono_to_multi"
or "KernelRidge_RBF" -- only normal, readably spaced names.
"""

PROTOCOL_NAMES = {
    "mono_to_multi": "Monovalent → Multivalent",
    "multi_to_mono": "Multivalent → Monovalent",
    "random_split": "Random split (in-distribution)",
}

MODEL_NAMES = {
    "RandomForest": "Random Forest",
    "ExtraTrees": "Extra Trees",
    "GradientBoosting": "Gradient Boosting",
    "XGBoost": "XGBoost",
    "LightGBM": "LightGBM",
    "KNN": "k-Nearest Neighbors",
    "KernelRidge_RBF": "Kernel Ridge (RBF)",
    "SVR_RBF": "SVR (RBF)",
    "SVR_Linear": "SVR (Linear)",
    "Ridge": "Ridge",
    "Lasso": "Lasso",
    "ElasticNet": "Elastic Net",
    "BayesianRidge": "Bayesian Ridge",
    "MLP": "MLP",
    "GaussianProcess": "Gaussian Process",
}

FEATURE_SET_NAMES = {
    "magpie_only": "Composition only",
    "structural_only": "Structural only",
    "combined": "Combined",
}


def pretty_protocol(name):
    return PROTOCOL_NAMES.get(name, name.replace("_", " "))


def latex_protocol(name):
    """LaTeX-safe variant (math-mode \\rightarrow instead of a raw Unicode
    arrow, which pdflatex will not render without extra packages)."""
    return pretty_protocol(name).replace("→", "$\\rightarrow$")


def pretty_model(name):
    return MODEL_NAMES.get(name, name.replace("_", " "))


def pretty_feature(name):
    return FEATURE_SET_NAMES.get(name, name.replace("_", " "))


def pretty_feature_column(name):
    """For a raw feature-matrix column name like
    'magpie_MagpieData minimum MendeleevNumber' or 'vol_per_atom'."""
    name = name.replace("magpie_MagpieData ", "")
    name = name.replace("class_", "Crystal class: ")
    name = name.replace("_", " ")
    return name
