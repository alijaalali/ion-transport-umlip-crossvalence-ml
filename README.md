# Valence-dependent asymmetry in ion-migration-barrier machine learning

Scripts used to (A) reanalyze a public zero-shot benchmark of five foundation
interatomic potentials against DFT nudged-elastic-band migration barriers,
stratified by mobile-cation valence, and (B) train and benchmark fifteen
model families from scratch, under directional monovalent/multivalent
train-test protocols, on a literature-compiled migration-barrier dataset.

The raw DFT migration-barrier dataset (`data/EM-COMPLETE-DATASET-WITH-METADATA.json`)
and the foundation-potential benchmark data (`data/Dataset-2_uMLIP-NEB-results.json`,
`data/mlips-migration-barriers-repo/`) are included as downloaded from their
original public sources, both openly licensed for redistribution.

## Pipeline order

1. `01_build_umlip_valence_table.py` -- joins the foundation-potential
   predictions against the DFT reference values and resolves mobile-cation
   valence for each migration path.
2. `02_valence_asymmetry_analysis.py` -- the core valence-asymmetry test:
   absolute error and signed bias by valence, for all five models.
3. `03_relative_error_check.py` -- the same comparison in relative
   (percent-of-barrier) terms.
4. `04_magnitude_matched_control.py` -- checks whether the relative-error
   gap survives within matched barrier-size bins.
5. `05_build_partB_features.py` -- builds the composition and structural
   feature table for the from-scratch benchmark.
6. `06_partB_multimodel_benchmark.py` -- the fifteen-model directional
   cross-valence benchmark.
7. `07_feature_ablation.py` -- composition-only vs. structural-only vs.
   combined feature ablation.
8. `08_full_metrics_benchmark.py` -- the full error-metric battery for
   every model and protocol.
9. `09_interpretability_suite.py` -- SHAP, permutation importance, and
   partial dependence for the best-performing model.
10. `10_representation_analysis.py` -- PCA, t-SNE, and UMAP projections of
    the feature space, colored by valence.
11. `11_uncertainty_quantification.py` -- bootstrap-ensemble epistemic
    uncertainty and calibration.
12. `12_generalization_suite.py` -- learning curves, Sobol sensitivity,
    noise-injection robustness, and a data-leakage/confounder check.
13. `13_diagnostics_suite.py` -- bias-variance decomposition, Pareto
    frontier, and computational-cost scaling.
14. `14_build_figures.py` -- the main figures.
15. `15_additional_analyses_figures.py` -- leave-one-cation-out
    extrapolation, a Taylor diagram, and a Williams-plot leverage
    diagnostic, plus their figures.
16. `16_extended_diagnostic_figures.py` -- SHAP bar/beeswarm plots, a
    model-vs-model comparison, a naive-baseline comparison, leave-one-
    structural-class-out extrapolation, an R^2-by-model comparison, a
    GP-vs-ensemble calibration comparison, influence-point cleaning, a
    within-valence-group cross-validation check, and the dataset's
    exchange-correlation-functional composition.
17. `17_build_tables.py` -- formats every results table.
18. `18_prior_work_comparison.py` -- re-aggregates the public uMLIP-NEB
    benchmark data without valence stratification, for comparison
    against the stratified finding elsewhere in this pipeline.
19. `19_cumulative_error_plot.py` -- cumulative-frequency-of-error plot
    (empirical CDF of absolute error), all three protocols.
20. `20_shap_interaction_heatmap.py` -- SHAP pairwise feature-interaction
    strength for the top-10 features, multi_to_mono protocol only
    (the one direction with a tree-based headline model and the one
    that fails to beat the naive baseline).
21. `21_physics_baseline.py` -- a literature-fixed, zero-shot size-mismatch
    migration-barrier baseline (Shannon ionic radii vs. this pipeline's
    own nearest-neighbor-distance descriptor), amplitude/offset only
    calibrated by least squares.
22. `22_replot_pareto_categories.py` -- replots the cost/accuracy (Pareto)
    frontier with model-family colors and a legend (five broad families
    instead of one entry per model), plus a shaded achievable-region
    frontier.
23. `23_sensitivity_cone_plot.py` -- a 3D cone ("corn"-spike) rendering
    of the ten SHAP-ranked features' Sobol total-order sensitivity
    indices, colored by feature type (composition vs. structural).

Shared helpers: `common_protocols.py` (train/test protocol definitions),
`display_names.py` (human-readable labels for plots and tables),
`metrics_full.py` (the full regression error-metric suite).

Run in this order from the top-level project directory; each script reads
from `data/` and writes its results back there, or to `figures/`/`tables/`.

## Requirements

Python 3.11; numpy, pandas, scikit-learn, xgboost, lightgbm, shap, SALib,
scipy, umap-learn, pymatgen, matminer, matplotlib.
