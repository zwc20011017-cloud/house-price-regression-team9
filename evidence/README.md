# Evidence guide

These files are the recorded aggregate results and protocol documents supporting the project article. They let a reader trace numerical claims without obtaining the individual Kaggle sales. They are not a substitute for recomputing the analysis from the original data.

The [manifest](manifest.json) lists every included result, its original project-relative filename, its source and public SHA-256 hashes, and any transformation. It also lists omitted row-level CSV files. Public paths use lowercase task names; the original filenames and directory names remain available in that manifest.

## Task A: data understanding and the reference model

| Evidence | What it supports |
| --- | --- |
| [Baseline OOF metrics](task_a/baseline_oof_metrics.csv) | The original three-predictor log-price OLS reference |
| [Missingness audit](task_a/missingness_audit.csv) | Development-sample missingness by field |
| [Data-quality issue counts](task_a/data_quality_issue_counts.csv) | Aggregated quality flags without individual sales |
| [Large-home flag summary](task_a/large_home_flag_summary.csv) | Counts and the original retention decision |
| [Single-feature comparisons](task_a/feature_comparisons/single_feature_cv_comparison.csv) | Comparisons of alternative measurements within quality, size, and age |
| [Neighborhood increment](task_a/feature_comparisons/neighborhood_increment_cv_comparison.csv) | Change when adding location to the reference model |
| [Core ablations](task_a/relationships/core_ablation_oof_metrics.csv) | Incremental predictive value within the fixed three-variable reference |
| [Split manifest](task_a/split_manifest.csv) and [fold labels](task_a/cv_folds.csv) | Id-only split/fold metadata for exact alignment; no individual prices |
| [Analysis protocol](task_a/analysis_protocol.json) | Recorded Task A choices and development-only scope |

Some same-dimension and relationship diagnostics were added after viewing Task B. They are retrospective checks of the original reference model, not evidence that those three variables were selected prospectively as an optimal subset. Correlations are descriptive associations, and ablation error differences describe this specified model and evaluation procedure.

## Task B: additional information, model complexity, and robustness

| Evidence | What it supports |
| --- | --- |
| [Forward-selection path](task_b/model_size_results.csv) | Eighteen blocks minimize mean fold error on the recorded path; eight are the smallest model within one SE |
| [Original five-model comparison](task_b/model_comparison.csv) | Pooled development OOF log-RMSE and dollar MAE |
| [Nested-selection metrics](task_b/robustness/nested_selection_metrics.csv), [fold selections](task_b/robustness/nested_selection_folds.csv), and [selection frequencies](task_b/robustness/selection_frequency.csv) | The full OLS selection procedure repeated inside five outer training folds, with five inner folds |
| [Original-model bootstrap](task_b/robustness/bootstrap_original_models.csv) | Paired comparisons using the saved OOF predictions |
| [Six-predictor secondary analysis](task_b/robustness/secondary_core_ols.csv) | A development-only model based on the three consistently selected additions |
| [Sensitivity metrics](task_b/robustness/robustness_metrics.csv) | Nine scenarios for baseline OLS, expanded OLS, Ridge, and GAM |
| [Wider forest grid](task_b/robustness/forest_expanded_grid_folds.csv) and [its bootstrap](task_b/robustness/bootstrap_expanded_grid.csv) | The separate development-only forest sensitivity experiment |
| [Target/coding comparisons](task_b/robustness/modeling_choices.csv) | Raw versus log target and numeric versus categorical quality coding |
| [Reference-coding refits](task_b/robustness/categorical_refit_coefficients.csv) | Coefficient/reference sensitivity for categorical predictors |
| [Analysis protocol](task_b/analysis_protocol.json) | Original candidates, selected inputs, grids, and model definitions |

The eight inputs in the main five-model comparison were selected by OLS using the whole development sample. Although each OOF prediction comes from a fit excluding that row, the earlier feature-selection decision used all development outcomes. Those fixed-feature OOF scores therefore carry selection optimism. The nested experiment addresses the OLS selection procedure; it is not nested selection for all five model families. Holding the same OLS-selected inputs fixed makes the comparison conditional on those inputs and does not establish the best attainable forest or GAM.

Task B's paired bootstrap uses 10,000 row resamples with seed 2026 and holds the saved OOF predictions fixed. It does not repeat fitting or feature selection within each resample and does not capture their full uncertainty.

## Task C: error patterns and interpretation

| Evidence | What it supports |
| --- | --- |
| [Prediction-bin calibration](task_c/calibration_bins.csv) | Average actual and predicted price in development OOF prediction bins |
| [Actual-price groups](task_c/actual_price_groups.csv) | Errors by realized price group |
| [Neighborhood errors](task_c/neighborhood_oof_errors.csv) | Development OOF error by observed neighborhood |
| [Leave-one-neighborhood-out pooled results](task_c/lono_pooled.csv) and [group results](task_c/lono_by_neighborhood.csv) | Transfer to a neighborhood excluded from the current fitting fold |
| [Prediction accuracy coverage](task_c/prediction_accuracy_coverage.csv) | Shares within specified relative-error tolerances |
| [Numeric coefficients](task_c/numeric_coefficients.csv) and [categorical coefficients](task_c/categorical_coefficients_with_counts.csv) | Model-specific conditional associations and fold variability |

These are development diagnostics. A worse leave-one-neighborhood-out result involves geographic distribution shift and the behavior of an unseen one-hot category, as well as the development-selected specification. It does not isolate a causal effect of the encoding. Price and neighborhood error summaries are predictive descriptions, not causal findings.

Some Task C tables repeat Task B results in a form used by the diagnostic notebook. Both copies are retained with their source hashes so the article and notebook can be traced directly.

## Task D: the completed final assessment

| Evidence | What it supports |
| --- | --- |
| [Frozen protocol](task_d/frozen_protocol.json) | Five original model specifications, development-only tuning, and the two planned contrasts |
| [Final-fit metadata](task_d/final_fit_metadata.json) | Final parameters, fit times, and model/prediction provenance |
| [Holdout metrics](task_d/holdout_metrics.csv) | All five models evaluated on the same 292 reserved sales |
| [Metric intervals](task_d/holdout_metric_intervals.csv) | Saved uncertainty intervals for each model's final metrics |
| [Planned paired comparisons](task_d/holdout_pairwise_bootstrap.csv) | Expanded-minus-baseline primary comparison and GAM-minus-expanded secondary comparison |
| [Development versus holdout](task_d/development_vs_holdout.csv) | Recorded development and final assessment scores |
| [Evaluation status](task_d/evaluation_status.json) | Completion status and chronology |
| [Independent validation](task_d/independent_validation.json) | A separate numerical audit of the completed final assessment |

All final pipelines were fitted on the 1,168 development sales. Tuning used the saved five development folds. The holdout was scored after the specification was frozen and predictions were saved. Neither the six-predictor secondary model nor the wider-grid forest was added to the final five-model panel.

The final paired intervals use 5,000 paired, independent row resamples with seed 2026. They describe uncertainty in the observed comparison conditional on the fitted models and this sample; they do not include retraining or selection uncertainty. The holdout is already evaluated and cannot become fresh confirmation evidence by rerunning the code.

## Public-data boundary and provenance

This directory excludes raw train/test data, individual-sale target values, individual OOF/residual/prediction tables, executed notebook output, and fitted model objects. Id-only split metadata is included so a reader with the original data can align the exact rows and folds. Data-quality flags were reduced to issue counts, and the large-home flag file was reduced to a count and retention summary.

The frozen specification and its hash are preserved. One conversational authorization note was removed from the distributed protocol metadata; the specification payload is unchanged. The independent validation record's local source-directory field was replaced by a portable description. These transformations are recorded in the manifest.

Some original provenance JSON fields contain hashes of private row-level files and model objects that are deliberately not distributed. Those hashes document the original assessment; their presence is not a claim that all corresponding local artifacts are public.

## Verification and recomputation

Run **python3 analysis/verify_evidence.py** from the repository root to check the published evidence hashes and selected arithmetic. Run **python analysis/plot_evidence.py** after installing the recorded requirements to recreate five plots from aggregate values.

For full data-backed execution, including generation of the omitted intermediate files in a local run directory, follow the [analysis instructions](../analysis/README.md). The original data source is the [Kaggle House Prices competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques).
