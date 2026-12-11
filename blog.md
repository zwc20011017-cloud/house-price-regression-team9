# What improves a house-price model?

We found clearer evidence for adding housing information than for changing the model. Expanded OLS reduced final holdout mean absolute error by $6,189. GAM achieved the lowest observed error, but its additional advantage remained uncertain.

**Team 9: Ambrose Zhang, Jiajun Ke, Yushan Weng**

Analysis snapshot: December 3, 2026

[Open the interactive dashboard](https://ames-housing-team09.streamlit.app/)

## The question and the data

A house-price model can improve because it receives more useful information, because its mathematical form captures relationships better, or because repeated choices have adapted it to a particular dataset. Our project separates these explanations. We ask whether additional housing attributes improve an interpretable baseline, whether regularization or nonlinear methods improve further with those inputs held fixed, and whether the gains survive prediction in an unfamiliar neighborhood.

We used the Kaggle House Prices version of the Ames housing data: **1,460 labeled sales, 79 original predictors, an identifier, and SalePrice**. The underlying data describe residential sales in Ames, Iowa, during 2006–2010. Our results concern this historical, supplied subset—not a representative sample of all American homes. The original Ames paper describes a larger dataset than the competition training file. [1](#ref-1) [2](#ref-2)

Task A established the data audit and baseline; Task B selected additional predictors and compared methods; Task C examined errors, stability, and interpretation. We then added a final holdout assessment within the same three-person project. These stages shared observation IDs and saved folds rather than independently splitting the data.

With random seed 2026, we reserved **292 sales (20%)** and used **1,168 (80%)** for development. Five saved development folds contained 234, 234, 234, 233, and 233 sales. Each outer fit trained on the other four folds. Every development observation therefore received one out-of-fold, or OOF, prediction from a fit that excluded its validation fold.

The audit distinguished numerical measurements, ordered ratings, categories, and absent-facility codes. We initially preserved strings such as `NA` to inspect their meaning by column. Potential coding conflicts and three development houses larger than 4,000 square feet were flagged. All observations remained in the primary analysis; exclusion checks were separate sensitivity analyses. `Id` linked records and was excluded from prediction.

Numerical medians and standardization parameters were learned within training partitions. In the main pipelines, selected categorical inputs mapped empty strings and `NA` to `Unknown`, then used reference-coded one-hot encoding. This operational label does not imply that every absent facility was genuinely unknown. Unseen categories received the all-zero reference pattern—a choice that matters for geographic transfer.

All five primary models fitted **natural-log sale price**, with dollar predictions obtained by exponentiation:

![The target is the natural logarithm of sale price. A dollar prediction is the exponential of its predicted log price.](assets/equations/target.svg)

![Log-RMSE is the square root of average squared log-price error. Dollar MAE averages absolute dollar errors. MAPE averages absolute errors divided by actual prices, multiplied by 100.](assets/equations/metrics.svg)

Log-RMSE guided selection; dollar MAE and MAPE supplied complementary interpretations. Log-RMSE is not average percentage error. Exponentiating a log prediction does not automatically estimate the conditional arithmetic mean dollar price. We used neither `log1p`, clipping, nor a smearing correction; the transformation does not guarantee normal or constant-variance residuals.

Evidence: [analysis and split instructions](https://github.com/zwc20011017-cloud/house-price-regression-team9/blob/main/analysis/README.md) and [data audit](evidence/task_a/missingness_audit.csv).

## A baseline we could explain

Our original baseline used above-ground living area (`GrLivArea`), overall material and finish quality (`OverallQual`), and sale-time age (`HouseAge = YrSold − YearBuilt`). These represent size, quality, and age in a compact OLS regression of log price:

![The baseline models log price as an intercept plus linear effects of GrLivArea, OverallQual, and HouseAge, plus error.](assets/equations/baseline.svg)

Its pooled OOF log-RMSE was **0.182213**, with MAE **$23,464.63**. A trivial reference predicting the training-fold mean log price achieved 0.397046 and $55,843.27. The baseline captured substantial predictive information, but that did not prove these were the best three variables.

Human review asked a harder question: why these representatives rather than other measures of the same dimensions? On identical development rows and folds, `OverallQual` achieved single-feature log-RMSE 0.225741, versus 0.288912 for `ExterQual` and 0.289914 for `KitchenQual`. `GrLivArea` achieved 0.283093, ahead of garage area, basement area, first-floor area, and room count among the listed candidates. We also checked ordinal versus one-hot coding for the two quality categories.

![Two horizontal bar panels compare single-feature log-RMSE for quality and area measures. OverallQual and GrLivArea lead their listed groups.](assets/figures/fig1_feature_comparisons.png)

*Same-dimension comparisons use the same five folds. These rankings concern the listed measurements and encodings; the best individual predictors need not form the best joint model.*

Age offered a different lesson. `HouseAge` and `YearBuilt` correlated **−0.998985** because sale years covered a short period. Replacing age with construction year changed baseline log-RMSE only from 0.182213 to 0.182353. Age made interpretation intuitive; it did not create independent chronological information. Location was also useful: adding `Neighborhood` reduced baseline log-RMSE to **0.166347** and MAE to **$21,354.04**, with improvement in every fold. Its original omission reflected the reference model’s scope.

Correlation heatmaps describe pairwise relationships. To assess a variable’s additional predictive contribution within the baseline, we removed it and repeated the same CV:

| Baseline specification | Pooled OOF log-RMSE |
| --- | ---: |
| All three predictors | 0.182213 |
| Without GrLivArea | 0.217432 |
| Without OverallQual | 0.215196 |
| Without HouseAge | 0.201025 |

Every deletion worsened every fold. VIFs ranged from about 1.55 to 2.31. Conditional relationships nevertheless differed from marginal ones: `OverallCond` correlated −0.0617 with log price before adjustment, but its partial correlation was 0.3273 after controlling for the baseline. For `FullBath`, the corresponding values were 0.6025 and −0.0441. Marginal screening can therefore overlook useful information or retain information already represented elsewhere.

None of the three tested pairwise product interactions, individually or together, improved pooled OOF error. Their log-RMSE values ranged from 0.182271 to 0.185691; this does not rule out other interactions. **These supplementary diagnostics were designed after reviewing Task B results.** They are exploratory checks of an existing baseline, not evidence that originally selected it, and none establishes causal influence.

Evidence: [baseline metrics](evidence/task_a/baseline_oof_metrics.csv), [alternative variables](evidence/task_a/feature_comparisons/single_feature_cv_comparison.csv), [Neighborhood addition](evidence/task_a/feature_comparisons/neighborhood_increment_cv_comparison.csv), and [ablation](evidence/task_a/relationships/core_ablation_oof_metrics.csv).

### Follow-up: testing all 9,139 three-predictor combinations

In a follow-up analysis on December 8, Ambrose Zhang tested every three-predictor combination from a pool of 39 numerical or fixed-ordinal features. Each model used OLS on log sale price, the original five folds of the 1,168 development sales, and preprocessing fitted within each training fold. The 292 final holdout sales were not used in this comparison.

Above-ground living area (GrLivArea), overall quality (OverallQual), and sale-time age (HouseAge) ranked first for both pooled out-of-fold log-RMSE (0.182213) and dollar MAE ($23,464.63). Replacing HouseAge with YearBuilt was nearly a tie at 0.182353 log-RMSE.

The ranking applies to the 39 candidates and the encodings we tested. In a separate check, replacing HouseAge with Neighborhood lowered log-RMSE to 0.170008, but one-hot encoding expanded the model from 3 to 26 design columns (excluding the intercept). This follow-up supports the original model as a strong, compact baseline. It was not how the original variables were selected and does not establish the best possible three-input model.

## Selecting more housing information

Task B kept the three baseline inputs mandatory and performed OLS forward selection over 77 remaining candidates. Each unused candidate was added in turn and evaluated on the shared folds; the candidate with the lowest mean validation log-RMSE was retained. Fifteen possible additions produced a path from three to eighteen predictor blocks. A category counted as one block even when it generated several indicator columns.

The eighteen-block model had the lowest tested mean fold error, **0.129684**. We chose a simpler point using the one-standard-error rule:

![Select the smallest model size whose mean fold error is within one estimated standard error of the lowest observed mean fold error.](assets/equations/onese.svg)

The minimum’s estimated standard error was 0.011792, giving a cutoff of **0.141476**. Seven predictors had mean fold error 0.144518; eight had **0.140428** and were the first to qualify.

![Forward-selection mean fold log-RMSE falls from three through eighteen predictor blocks. The one-SE cutoff selects eight, while the minimum observed error occurs at eighteen.](assets/figures/fig2_forward_selection.png)

*The one-SE rule selects the smallest eligible model on this restricted path. Its fold-based standard error is a complexity-selection heuristic, not a formal significance test. The minimum lies at the search boundary.*

The additions, in order, were **Neighborhood, OverallCond, GarageCars, BsmtExposure, and MSZoning**. Together with the baseline, these yielded five numerical inputs and three categorical blocks. `SaleType`, `SaleCondition`, `MoSold`, and `YrSold` were considered but were not separate inputs in the selected eight. `SaleCondition` entered the longer path at fifteen. `YrSold` still contributes through `HouseAge`, so calendar information was not entirely absent.

Eight was neither the minimum-error nor a globally optimal subset. The search was greedy, constrained by mandatory baseline inputs and its finite length. Another subtlety matters: the eight identities were chosen using the complete development sample. Subsequent OOF predictions can exclude a house from coefficient fitting while its earlier validation result has already influenced feature selection. That is why we distinguish evaluating a fixed selected model from evaluating the complete selection procedure. [3](#ref-3)

Evidence: [selection path](evidence/task_b/model_size_results.csv) and [candidate scope](evidence/task_b/robustness/forward_candidates.csv).

## Five specifications, five questions

We selected models to probe different explanations of improvement. Baseline versus expanded OLS tests additional information while preserving the fitting method. Ridge tests coefficient shrinkage. Random forest permits thresholds, nonlinearities, and interactions. GAM permits smooth additive nonlinearities with a component-based interpretation. These choices do not establish that other families are unsuitable; **no neural network was fitted** in the final comparison.

### Expanded OLS: more inputs, the same linear structure

Let `t` denote log price, `z` processed numerical inputs, and `d` reference-coded category indicators. Expanded OLS minimizes squared training error under:

![Expanded OLS predicts log price using an intercept, numerical slopes, and reference-coded categorical effects.](assets/equations/expanded.svg)

The expanded specification contains the selected eight input blocks. Coefficients describe conditional associations under this model; they are not estimates of the causal return to a renovation.

### Ridge: shrink coefficients without discarding inputs

Ridge uses the same processed inputs `v = (z, d)` and penalizes all non-intercept coefficients:

![Ridge minimizes squared log-price training error plus alpha times the squared Euclidean norm of non-intercept coefficients.](assets/equations/ridge.svg)

Numerical columns were standardized; indicator columns were not. The penalty can reduce sensitivity to correlated inputs, but does not generally set coefficients exactly to zero. We searched 29 logarithmically spaced alpha values from 10⁻³ to 10⁴. [4](#ref-4)

### Random forest: thresholds and interactions

The forest averages 150 regression trees on the log-price scale:

![Random forest averages log-price predictions from 150 regression trees.](assets/equations/forest.svg)

Its original grid crossed minimum leaf sizes 1, 3, and 7 with feature fractions 0.7 and 1.0. Fractions applied to encoded design columns. We exponentiated the averaged log prediction; this is not the same as averaging tree predictions after dollar conversion. [5](#ref-5)

### GAM: smooth additive effects

Our GAM is a specific additive spline model, not an unrestricted nonlinear model:

![The GAM sums five standardized spline basis terms for each of five numerical inputs, plus an intercept and categorical effects.](assets/equations/gam.svg)

Each numerical input was median-imputed, expanded into cubic splines with four training-quantile knots and no redundant bias, then standardized. This produced five basis columns per numerical input. Ridge fitted the combined basis and category indicators using the same alpha grid. The penalty acted on coefficients, not integrated curve curvature. Extrapolation was constant beyond the fitted range, and we included no explicit interaction surfaces. Final full-development designs had 37 columns for ordinary expanded models and 57 for GAM, excluding intercepts. [6](#ref-6)

Ridge, forest, and GAM tuned hyperparameters using five folds **inside each outer training partition**. Preprocessing was also fitted there. However, all four expanded models shared the earlier OLS-selected input blocks. This controls input variation while favoring an OLS-oriented search design; it does not estimate each family’s best independently optimized performance.

Evidence: [public analysis package](https://github.com/zwc20011017-cloud/house-price-regression-team9/blob/main/analysis/README.md) and [evidence index](https://github.com/zwc20011017-cloud/house-price-regression-team9/blob/main/evidence/README.md).

## What the development results establish

The main development table describes performance conditional on the selected inputs:

| Model | Pooled OOF log-RMSE | Dollar MAE |
| --- | ---: | ---: |
| Baseline OLS | 0.182213 | $23,464.63 |
| Expanded OLS | 0.142149 | $18,732.00 |
| Ridge | 0.142285 | $18,737.92 |
| Random forest | 0.153806 | $19,823.30 |
| GAM | 0.137165 | $18,454.42 |

Adding information reduced OLS MAE by **$4,732.63** per sale. GAM improved on expanded OLS by only **$277.58**. In 10,000 paired bootstrap resamples of fixed OOF predictions, the expanded-minus-GAM log-RMSE difference was 0.004984, with 95% interval **[−0.001755, 0.012843]**. The MAE interval was **[−$586.40, $1,167.30]**. Both included zero. A leading point estimate did not establish superiority; these intervals also omitted refitting and selection uncertainty.

### Put the selection procedure inside the evaluation

We separately repeated forward selection and the size rule within each outer training partition, using five inner folds. The chosen OLS was refitted on that partition and predicted only its outer validation fold. This nested procedure selected **12, 8, 8, 7, and 9 predictors**, producing pooled log-RMSE **0.154699** and MAE **$19,626.04**. It evaluated selection plus OLS, not selection among all five model families.

`Neighborhood`, `OverallCond`, and `GarageCars` were selected in all five outer searches; `MSZoning` appeared three times and `BsmtExposure` zero times. The mandatory baseline’s five appearances were imposed, not evidence of selection stability. A secondary six-predictor OLS retained the baseline plus the three consistently chosen additions. Its development log-RMSE was **0.151009** and MAE **$19,852.61**. It remained exploratory and was not included in the final holdout panel.

The difference between nested error 0.154699 and fixed-eight error 0.142149 is not an exact measurement of bias. Predictor sets changed, and each search had less data available. It nevertheless shows why a fixed selected specification and an entire learning procedure need separate descriptions.

Additional checks covered a wider forest grid, alternative folds, large-home and unusual-sale exclusions, chronological splitting, quality encoding, and dollar versus log targets. GAM had the lowest point estimates among the four models evaluated in the nine saved scenarios, without scenario-specific uncertainty estimates. Original-dollar OLS with numerical quality produced two nonpositive predictions; we reported full-sample dollar MAE and compared log errors on the common 1,166 positive predictions, without silently clipping them.

Evidence: [development scores](evidence/task_b/model_comparison.csv), [paired intervals](evidence/task_b/robustness/bootstrap_original_models.csv), [nested selection](evidence/task_b/robustness/nested_selection_metrics.csv), and [selection frequencies](evidence/task_b/robustness/selection_frequency.csv).

## Look beyond an average error

Task C examined whether the models’ errors and coefficients supported a coherent interpretation. For expanded OLS, dollar MAE rose from **$12,185.54** in the lowest actual-price third to **$26,674.46** in the highest, while MAPE fell from **11.53% to 9.21%**. Expensive homes had larger dollar errors without larger proportional errors.

Grouping by actual outcomes can itself produce apparent overprediction of cheap homes and underprediction of expensive homes through regression toward the mean. That pattern alone is not a calibration test. We therefore grouped OOF predictions into each model’s own ten predicted-price quantiles and compared mean predictions with mean actual prices.

![Five small calibration panels compare mean actual and predicted dollar prices within model-specific predicted-price deciles. Deciles are labeled one through ten, with an equality line.](assets/figures/fig4_calibration.png)

*Points above the dashed line indicate mean underprediction. Equal decile numbers do not identify identical houses across models. These are descriptive group means, not confidence intervals or formal pointwise calibration tests.*

Expanded OLS underpredicted its lowest predicted-price group by **$1,189.66** and its highest by **$6,422.81**. The plots also remind us that exponentiated log predictions and conditional mean dollar prices are different targets.

Numerical coefficient signs were consistent across folds in expanded OLS and Ridge, but coefficient variability was not a confidence interval. We compared categories against common references: `NAmes`, `RL`, and `No` for Neighborhood, zoning, and basement exposure. Because a Ridge penalty depends on coding, common-reference models were actually refitted rather than only shifted algebraically.

Rare categories still limit interpretation: `C (all)` and `RH` zoning had eight and nine development observations; `Blueste` had two. `BsmtExposure` illustrates why diagnostics answer different questions. It appeared in none of the five nested selections, yet removing it from fixed-eight OLS increased log-RMSE by **0.005686** and MAE by **$906.83**. Selection frequency, coefficient stability, and conditional predictive contribution are not interchangeable.

### An unfamiliar neighborhood changes the problem

Random CV can place the same neighborhood in training and validation. We also left each entire neighborhood out. Error tables covered all 25 development neighborhoods; neighborhood plots highlighted the 18 with at least twenty observations.

![Horizontal bars compare leave-one-neighborhood-out prediction errors for baseline OLS, expanded OLS, and expanded OLS without Neighborhood. The full expanded model has the highest error on both scales.](assets/figures/fig5_lono.png)

*All three models use the same neighborhood holdouts. Removing the neighborhood label improves on full expanded OLS; its comparison with the baseline differs across log and dollar metrics.*

Full expanded OLS produced LONO log-RMSE **0.213721** and MAE **$28,102.76**, versus baseline **0.185382** and **$24,000.83**. Removing `Neighborhood` improved the expanded model to **0.187263** and **$23,522.36**. Unseen neighborhood levels became the reference pattern, while other feature distributions also changed. This neither isolates a causal encoding effect nor proves location is generally harmful. Because inputs were selected from the full development sample, LONO remains a transfer sensitivity analysis rather than an independent evaluation of complete selection.

Evidence: [actual-price groups](evidence/task_c/actual_price_groups.csv), [calibration bins](evidence/task_c/calibration_bins.csv), and [pooled neighborhood holdouts](evidence/task_c/lono_pooled.csv).

## The final test: 292 reserved sales

Before scoring the holdout, we recorded model specifications, inputs, preprocessing, tuning ranges, metrics, and planned comparisons. Expanded OLS versus baseline was primary; GAM versus expanded OLS was secondary. Tuned models used only development folds, and final fits used all 1,168 development sales. Predictions were saved before scoring joined observed prices. We retained all 292 sales and made no holdout-driven feature, tuning, exclusion, or calibration changes.

Final Ridge alpha was 0.177828. The 150-tree forest selected leaf size one and feature fraction 0.7; GAM alpha was 0.017783. The secondary six-predictor model and wider-grid forest were not evaluated on this holdout.

| Model | Log-RMSE | MAE ($) | MAPE (%) | Within 10% | Within 20% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline OLS | 0.2102 | 26,566 | 16.22 | 47.26% | 75.68% |
| Expanded OLS | 0.1702 | 20,377 | 12.21 | 59.93% | 81.85% |
| Ridge | 0.1696 | 20,380 | 12.20 | 59.59% | 82.19% |
| Random forest | 0.1620 | 20,082 | 11.72 | 58.90% | 84.25% |
| GAM | 0.1600 | 19,597 | 11.64 | 61.99% | 85.62% |

![Paired bars compare five models' development OOF and final holdout log-RMSE and dollar MAE. Every holdout log-RMSE exceeds its development counterpart; GAM has the lowest holdout point estimates.](assets/figures/fig3_development_holdout.png)

*Development OOF estimates condition on selected inputs. Final models trained on 1,168 sales were evaluated on 292 distinct held-out sales.*

GAM’s **11.64% MAPE** does not mean every prediction was within that percentage: **181 of 292** were within 10%, and **250** within 20%. These thresholds summarize errors; they are not prediction intervals or verified deployment standards. Forest moved ahead of expanded OLS despite trailing it in the original development comparison. Higher holdout than OOF error alone does not quantify overfitting: both the assessed observations and training sample sizes changed.

### Test differences, not only rankings

We used 5,000 paired row bootstrap resamples, seed 2026, keeping both models’ predictions for a house together. Differences are **candidate minus reference**; negative favors the candidate.

| Comparison | Metric | Difference | 95% interval |
| --- | --- | ---: | ---: |
| Expanded − Baseline | Log-RMSE | −0.040091 | [−0.056007, −0.023792] |
| Expanded − Baseline | MAE ($) | −6,188.68 | [−8,672.00, −3,835.04] |
| GAM − Expanded | Log-RMSE | −0.010191 | [−0.024243, +0.000783] |
| GAM − Expanded | MAE ($) | −780.04 | [−2,522.96, +659.19] |

![Two-panel paired holdout comparison shows 95 percent bootstrap intervals for log-RMSE and dollar MAE. Expanded-minus-baseline intervals lie below zero; GAM-minus-expanded intervals cross zero.](assets/figures/fig6_holdout_differences.png)

*The added-information improvement is supported by both intervals. GAM’s additional improvement remains uncertain; an interval containing zero does not establish equivalence.*

These intervals resample houses conditional on fixed fitted models. They omit retraining, feature-selection uncertainty, neighborhood dependence, and multiplicity adjustment. No unseen levels occurred in the selected categorical inputs on this holdout, so this final test does not replace LONO.

Evidence: [final scores](evidence/task_d/holdout_metrics.csv), [development versus holdout](evidence/task_d/development_vs_holdout.csv), and [paired differences](evidence/task_d/holdout_pairwise_bootstrap.csv).

## How AI contributed—and how we checked it

AI assisted with code, routine fitting, notebook integration, portable paths, diagnostics, plots, and drafts. Our process iterated through generation, evaluation, feedback, refinement, and verification. The team’s contribution was asking questions that changed the analysis and restricted what its outputs could establish.

In Task A, human review challenged the initial three-variable rationale, requested same-dimension comparisons, separated correlation from conditional contribution, and asked explicitly about Neighborhood and age redundancy. We also corrected language implying that later diagnostics had been planned before Task B. AI implemented the comparisons; the research account preserves their retrospective status.

Task B separated added information from changed model structure. Nested selection exposed instability, the consistently selected additions motivated a secondary six-variable analysis, and the no-Neighborhood comparison tested transfer. These were questions that automated fitting alone would not settle.

The Task C teammate questioned the log target and dollar conversion, checked CV/OOF consistency, challenged claims of GAM superiority, compared error scales, and identified the problem with grouping by actual prices. They requested predicted-price calibration, examined rare categories and coefficient stability, added the 10% and 20% summaries, and sought clearer visualizations. Task B supplied underlying robustness fits and bootstrap results; Task C checked, integrated, and interpreted them.

Verification covered shared IDs and folds, matching outcomes, duplicate-prediction checks, recomputation of metrics from saved predictions, agreement of A/B baseline predictions, source-to-table checks, and an independent final-pipeline audit. We did not equate executable code with correctness or claim that every cached development fit was rerun during integration. The report and blog redraw saved results; preparing them did not fit models or retune on the holdout.

## What we learned—and where it stops

Our clearest result is that the **selected information bundle improves the three-variable OLS reference within the sampled market**. It does not separately validate every addition’s necessity or causal effect. GAM’s favorable point estimates suggest a possible additional benefit, but the planned holdout intervals do not establish its superiority.

The experiment changed three-input OLS to eight-input OLS, then changed methods while holding those eight blocks fixed. It did not cross every feature set with every algorithm. We therefore cannot conclude that features always matter more than model complexity. Greedy OLS selection, mandatory inputs, a limited search path, and finite tuning grids also rule out global-optimality claims.

One historical market, sparse categories, retrospective diagnostics, conditional bootstrap uncertainty, and the LONO transfer failure limit generalization. None of these models identifies the causal effect of changing a house. Fresh geographic or temporal data, transferable location measurements, model-specific searches, repeated nested assessment, and calibrated prediction intervals are worthwhile next steps. They require a new evaluation protocol: the now-observed 292-sale holdout should not be repeatedly reused for optimization.

## Reproduce and extend the work

The [analysis package](https://github.com/zwc20011017-cloud/house-price-regression-team9/blob/main/analysis/README.md) explains how to obtain the Kaggle data and run the integrated workflow. The [evidence index](https://github.com/zwc20011017-cloud/house-price-regression-team9/blob/main/evidence/README.md) links saved aggregate results. Data stay in a local project directory resolved through `DIR`; observation IDs preserve the original split and folds.

The original integrated notebook defaults to validating previously supplied development outputs. This public repository provides aggregate evidence, not the complete raw-data, row-level prediction, and fitted-model caches. For a first run, obtain the Kaggle data and follow the analysis instructions; `analysis/reproduce.py` configures a fresh full recomputation. Later runs may reuse the outputs created locally.

The recorded final-fit environment used Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, and scikit-learn 1.8.0. Read the [full English report](downloads/House_Price_Final_Report_EN.docx), browse the [GitHub repository](https://github.com/zwc20011017-cloud/house-price-regression-team9), or download this [article as Markdown](blog.md).

## Conclusion

On the same 292 held-out Ames sales, expanding OLS from three to eight inputs reduced mean absolute error from $26,566 to $20,377, about $6,189 less per sale (23%). Because the fitting method stayed the same, this is our clearest evidence that the additional housing information improved prediction in this sample. The GAM had the lowest observed error, but its paired interval against expanded OLS included zero, so the evidence for a further gain from changing the model was less clear.

The leave-one-neighborhood-out analysis showed why the setting matters: the eight-input model did not retain its advantage when predicting in neighborhoods excluded from training. We would keep the simple OLS model as a benchmark and test the expanded model on a new time period or in a different market before relying on it elsewhere.

## References

1. <a id="ref-1"></a>De Cock, Dean. 2011. “Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project.” *Journal of Statistics Education* 19(3). [DOI](https://doi.org/10.1080/10691898.2011.11889627).
2. <a id="ref-2"></a>Kaggle. “House Prices: Advanced Regression Techniques.” Competition overview and evaluation. Accessed December 3, 2026. [Competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/overview/description).
3. <a id="ref-3"></a>Cawley, Gavin C., and Nicola L. C. Talbot. 2010. “On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation.” *Journal of Machine Learning Research* 11: 2079–2107. [Article](https://jmlr.org/papers/v11/cawley10a.html).
4. <a id="ref-4"></a>Scikit-learn developers. “Ridge.” Version 1.8 documentation. [Reference](https://scikit-learn.org/1.8/modules/generated/sklearn.linear_model.Ridge.html).
5. <a id="ref-5"></a>Scikit-learn developers. “RandomForestRegressor.” Version 1.8 documentation. [Reference](https://scikit-learn.org/1.8/modules/generated/sklearn.ensemble.RandomForestRegressor.html).
6. <a id="ref-6"></a>Scikit-learn developers. “SplineTransformer.” Version 1.8 documentation. [Reference](https://scikit-learn.org/1.8/modules/generated/sklearn.preprocessing.SplineTransformer.html).

Project evidence: Team 9, *Project_Final_1.0*, saved analysis protocols and Task A–D results, December 3, 2026 snapshot. The source-table links throughout this article identify the empirical evidence behind its claims.
