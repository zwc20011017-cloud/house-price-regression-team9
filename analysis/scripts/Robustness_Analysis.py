"""Reproduce the supplied Task B robustness analyses from the shared Task A handoff.

Usage from the complete project folder:
    python scripts/Robustness_Analysis.py all --dir .

The script does not read the raw train.csv, create a new split, or evaluate holdout rows.
"""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

def b_design(b_train, b_valid):
    """Build a training-fitted block for each original predictor."""
    b_blocks = {}
    for b_name in B_BASELINE + b_candidates:
        b_a, b_b = (b_dev[b_name].iloc[b_train], b_dev[b_name].iloc[b_valid])
        b_a_num = pd.to_numeric(b_a.replace({'NA': '', '': np.nan}), errors='coerce')
        b_observed = ~b_a.isin(['NA', ''])
        if b_name != 'MSSubClass' and b_observed.any() and b_a_num[b_observed].notna().all():
            b_b_num = pd.to_numeric(b_b, errors='coerce')
            b_median = b_a_num.median()
            b_a_values = b_a_num.fillna(b_median).to_numpy(dtype=float)
            b_b_values = b_b_num.fillna(b_median).to_numpy(dtype=float)
            b_scale = b_a_values.std() or 1.0
            b_blocks[b_name] = tuple((((b_v - b_a_values.mean()) / b_scale)[:, None] for b_v in (b_a_values, b_b_values)))
        else:
            b_levels = sorted(b_a.astype(str).unique())[1:]
            b_blocks[b_name] = tuple(((b_v.astype(str).to_numpy()[:, None] == np.asarray(b_levels, dtype=str)).astype(float) for b_v in (b_a, b_b)))
    return b_blocks

def b_predict(b_blocks, b_features, y_train):
    b_train = np.column_stack([np.ones(len(y_train)), *(b_blocks[b_f][0] for b_f in b_features)])
    b_valid_size = len(b_blocks[b_features[0]][1])
    b_valid = np.column_stack([np.ones(b_valid_size), *(b_blocks[b_f][1] for b_f in b_features)])
    b_coefficients = np.linalg.lstsq(b_train, y_train, rcond=None)[0]
    return b_valid @ b_coefficients

def b_select(splits):
    b_prepared = [(b_design(b_train, b_valid), b_target[b_train], b_target[b_valid]) for b_train, b_valid in splits]
    b_selected = B_BASELINE.copy()
    b_scores = []
    for b_step in range(1 + B_MAX_ADDITIONS):
        b_options = [None] if b_step == 0 else [b_f for b_f in b_candidates if b_f not in b_selected]
        b_ranked = []
        for b_option in b_options:
            b_features = b_selected if b_option is None else [*b_selected, b_option]
            b_fold_rmse = np.array([np.sqrt(np.square(b_actual - b_predict(b_blocks, b_features, b_train_y)).mean()) for b_blocks, b_train_y, b_actual in b_prepared])
            b_ranked.append((b_fold_rmse.mean(), b_option, b_fold_rmse.std(ddof=1) / np.sqrt(len(b_fold_rmse))))
        b_score, b_winner, b_standard_error = min(b_ranked)
        if b_winner is not None:
            b_selected.append(b_winner)
        b_scores.append((b_score, b_winner, b_standard_error))
    return (b_selected, b_scores)

def b_choose_size(b_scores):
    b_best = min(b_scores, key=lambda b_row: b_row[0])
    b_threshold = b_best[0] + b_best[2]
    return next((b_i for b_i, b_row in enumerate(b_scores) if b_row[0] <= b_threshold))

def b_run_selection():
    b_predictions = np.full((2, len(b_dev)), np.nan)
    b_fold_rows = []
    for b_fold, (b_train, b_valid) in enumerate(b_outer, start=1):
        b_inner = [(b_train[b_a], b_train[b_b]) for b_a, b_b in KFold(N_FOLDS, shuffle=True, random_state=SEED).split(b_train)]
        b_selected, b_scores = b_select(b_inner)
        b_best_size = b_choose_size(b_scores)
        b_chosen = b_selected[:len(B_BASELINE) + b_best_size]
        b_blocks = b_design(b_train, b_valid)
        for b_row, b_features in enumerate((B_BASELINE, b_chosen)):
            b_predictions[b_row, b_valid] = b_predict(b_blocks, b_features, b_target[b_train])
        b_fold_rows.append({'fold': b_fold, 'total_variables': len(b_chosen), 'additions': ', '.join(b_chosen[3:])})
    b_selected, b_scores = b_select(b_outer)
    print('Candidate count:', len(b_candidates))
    b_curve = pd.DataFrame(b_scores, columns=['mean_fold_log_RMSE', 'added_variable', 'standard_error'])
    b_curve.insert(0, 'total_variables', np.arange(len(b_curve)) + len(B_BASELINE))
    b_curve['selected_by_one_se'] = b_curve.index == b_choose_size(b_scores)
    print(b_curve.to_string(index=False))
    print('Selected variables:', b_selected[:len(B_BASELINE) + b_choose_size(b_scores)])
    print(pd.DataFrame(b_fold_rows).to_string(index=False))
    assert np.isfinite(b_predictions).all()
    for b_label, b_pred in zip(('Baseline OLS', 'Forward-selected OLS'), b_predictions):
        print(b_label, 'log-RMSE', np.sqrt(np.square(b_pred - b_target).mean()), 'MAE (USD)', np.abs(np.exp(b_pred) - b_dev['SalePrice'].to_numpy()).mean())
    nested_summary = []
    nested_predictions = []
    for b_label, b_pred in zip(('Baseline OLS', 'Forward-selected OLS'), b_predictions):
        nested_summary.append({'model': b_label, 'log_RMSE': float(np.sqrt(np.square(b_pred - b_target).mean())), 'MAE_USD': float(np.abs(np.exp(b_pred) - b_dev['SalePrice'].to_numpy()).mean())})
        nested_predictions.append(pd.DataFrame({'model': b_label, 'Id': b_dev['Id'].to_numpy(), 'fold': b_fold_labels, 'SalePrice': b_dev['SalePrice'].to_numpy(), 'actual_log_price': b_target, 'predicted_log_price': b_pred, 'predicted_price': np.exp(b_pred)}))
    pd.DataFrame(b_fold_rows).to_csv(TASK_B_DIR / 'selection_nested_folds.csv', index=False)
    pd.DataFrame(nested_summary).to_csv(TASK_B_DIR / 'selection_nested_metrics.csv', index=False)
    pd.concat(nested_predictions, ignore_index=True).to_csv(TASK_B_DIR / 'selection_nested_oof_predictions.csv', index=False)
    return b_curve

def b_development_sample():
    dev = b_development.copy()
    folds = b_fold_labels.copy()
    assert len(dev) == 1168 and dev.Id.is_unique
    assert set(folds) == set(range(1, N_FOLDS + 1))
    dev["HouseAge"] = dev.YrSold - dev.YearBuilt
    assert pd.to_numeric(dev.SalePrice, errors="raise").gt(0).all()
    dev[B_NUMERIC] = dev[B_NUMERIC].apply(pd.to_numeric, errors="coerce")
    dev[B_CATEGORICAL] = dev[B_CATEGORICAL].replace({"": "Unknown", "NA": "Unknown"})
    return dev, folds


def b_preprocessing(numeric, categorical, *, additive=False):
    b_numeric_steps = [SimpleImputer(strategy='median')]
    if additive:
        b_numeric_steps.append(SplineTransformer(degree=3, n_knots=4, knots='quantile', include_bias=False, extrapolation='constant'))
    b_numeric_steps.append(StandardScaler())
    b_transformers = [('numeric', make_pipeline(*b_numeric_steps), numeric)]
    if categorical:
        b_transformers.append(('categorical', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False), categorical))
    return ColumnTransformer(b_transformers)

def b_comparison_models():
    b_inner = KFold(N_FOLDS, shuffle=True, random_state=SEED)

    def b_tune(preprocessor, b_estimator, grid):
        return GridSearchCV(make_pipeline(preprocessor, b_estimator), grid, cv=b_inner, scoring='neg_root_mean_squared_error', error_score='raise')
    return {'Baseline OLS': make_pipeline(b_preprocessing(B_BASELINE, []), LinearRegression()), 'Expanded OLS': make_pipeline(b_preprocessing(B_NUMERIC, B_CATEGORICAL), LinearRegression()), 'Ridge': b_tune(b_preprocessing(B_NUMERIC, B_CATEGORICAL), Ridge(), {'ridge__alpha': B_ALPHAS}), 'Random forest': b_tune(b_preprocessing(B_NUMERIC, B_CATEGORICAL), RandomForestRegressor(n_estimators=150, random_state=SEED, n_jobs=2), {'randomforestregressor__min_samples_leaf': [1, 3, 7], 'randomforestregressor__max_features': [0.7, 1.0]}), 'GAM': b_tune(b_preprocessing(B_NUMERIC, B_CATEGORICAL, additive=True), Ridge(), {'ridge__alpha': B_ALPHAS})}

def b_errors(b_group):
    return {'log_RMSE': np.sqrt(np.mean((b_group.actual_log_price - b_group.predicted_log_price) ** 2)), 'MAE_USD': np.mean(np.abs(b_group.SalePrice - b_group.predicted_price))}

def b_run_comparison():
    b_dev, b_folds = b_development_sample()
    b_predictors = b_dev[B_NUMERIC + B_CATEGORICAL]
    b_log_price = np.log(b_dev.SalePrice)
    b_predictions, b_settings = ([], [])
    for b_fold in range(1, N_FOLDS + 1):
        b_train, b_valid = (b_folds != b_fold, b_folds == b_fold)
        for b_name, b_model in b_comparison_models().items():
            b_model.fit(b_predictors.loc[b_train], b_log_price.loc[b_train])
            b_prediction = b_model.predict(b_predictors.loc[b_valid])
            b_predictions.append(pd.DataFrame({'model': b_name, 'fold': b_fold, 'Id': b_dev.Id[b_valid], 'SalePrice': b_dev.SalePrice[b_valid], 'actual_log_price': b_log_price[b_valid], 'predicted_log_price': b_prediction, 'predicted_price': np.exp(b_prediction)}))
            if isinstance(b_model, GridSearchCV):
                b_settings.append({'model': b_name, 'fold': b_fold, 'inner_mean_log_RMSE': -b_model.best_score_, **b_model.best_params_})
        print(f'Completed fold {b_fold}', flush=True)
    b_oof = pd.concat(b_predictions, ignore_index=True)
    assert not b_oof.duplicated(['model', 'Id']).any()
    assert b_oof.groupby('model').size().eq(len(b_dev)).all()
    assert np.isfinite(b_oof.predicted_price).all()
    b_pooled = pd.DataFrame([{'model': b_name, **b_errors(b_group)} for b_name, b_group in b_oof.groupby('model', sort=False)])
    b_fold_metrics = pd.DataFrame([{'model': b_name, 'fold': b_fold, **b_errors(b_group)} for (b_name, b_fold), b_group in b_oof.groupby(['model', 'fold'], sort=False)])
    print(b_pooled.to_string(index=False))
    return (b_pooled, b_fold_metrics, b_oof, pd.DataFrame(b_settings))


def b_recompute_coefficients(b_predictions):
    b_fold_data, b_fold_assignments = b_development_sample()
    b_fold_X = b_fold_data[B_NUMERIC + B_CATEGORICAL]
    b_fold_y = np.log(b_fold_data.SalePrice)
    b_fold_coefficient_rows = []
    for b_fold in sorted(set(b_fold_assignments)):
        b_train, b_valid = (b_fold_assignments != b_fold, b_fold_assignments == b_fold)
        for b_model_name, b_candidate in b_comparison_models().items():
            if b_model_name not in ('Expanded OLS', 'Ridge'):
                continue
            b_fitted = b_candidate.fit(b_fold_X.loc[b_train], b_fold_y.loc[b_train])
            b_tuned = isinstance(b_fitted, GridSearchCV)
            b_pipeline = b_fitted.best_estimator_ if b_tuned else b_fitted
            b_alpha = b_fitted.best_params_['ridge__alpha'] if b_tuned else None
            b_expected = b_predictions.loc[b_predictions.model.eq(b_model_name) & b_predictions.fold.eq(b_fold)].set_index('Id').loc[b_fold_data.Id[b_valid], 'predicted_log_price']
            np.testing.assert_allclose(b_pipeline.predict(b_fold_X.loc[b_valid]), b_expected, atol=1e-10, rtol=1e-10)
            b_preprocess, b_estimator = (b_pipeline.steps[0][1], b_pipeline.steps[-1][1])
            b_scaler = b_preprocess.named_transformers_['numeric'].named_steps['standardscaler']
            b_encoder = b_preprocess.named_transformers_['categorical']
            b_weights = b_estimator.coef_.copy()
            b_weights[:len(B_NUMERIC)] /= b_scaler.scale_
            b_intercept = b_estimator.intercept_ - b_weights[:len(B_NUMERIC)] @ b_scaler.mean_
            b_terms = [('Intercept', None, None, b_intercept)]
            b_terms.extend(((b_name, None, None, b_weight) for b_name, b_weight in zip(B_NUMERIC, b_weights)))
            b_offsets = iter(b_weights[len(B_NUMERIC):])
            for b_name, b_levels, b_dropped in zip(B_CATEGORICAL, b_encoder.categories_, b_encoder.drop_idx_):
                b_reference = b_levels[b_dropped]
                b_terms.extend(((b_name, b_level, b_reference, next(b_offsets)) for b_index, b_level in enumerate(b_levels) if b_index != b_dropped))
            assert next(b_offsets, None) is None
            b_fold_coefficient_rows.extend(({'model': b_model_name, 'fold': b_fold, 'predictor': b_name, 'level': b_level, 'reference_category': b_reference, 'coefficient': b_weight, 'ridge_alpha': b_alpha} for b_name, b_level, b_reference, b_weight in b_terms))
    b_fold_coefficients = pd.DataFrame(b_fold_coefficient_rows)
    assert not b_fold_coefficients.duplicated(['model', 'fold', 'predictor', 'level']).any()
    b_numeric_coefficients = b_fold_coefficients[b_fold_coefficients.predictor.isin(B_NUMERIC)]
    assert b_numeric_coefficients.groupby(['model', 'predictor']).size().eq(5).all()
    return b_fold_coefficients

def b_robust_prediction_metrics(actual, log_prediction, dollar_prediction=None):
    if dollar_prediction is None:
        dollar_prediction = np.exp(log_prediction)
    return {'log_RMSE': np.sqrt(np.mean((np.log(actual) - log_prediction) ** 2)), 'MAE_USD': np.mean(np.abs(actual - dollar_prediction))}

def b_robust_bootstrap(oof, label):
    wide = oof.pivot(index='Id', columns='model', values='predicted_log_price')
    actual = oof.groupby('Id').SalePrice.first().loc[wide.index].to_numpy()
    assert wide.notna().all().all()
    base = wide['Expanded OLS'].to_numpy()
    rng = np.random.default_rng(2026)
    idx = rng.integers(0, len(actual), size=(10000, len(actual)))
    result = []
    for other in wide.columns.drop('Expanded OLS'):
        alt = wide[other].to_numpy()
        for metric, a, b, aggregate in [('log_RMSE', (np.log(actual) - base) ** 2, (np.log(actual) - alt) ** 2, np.sqrt), ('MAE_USD', abs(actual - np.exp(base)), abs(actual - np.exp(alt)), lambda x: x)]:
            draws = aggregate(a[idx].mean(axis=1)) - aggregate(b[idx].mean(axis=1))
            lower, upper = np.quantile(draws, [0.025, 0.975])
            result.append({'comparison': f'Expanded OLS minus {other}', 'metric': metric, 'difference': aggregate(a.mean()) - aggregate(b.mean()), 'lower_95': lower, 'upper_95': upper, 'includes_zero': lower <= 0 <= upper})
    pd.DataFrame(result).to_csv(B_ROBUSTNESS_DIR / f'{label}.csv', index=False)

def b_robust_nested(s):
    pos = s['outer']
    baseline, chosen_rows, oof = (s['BASELINE'], [], np.full(len(s['dev']), np.nan))
    for fold, (train, test) in enumerate(pos, 1):
        inner = [(train[a], train[b]) for a, b in s['KFold'](5, shuffle=True, random_state=2026).split(train)]
        selected, scores = s['select'](inner)
        size = len(baseline) + s['choose_size'](scores)
        chosen = selected[:size]
        oof[test] = s['predict'](s['design'](train, test), chosen, s['target'][train])
        chosen_rows.append({'fold': fold, 'n_predictors': size, 'selected_variables': '|'.join(chosen), **b_robust_prediction_metrics(s['dev'].SalePrice.iloc[test], oof[test])})
    metrics = b_robust_prediction_metrics(s['dev'].SalePrice, oof)
    assert round(metrics['log_RMSE'], 4) == 0.1547
    pd.DataFrame(chosen_rows).to_csv(B_ROBUSTNESS_DIR / 'nested_selection_folds.csv', index=False)
    pd.DataFrame([metrics]).to_csv(B_ROBUSTNESS_DIR / 'nested_selection_metrics.csv', index=False)
    counts = pd.Series([term for row in chosen_rows for term in row['selected_variables'].split('|')]).value_counts()
    frequency = pd.Series(0, index=baseline + s['candidates'], name='folds_selected')
    frequency.loc[counts.index] = counts
    frequency.sort_values(ascending=False).rename_axis('predictor').reset_index().assign(fraction=lambda x: x.folds_selected / len(pos)).to_csv(B_ROBUSTNESS_DIR / 'selection_frequency.csv', index=False)
    pd.DataFrame({'candidate': s['candidates']}).to_csv(B_ROBUSTNESS_DIR / 'forward_candidates.csv', index=False)

def b_robust_forest(s):
    frame, folds = s['development_sample']()
    X, y = (frame[s['NUMERIC'] + s['CATEGORICAL']], np.log(frame.SalePrice))
    template = s['comparison_models']()['Random forest']
    template.param_grid = {'randomforestregressor__min_samples_leaf': [1, 2, 3, 5, 7, 12], 'randomforestregressor__max_features': [0.35, 0.5, 0.7, 0.85, 1.0]}
    rows, preds = ([], [])
    for fold in sorted(set(folds)):
        train, test = (folds != fold, folds == fold)
        model = clone(template).fit(X.loc[train], y.loc[train])
        prediction = model.predict(X.loc[test])
        rows.append({'fold': fold, **model.best_params_, 'inner_log_RMSE': -model.best_score_, **b_robust_prediction_metrics(frame.loc[test, 'SalePrice'], prediction)})
        preds.append(pd.DataFrame({'Id': frame.Id[test], 'fold': fold, 'SalePrice': frame.SalePrice[test], 'model': 'Random forest (expanded grid)', 'predicted_log_price': prediction}))
    pd.DataFrame(rows).to_csv(B_ROBUSTNESS_DIR / 'forest_expanded_grid_folds.csv', index=False)
    preds = pd.concat(preds)
    preds.to_csv(B_ROBUSTNESS_DIR / 'forest_expanded_grid_oof.csv', index=False)
    saved = s['predictions']
    b_robust_bootstrap(pd.concat([saved[saved.model.ne('Random forest')][preds.columns], preds]), 'bootstrap_expanded_grid')
    print(b_robust_prediction_metrics(preds.SalePrice, preds.predicted_log_price), flush=True)

def b_robust_supplementary(s):
    frame, fold_ids = s['development_sample']()
    numeric, categorical, base = (s['NUMERIC'], s['CATEGORICAL'], s['BASELINE'])
    target = frame.SalePrice.to_numpy()
    positions = np.arange(len(frame))
    models = s['comparison_models']()

    def b_robust_ols(num, cat):
        return s['make_pipeline'](s['preprocessing'](num, cat), s['LinearRegression']())

    def b_robust_cv_predictions(model, splits, *, raw_target=False, quality_cat=False):
        data = frame.copy()
        if quality_cat:
            data['OverallQual'] = data['OverallQual'].astype(str)
        evaluated, predictions = ([], [])
        for train, test in splits:
            actual = target[train]
            fitted = clone(model).fit(data.iloc[train], actual if raw_target else np.log(actual))
            pred = fitted.predict(data.iloc[test])
            evaluated.extend(test)
            predictions.extend(pred)
        return (target[evaluated], np.asarray(predictions))

    def b_robust_cv(model, splits):
        actual, log_prediction = b_robust_cv_predictions(model, splits)
        return {'n_evaluated': len(actual), **b_robust_prediction_metrics(actual, log_prediction)}
    shared = [(positions[fold_ids != k], positions[fold_ids == k]) for k in sorted(set(fold_ids))]
    full = b_robust_cv(models['Expanded OLS'], shared)
    dropped = [{'removed': 'None', **full}]
    for term in ['Neighborhood', 'OverallCond', 'GarageCars', 'BsmtExposure', 'MSZoning']:
        dropped.append({'removed': term, **b_robust_cv(b_robust_ols([x for x in numeric if x != term], [x for x in categorical if x != term]), shared)})
    pd.DataFrame(dropped).assign(delta_log_RMSE=lambda t: t.log_RMSE - full['log_RMSE'], delta_MAE_USD=lambda t: t.MAE_USD - full['MAE_USD']).to_csv(B_ROBUSTNESS_DIR / 'drop_one_ols.csv', index=False)
    variants, model_predictions = ([], [])
    for raw_target in (False, True):
        for quality_cat in (False, True):
            num = [x for x in numeric if not (x == 'OverallQual' and quality_cat)]
            cat = categorical + (['OverallQual'] if quality_cat else [])
            actual, predicted = b_robust_cv_predictions(b_robust_ols(num, cat), shared, raw_target=raw_target, quality_cat=quality_cat)
            dollars = predicted if raw_target else np.exp(predicted)
            positive = dollars > 0
            log_prediction = np.full(len(dollars), np.nan)
            log_prediction[positive] = np.log(dollars[positive]) if raw_target else predicted[positive]
            variants.append({'target': 'price' if raw_target else 'log price', 'OverallQual': 'categorical' if quality_cat else 'numeric', 'n_evaluated': len(actual), 'n_nonpositive': int((~positive).sum()), **b_robust_prediction_metrics(actual, log_prediction, dollars)})
            model_predictions.append((actual, log_prediction))
    common = np.logical_and.reduce([np.isfinite(pred) for _, pred in model_predictions])
    for row, (actual, pred) in zip(variants, model_predictions):
        row['n_common_positive'] = int(common.sum())
        row['log_RMSE_common_positive'] = b_robust_prediction_metrics(actual[common], pred[common])['log_RMSE']
    pd.DataFrame(variants).to_csv(B_ROBUSTNESS_DIR / 'modeling_choices.csv', index=False)
    core_numeric = [*base, 'OverallCond', 'GarageCars']
    core_categorical = ['Neighborhood']
    secondary = b_robust_ols(core_numeric, core_categorical)
    pd.DataFrame([{'model': 'Six-predictor core OLS', 'predictors': '|'.join(core_numeric + core_categorical), **b_robust_cv(secondary, shared)}]).to_csv(B_ROBUSTNESS_DIR / 'secondary_core_ols.csv', index=False)
    scopes = [('Original folds', shared)]
    for label, eligible in [('GrLivArea <= 4000', frame.GrLivArea.le(4000).to_numpy()), ('Exclude Abnorml and Partial', ~frame.SaleCondition.isin(['Abnorml', 'Partial']).to_numpy())]:
        scopes.append((label, [(train[eligible[train]], test[eligible[test]]) for train, test in shared]))
    scopes.append(('2006–08 train / 2009–10 test', [(positions[frame.YrSold.le(2008)], positions[frame.YrSold.ge(2009)])]))
    for seed in (11, 42, 101, 2027, 31415):
        scopes.append((f'CV seed {seed}', list(s['KFold'](5, shuffle=True, random_state=seed).split(frame))))
    stability = [{'scenario': label, 'model': name, **b_robust_cv(models[name], splits)} for label, splits in scopes for name in ('Baseline OLS', 'Expanded OLS', 'Ridge', 'GAM')]
    pd.DataFrame(stability).to_csv(B_ROBUSTNESS_DIR / 'robustness_metrics.csv', index=False)
    groups = frame.Neighborhood.to_numpy()
    splits = list(GroupKFold(n_splits=len(np.unique(groups))).split(frame, groups=groups))
    grouped = []
    lono_models = {'Baseline OLS': models['Baseline OLS'], 'Expanded OLS': models['Expanded OLS'], 'Expanded OLS without Neighborhood': b_robust_ols(numeric, [x for x in categorical if x != 'Neighborhood'])}
    for name, model in lono_models.items():
        grouped.append({'model': name, 'neighborhood': 'Pooled', **b_robust_cv(model, splits)})
        for train, test in splits:
            grouped.append({'model': name, 'neighborhood': groups[test[0]], **b_robust_cv(model, [(train, test)])})
    pd.DataFrame(grouped).to_csv(B_ROBUSTNESS_DIR / 'leave_one_neighborhood_out.csv', index=False)

def b_robust_rebase_categorical_coefficients():
    coef = pd.read_csv(TASK_B_DIR / 'fold_coefficients_ols_ridge.csv')
    refs = {'Neighborhood': 'NAmes', 'MSZoning': 'RL', 'BsmtExposure': 'No'}
    contrasts = []
    for (name, fold, term), block in coef[coef.level.notna()].groupby(['model', 'fold', 'predictor']):
        reference = block.reference_category.iloc[0]
        weights = block.set_index('level').coefficient.to_dict()
        weights[reference] = 0.0
        anchor = refs[term]
        assert anchor in weights
        for level, value in weights.items():
            contrasts.append({'model': name, 'fold': fold, 'predictor': term, 'level': level, 'old_reference': reference, 'new_reference': anchor, 'original_coefficient': value, 'rebased_coefficient': value - weights[anchor]})
    return pd.DataFrame(contrasts)

def b_robust_refit_reference(s):
    frame, folds = s['development_sample']()
    numeric, categorical = (s['NUMERIC'], s['CATEGORICAL'])
    anchors = ['NAmes', 'No', 'RL']
    previous = b_robust_rebase_categorical_coefficients()
    tuning = pd.read_csv(TASK_B_DIR / 'tuning.csv').query("model == 'Ridge'").set_index('fold')
    rows = []
    for fold in sorted(set(folds)):
        train = folds != fold
        for name in ('Expanded OLS', 'Ridge'):
            preprocessing = s['preprocessing'](numeric, categorical)
            preprocessing.set_params(categorical__drop=anchors)
            estimator = s['LinearRegression']() if name == 'Expanded OLS' else s['Ridge'](alpha=tuning.loc[fold, 'ridge__alpha'])
            model = s['make_pipeline'](preprocessing, estimator)
            model.fit(frame.loc[train], np.log(frame.SalePrice[train]))
            encoder = preprocessing.named_transformers_['categorical']
            weights = iter(estimator.coef_[len(numeric):])
            for term, levels, dropped in zip(categorical, encoder.categories_, encoder.drop_idx_):
                rows.extend(({'model': name, 'fold': fold, 'predictor': term, 'level': level, 'refit_coefficient': 0.0 if i == dropped else next(weights)} for i, level in enumerate(levels)))
            assert next(weights, None) is None
    keys = ['model', 'fold', 'predictor', 'level']
    aligned = previous.merge(pd.DataFrame(rows), on=keys, validate='one_to_one')
    assert len(aligned) == len(previous) == len(rows)
    b_robust_ols = aligned.model.eq('Expanded OLS')
    np.testing.assert_allclose(aligned.loc[b_robust_ols, 'rebased_coefficient'], aligned.loc[b_robust_ols, 'refit_coefficient'], atol=1e-10)
    aligned.to_csv(B_ROBUSTNESS_DIR / 'categorical_refit_coefficients.csv', index=False)
    aligned.groupby(['model', 'predictor', 'level', 'old_reference', 'new_reference']).agg(folds=('fold', 'count'), original_SD=('original_coefficient', 'std'), rebased_SD=('rebased_coefficient', 'std'), refit_SD=('refit_coefficient', 'std')).reset_index().to_csv(B_ROBUSTNESS_DIR / 'categorical_coefficient_variability.csv', index=False)


def b_robustness_scope():
    """Explicit shared inputs for the supplementary computations."""
    return {
        "outer": b_outer, "BASELINE": B_BASELINE, "dev": b_dev,
        "KFold": KFold, "select": b_select, "choose_size": b_choose_size,
        "predict": b_predict, "design": b_design, "target": b_target,
        "candidates": b_candidates, "development_sample": b_development_sample,
        "NUMERIC": B_NUMERIC, "CATEGORICAL": B_CATEGORICAL,
        "comparison_models": b_comparison_models, "predictions": b_predictions,
        "make_pipeline": make_pipeline, "preprocessing": b_preprocessing,
        "LinearRegression": LinearRegression, "Ridge": Ridge,
    }


def b_run_robustness(section="all"):
    """Reproduce one supplied robustness section using Task A's fixed handoff."""
    if section not in {"core", "nested", "forest", "reference", "all"}:
        raise ValueError("Unknown robustness section: " + str(section))
    B_ROBUSTNESS_DIR.mkdir(parents=True, exist_ok=True)
    b_scope = b_robustness_scope()
    if section in ("core", "all"):
        b_robust_bootstrap(b_predictions, "bootstrap_original_models")
        b_robust_supplementary(b_scope)
    if section in ("reference", "all"):
        b_robust_refit_reference(b_scope)
    if section in ("nested", "all"):
        b_robust_nested(b_scope)
    if section in ("forest", "all"):
        b_robust_forest(b_scope)


if __name__ == "__main__":
    b_parser = argparse.ArgumentParser(description=__doc__)
    b_parser.add_argument("section", choices=["core", "nested", "forest", "reference", "all"], nargs="?", default="all")
    b_parser.add_argument("--dir", type=Path, default=Path(__file__).resolve().parents[1], help="Complete Project_Final_1.0 folder")
    b_args = b_parser.parse_args()
    DIR = b_args.dir.expanduser().resolve()
    b_marker_path = DIR / "project_manifest.json"
    if not b_marker_path.is_file() or json.loads(b_marker_path.read_text()).get("project_id") != "ames_housing_project_final_1_0":
        b_parser.error("--dir must identify the complete Project_Final_1.0 folder (project_manifest.json required).")
    TASK_A_DIR = DIR / "Task_A_outputs"
    TASK_B_DIR = DIR / "Task_B_outputs"
    B_ROBUSTNESS_DIR = TASK_B_DIR / "Robustness"
    SEED = 2026
    N_FOLDS = 5
    BASELINE_FEATURES = ["GrLivArea", "OverallQual", "HouseAge"]
    B_MODEL_ORDER = ['Baseline OLS', 'Expanded OLS', 'Ridge', 'Random forest', 'GAM']
    B_BASELINE = list(BASELINE_FEATURES)
    B_NUMERIC = [*B_BASELINE, 'OverallCond', 'GarageCars']
    B_CATEGORICAL = ['Neighborhood', 'BsmtExposure', 'MSZoning']
    B_SELECTED_FEATURES = [*B_BASELINE, 'Neighborhood', 'OverallCond', 'GarageCars', 'BsmtExposure', 'MSZoning']
    B_ALPHAS = np.logspace(-3, 4, 29)
    B_MAX_ADDITIONS = 15
    B_FIGURE_DIR = TASK_B_DIR / 'figures'
    TASK_B_DIR.mkdir(parents=True, exist_ok=True)
    B_FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    b_development_path = TASK_A_DIR / 'development_raw.csv'
    b_folds_path = TASK_A_DIR / 'cv_folds.csv'
    if not b_development_path.is_file() or not b_folds_path.is_file():
        raise FileNotFoundError("Run Task A's handoff section first; development_raw.csv and cv_folds.csv are required.")
    b_development = pd.read_csv(b_development_path, keep_default_na=False)
    b_fold_manifest = pd.read_csv(b_folds_path).set_index('Id', verify_integrity=True)
    assert b_development['Id'].is_unique and len(b_development) == 1168
    assert set(b_fold_manifest.index) == set(b_development['Id'])
    b_fold_labels = b_fold_manifest.loc[b_development['Id'], 'validation_fold'].to_numpy(dtype=int)
    assert set(b_fold_labels) == set(range(1, N_FOLDS + 1))
    b_outer = [(np.flatnonzero(b_fold_labels != b_fold), np.flatnonzero(b_fold_labels == b_fold)) for b_fold in range(1, N_FOLDS + 1)]
    b_dev = b_development.copy()
    b_dev['HouseAge'] = b_dev['YrSold'] - b_dev['YearBuilt']
    b_target = np.log(pd.to_numeric(b_dev['SalePrice'], errors='raise').to_numpy(dtype=float))
    assert np.isfinite(b_target).all()
    b_candidates = sorted(set(b_dev) - {'Id', 'SalePrice', *B_BASELINE})
    assert len(b_candidates) == 77
    print('Task B input:', TASK_A_DIR)
    print('Task B output:', TASK_B_DIR)
    print('Development rows:', len(b_development), '; folds:', N_FOLDS)
    b_predictions = pd.read_csv(TASK_B_DIR / "oof_predictions.csv")
    assert set(b_predictions["Id"]) == set(b_development["Id"])
    for b_name, b_part in b_predictions.groupby("model"):
        b_aligned = b_part.set_index("Id", verify_integrity=True).loc[b_development["Id"]]
        np.testing.assert_array_equal(b_aligned["fold"], b_fold_labels)
        np.testing.assert_allclose(b_aligned["SalePrice"], b_development["SalePrice"])
    b_run_robustness(b_args.section)
    print("Saved robustness section:", b_args.section, "to", B_ROBUSTNESS_DIR)
