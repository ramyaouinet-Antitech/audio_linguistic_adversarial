"""Table 5 (logistic-regression feature attribution) and Table 7 (detector
approximators) of the paper, on a per-sample feature table."""
import warnings

import numpy as np
import pandas as pd

# Paper Table 5 rows, in order. Semantic similarity is excluded (high VIF).
REGRESSION_FEATURES = [
    ("perturbed_pct", "Perturbed Percentage"),
    ("d_readability", "Δ Readability"),
    ("d_ppl", "Δ PPL"),
    ("d_tree_depth", "Δ Tree Depth"),
    ("d_duration", "Δ Duration"),
    ("dtw_distance", "DTW Distance"),
    ("d_phoneme_ppl", "Δ Phoneme PPL"),
    ("d_CE", "Δ Content Enjoyment"),
    ("d_CU", "Δ Content Usefulness"),
    ("d_PC", "Δ Production Complexity"),
    ("d_PQ", "Δ Production Quality"),
    ("audio_encoder_similarity", "Audio Encoder Similarity"),
    ("spoof_f1", "Spoof F1"),
    ("bonafide_f1", "Bona-fide F1"),
]
LABELS = dict(REGRESSION_FEATURES + [("semantic_similarity", "Semantic Similarity")])
TARGET = "bonafide"  # detector's bona-fide decision on the adversarial sample


def usable_features(df, candidates):
    """Drop features that are missing or constant (e.g. per-experiment
    features when all samples come from one experiment)."""
    keep, dropped = [], {}
    for f in candidates:
        if f not in df or df[f].isna().all():
            dropped[f] = "not computed"
        elif df[f].nunique(dropna=True) < 2:
            dropped[f] = "constant"
        else:
            keep.append(f)
    return keep, dropped


def standardize(X):
    sd = X.std(ddof=0).replace(0, 1)
    return (X - X.mean()) / sd


def vif_table(df, features):
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    import statsmodels.api as sm
    X = sm.add_constant(standardize(df[features].astype(float)))
    rows = []
    for i, f in enumerate(features, start=1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            v = variance_inflation_factor(X.values, i)
        rows.append({"feature": LABELS.get(f, f), "vif": float(v)})
    return pd.DataFrame(rows)


def drop_redundant(df, features, max_vif=1e3):
    """Drop features that are (numerically) linear combinations of others,
    e.g. per-experiment features when there are only a few experiments, which
    all just encode the detector. Removes the highest-VIF feature until every
    VIF is below `max_vif`. Returns (kept, {feature: vif_when_dropped})."""
    kept, dropped = list(features), {}
    while len(kept) > 1:
        v = vif_table(df, kept)
        worst = int(v["vif"].fillna(np.inf).values.argmax())
        if not (v["vif"].iloc[worst] > max_vif or np.isnan(v["vif"].iloc[worst])):
            break
        dropped[kept[worst]] = float(v["vif"].iloc[worst])
        kept.pop(worst)
    return kept, dropped


def logistic_regression(df, features):
    """Logit(bona fide) ~ standardized features. Returns (table, info)."""
    import statsmodels.api as sm
    X = sm.add_constant(standardize(df[features].astype(float)))
    y = df[TARGET].astype(int)
    info = {"n": int(len(y)), "positives": int(y.sum()), "method": "MLE"}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            res = sm.Logit(y, X).fit(disp=0, maxiter=200)
            if not res.mle_retvals.get("converged", True):
                raise np.linalg.LinAlgError("did not converge")
        except Exception as e:  # perfect separation / singular matrix on small data
            res = None
            info["method"] = (f"ridge (L2, C=1) logistic regression: MLE failed ({type(e).__name__}); "
                              "coefficients only, no standard errors or p-values")
        info["warnings"] = sorted({str(w.message).split("\n")[0][:120] for w in caught})
    if res is None:
        from sklearn.linear_model import LogisticRegression
        lr = LogisticRegression(C=1.0, max_iter=5000).fit(X[features].values, y.values)
        coef, se, z, p = lr.coef_[0], [np.nan] * len(features), [np.nan] * len(features), [np.nan] * len(features)
    else:
        coef, se, z, p = (res.params[features].values, res.bse[features].values,
                          res.tvalues[features].values, res.pvalues[features].values)
        info["pseudo_r2"] = float(res.prsquared)
    table = pd.DataFrame({"feature": [LABELS.get(f, f) for f in features],
                          "coef": coef, "std_err": se, "z": z, "p": p})
    return table, info


def approximator_models(seed=0, n=None):
    from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=seed),
        "SVM (poly kernel)": make_pipeline(StandardScaler(), SVC(kernel="poly")),
        "AdaBoost": AdaBoostClassifier(random_state=seed),
    }
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(n_estimators=300, eval_metric="logloss", random_state=seed)
    except Exception as e:
        models["XGBoost"] = e
    try:
        from lightgbm import LGBMClassifier
        # LightGBM's default min_child_samples=20 can't split small datasets.
        leaf = 20 if n is None else int(max(2, min(20, n // 10)))
        models["LightGBM"] = LGBMClassifier(n_estimators=300, random_state=seed, verbose=-1,
                                            min_child_samples=leaf)
    except Exception as e:
        models["LightGBM"] = e
    order = ["Logistic Regression", "XGBoost", "Random Forest", "SVM (poly kernel)", "LightGBM", "AdaBoost"]
    return {k: models[k] for k in order}


def approximators(df, features, folds=5, seed=0):
    """Predict the detector's bona-fide decision from the features with
    stratified k-fold cross-validation (split not stated in the paper).
    Precision / recall / F1 are for the bona-fide class, pooled over folds."""
    from sklearn.metrics import f1_score, precision_score, recall_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    X = df[features].astype(float).fillna(df[features].astype(float).median()).values
    y = df[TARGET].astype(int).values
    minority = int(min(y.sum(), len(y) - y.sum()))
    k = min(folds, minority)
    if k < 2:
        return pd.DataFrame(), {"skipped": f"need >= 2 samples of each class (have {minority} in the minority)"}
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    rows = []
    for name, model in approximator_models(seed, n=len(y)).items():
        if isinstance(model, Exception):
            rows.append({"model": name, "error": f"{type(model).__name__}: {str(model).splitlines()[0][:100]}"})
            continue
        pred = cross_val_predict(model, X, y, cv=cv)
        rows.append({"model": name,
                     "precision": 100 * precision_score(y, pred, zero_division=0),
                     "recall": 100 * recall_score(y, pred, zero_division=0),
                     "f1": 100 * f1_score(y, pred, zero_division=0)})
    return pd.DataFrame(rows), {"folds": k, "n": int(len(y)), "positives": int(y.sum())}
