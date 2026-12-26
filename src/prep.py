"""Window-level preprocessing for the EGX financial-distress thesis.

Everything that is *learned from data* lives here and is fitted on the
training rows of one rolling window only, then applied unchanged to that
window's test rows:

    (a) was_missing indicator columns (a flag identical in training to an earlier one is dropped)
    (b) median fill (training median)
    (c) caps at the training 1st / 99th percentiles (continuous features only)
    (d) log1p for MVETL and SalesTA (after capping)
    (e) StandardScaler (fitted and returned, NOT applied; for LR / SVM / MLP)
    (f) class weight = negatives / positives in the training rows

No model is fitted here.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

LOG_FEATURES = ("MVETL", "SalesTA")
# Macro variables take one value per year (the same for every firm), so they are never capped.
MACRO_VARS = ("CPI_infl", "RealGDP_growth", "CBE_rate", "EGPUSD")
NO_CAP = ("COVID", "neg_equity") + MACRO_VARS


def _is_binary(s):
    vals = set(pd.unique(s.dropna()))
    return len(vals) > 0 and vals <= {0, 1}


def prepare_window(train, test, features, label="FD_next",
                   no_cap=NO_CAP, log_features=LOG_FEATURES):
    """Fit preprocessing on `train` only and apply it to `train` and `test`.

    Parameters
    ----------
    train, test : DataFrame
        Rows of one window. Neither is modified in place.
    features : list of str
        Feature columns to process.
    label : str
        Binary target column in `train`, used for the class weight.
    no_cap : iterable of str
        Features never capped. Binary (0/1) features are never capped either.
    log_features : iterable of str
        Features given log1p after capping.

    Returns
    -------
    train_p, test_p : DataFrame
        Processed copies. Original feature columns are replaced by processed
        values; `<feature>_was_missing` columns are added where needed.
    fitted : dict
        Every value learned from `train`, so it can be reported.
    """
    features = list(features)
    tr, te = train.copy(), test.copy()
    fitted = {"features": features, "n_train": len(tr), "n_test": len(te)}

    # (a) was_missing flags: any blank in train OR test
    miss = [f for f in features if tr[f].isna().any() or te[f].isna().any()]
    fitted["blanks_train"] = {f: int(tr[f].isna().sum()) for f in miss}
    fitted["blanks_test"] = {f: int(te[f].isna().sum()) for f in miss}
    flag_cols = []
    for f in miss:
        col = f"{f}_was_missing"
        tr[col] = tr[f].isna().astype(int)
        te[col] = te[f].isna().astype(int)
        flag_cols.append(col)
    # drop a flag identical (in the training rows) to an earlier one; keep the first
    dropped = {}
    for i, c in enumerate(flag_cols):
        for k in flag_cols[:i]:
            if k not in dropped and tr[c].equals(tr[k]):
                dropped[c] = k
                break
    for c in dropped:
        tr.drop(columns=c, inplace=True)
        te.drop(columns=c, inplace=True)
    flag_cols = [c for c in flag_cols if c not in dropped]
    fitted["was_missing_dropped"] = dropped   # {dropped column: identical column kept}
    fitted["was_missing_cols"] = flag_cols

    # (b) median fill, training median
    med = tr[features].median()
    fitted["median"] = med.round(6).to_dict()
    tr[features] = tr[features].fillna(med)
    te[features] = te[features].fillna(med)

    # (c) caps at training 1st / 99th percentiles of the OBSERVED training values
    binary = [f for f in features if _is_binary(train[f])]
    cap_cols = [f for f in features if f not in no_cap and f not in binary]
    fitted["not_capped"] = [f for f in features if f not in cap_cols]
    caps, n_capped = {}, {}
    for f in cap_cols:
        lo, hi = train[f].dropna().quantile([0.01, 0.99])
        caps[f] = (round(float(lo), 6), round(float(hi), 6))
        n_capped[f] = {
            "train_low": int((tr[f] < lo).sum()), "train_high": int((tr[f] > hi).sum()),
            "test_low": int((te[f] < lo).sum()), "test_high": int((te[f] > hi).sum()),
        }
        tr[f] = tr[f].clip(lo, hi)
        te[f] = te[f].clip(lo, hi)
    fitted["caps_p1_p99"] = caps
    fitted["n_capped"] = n_capped

    # (d) log1p after capping
    logged = [f for f in log_features if f in features]
    for f in logged:
        for d in (tr, te):
            if (d[f] <= -1).any():
                raise ValueError(f"log1p undefined: {f} has values <= -1 after capping")
            d[f] = np.log1p(d[f])
    fitted["log1p"] = logged

    # (e) scaler: fitted on training model columns, returned but not applied
    model_cols = features + flag_cols
    scaler = StandardScaler().fit(tr[model_cols])
    fitted["model_cols"] = model_cols
    fitted["scaler"] = scaler
    fitted["scaler_mean"] = dict(zip(model_cols, np.round(scaler.mean_, 6)))
    fitted["scaler_scale"] = dict(zip(model_cols, np.round(scaler.scale_, 6)))

    # (f) class weight
    pos = int((train[label] == 1).sum())
    neg = int((train[label] == 0).sum())
    fitted["n_pos_train"], fitted["n_neg_train"] = pos, neg
    fitted["class_weight"] = round(neg / pos, 4) if pos else np.nan

    return tr, te, fitted
