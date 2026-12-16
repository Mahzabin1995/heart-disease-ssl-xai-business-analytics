"""Strict local CSV ingestion, synthetic fixture and leakage-safe splits."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import re
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURES = ("age", "sex", "chest_pain_type", "resting_bp_s", "cholesterol",
            "fasting_blood_sugar", "resting_ecg", "max_heart_rate",
            "exercise_angina", "oldpeak", "st_slope")
CONT = (0, 3, 4, 7, 9)
CATS = {1: (0, 1), 2: (1, 2, 3, 4), 5: (0, 1), 6: (0, 1, 2),
        8: (0, 1), 10: (1, 2, 3)}
TARGET = "target"
# This mapping is intentionally restricted to the manuscript's numeric coding.
ALIASES = {"resting_bp": "resting_bp_s", "resting_bps": "resting_bp_s",
           "max_hr": "max_heart_rate", "st_depression": "oldpeak"}

def normalize_header(name):
    s = re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")
    return ALIASES.get(s, s)

def validate(df):
    df = df.rename(columns=normalize_header)
    if df.columns.duplicated().any():
        raise ValueError("Duplicate normalized headers")
    required = [*FEATURES, TARGET]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {sorted(missing)}")
    df = df[required].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError("Missing or non-finite values: resolve with documented protocol")
    for idx, values in CATS.items():
        if not df[FEATURES[idx]].isin(values).all():
            raise ValueError(f"Unexpected coding for {FEATURES[idx]}; verify dataset dictionary")
    if not df[TARGET].isin([0, 1]).all():
        raise ValueError("Target must use binary 0/1 codes")
    if (df[["age", "resting_bp_s", "cholesterol", "max_heart_rate"]] < 0).any().any():
        raise ValueError("Negative demographic/measurement value")
    return df.reset_index(drop=True)

def load_csv(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Local CSV not found: {path}")
    return validate(pd.read_csv(path))

def fingerprint(path):
    with Path(path).open("rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

def synthetic(n=320, seed=42):
    """Artificial software-test records: no patients and no clinical validity."""
    if n < 40:
        raise ValueError("Synthetic fixture needs at least 40 rows")
    r = np.random.default_rng(seed)
    age = r.integers(35, 80, n)
    sex = r.integers(0, 2, n)
    cp = r.integers(1, 5, n)
    bp = r.normal(130, 17, n).clip(80, 210)
    chol = r.normal(220, 45, n).clip(80, 400)
    sugar = r.integers(0, 2, n)
    ecg = r.integers(0, 3, n)
    hr = r.normal(145, 20, n).clip(70, 210)
    angina = r.integers(0, 2, n)
    oldpeak = r.normal(1, .85, n).clip(-1, 5)
    slope = r.integers(1, 4, n)
    z = (.035*(age-55) + .6*(cp-2.5) + .6*(slope-2)
         + .75*angina + .4*oldpeak - .02*(hr-145) - .55)
    y = r.binomial(1, 1/(1+np.exp(-z)))
    return validate(pd.DataFrame(dict(zip([*FEATURES, TARGET],
        [age, sex, cp, bp, chol, sugar, ecg, hr, angina, oldpeak, slope, y]))))

def deduplicate(df):
    """Disallow contradictory identical predictor vectors; remove exact repeats."""
    conflict = df.groupby(list(FEATURES), dropna=False)[TARGET].nunique()
    if (conflict > 1).any():
        raise ValueError("Identical predictor vectors have conflicting labels; adjudicate source")
    return df.drop_duplicates(subset=list(FEATURES)).reset_index(drop=True)

@dataclass
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    scaler: StandardScaler

    def xy(self, partition):
        if partition not in ("train", "val", "test"):
            raise ValueError("Invalid partition")
        frame = getattr(self, partition)
        x = frame.loc[:, FEATURES].to_numpy(dtype=np.float32, copy=True)
        x[:, CONT] = self.scaler.transform(x[:, CONT])
        return x, frame[TARGET].to_numpy(np.int64)

def split_data(df, seed=42):
    """Companion assumption: stratified 70/15/15, fit scaler on train only."""
    df = deduplicate(validate(df))
    tr, other = train_test_split(df, test_size=.30, stratify=df[TARGET],
                                 random_state=seed)
    va, te = train_test_split(other, test_size=.50, stratify=other[TARGET],
                               random_state=seed)
    for f in (tr, va, te):
        if set(f[TARGET]) != {0,1}:
            raise ValueError("Every split must contain both classes")
    scaler = StandardScaler().fit(tr.loc[:, FEATURES].to_numpy()[:, CONT])
    return Split(tr, va, te, scaler)

def mixed_smote(x, y, seed=42):
    """Optional train-only SMOTE-style interpolation with legal discrete codes.
    No claim of exact manuscript SMOTE. Neighbor distance uses scaled continuous
    values and mismatch counts for categorical variables.
    """
    x, y = np.asarray(x), np.asarray(y)
    counts = np.bincount(y, minlength=2)
    if not counts.min():
        raise ValueError("Both classes needed")
    rare = int(counts.argmin())
    needed = int(counts.max() - counts.min())
    if needed == 0:
        return x.copy(), y.copy()
    a = x[y == rare]
    if len(a) < 2:
        raise ValueError("At least two minority samples needed")
    r = np.random.default_rng(seed)
    generated = []
    for _ in range(needed):
        i = r.integers(len(a))
        d = ((a[:, CONT] - a[i, CONT]) ** 2).sum(axis=1)
        for k in CATS:
            d += a[:, k] != a[i, k]
        d[i] = np.inf
        nearest = np.argsort(d)[:min(5, len(a)-1)]
        j = r.choice(nearest)
        row = a[i].copy()
        row[list(CONT)] += r.random() * (a[j, CONT] - a[i, CONT])
        for k in CATS:
            row[k] = a[r.choice([i,j]),k]
        generated.append(row)
    return np.vstack([x, generated]), np.concatenate([y, np.full(needed,rare)])
