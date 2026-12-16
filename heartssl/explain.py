"""Kernel SHAP from a train-only background, no network access."""
import numpy as np
import pandas as pd
from .data import FEATURES

def kernel_shap(predict_positive, train, test, seed=42, background_size=16,
                explain_size=12, nsamples=256):
    import shap
    if min(background_size,explain_size,nsamples)<1 or min(len(train),len(test))<1:
        raise ValueError("Nonempty samples required")
    rng=np.random.default_rng(seed)
    background=train[rng.choice(len(train),min(len(train),background_size),replace=False)]
    sample=test[rng.choice(len(test),min(len(test),explain_size),replace=False)]
    np.random.seed(seed)
    explainer=shap.KernelExplainer(predict_positive,background,feature_names=list(FEATURES))
    vals=np.asarray(explainer.shap_values(sample,nsamples=nsamples,l1_reg=0))
    if vals.shape != sample.shape:
        raise ValueError(f"Unexpected SHAP output shape: {vals.shape}")
    base=float(np.asarray(explainer.expected_value).reshape(-1)[0])
    importance=pd.DataFrame({"feature":FEATURES,"mean_abs_shap":np.abs(vals).mean(axis=0)})
    importance=importance.sort_values("mean_abs_shap",ascending=False)
    local=pd.DataFrame(vals,columns=FEATURES)
    local["base_probability"]=base
    local["prediction"]=predict_positive(sample)
    local["additivity_error"]=local.prediction-base-vals.sum(axis=1)
    return importance,local
