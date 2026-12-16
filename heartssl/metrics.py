"""Binary discrimination, calibration, validation-only threshold, bootstrap CI."""
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, brier_score_loss, matthews_corrcoef,
    confusion_matrix)

def check(y, p):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if y.ndim != 1 or p.shape != y.shape or len(y) == 0:
        raise ValueError("Expected aligned nonempty vectors")
    if not np.isin(y, [0,1]).all() or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError("Require binary labels and finite probabilities in [0,1]")
    return y, p

def evaluate(y, p, threshold=.5):
    y,p = check(y,p)
    if not 0 <= threshold <= 1 or len(np.unique(y)) != 2:
        raise ValueError("Threshold outside [0,1] or missing outcome class")
    pred = p >= threshold
    tn,fp,fn,tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
    idx = np.minimum((p*10).astype(int),9)
    ece = sum((idx==i).mean()*abs(p[idx==i].mean()-y[idx==i].mean())
              for i in range(10) if (idx==i).any())
    return dict(accuracy=float(accuracy_score(y,pred)),
        precision=float(precision_score(y,pred,zero_division=0)),
        recall=float(recall_score(y,pred,zero_division=0)),
        f1=float(f1_score(y,pred,zero_division=0)),
        specificity=float(tn/(tn+fp)), mcc=float(matthews_corrcoef(y,pred)),
        roc_auc=float(roc_auc_score(y,p)), average_precision=float(average_precision_score(y,p)),
        brier=float(brier_score_loss(y,p)), ece=float(ece), threshold=float(threshold),
        tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))

def select_threshold(y,p):
    """Optimize F1 on validation only; tie-break nearest 0.5 then smaller."""
    y,p = check(y,p)
    return float(max([i/100 for i in range(5,96)],
        key=lambda t:(f1_score(y,p>=t,zero_division=0),-abs(t-.5),-t)))

def bootstrap(y,p,threshold=.5,n=300,seed=42):
    y,p = check(y,p)
    if n < 2 or len(np.unique(y)) != 2:
        raise ValueError("At least two draws and both classes required")
    r = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == c) for c in (0,1)]
    vals = []
    for _ in range(n):
        ids = np.concatenate([r.choice(g,len(g),replace=True) for g in groups])
        m = evaluate(y[ids],p[ids],threshold)
        vals.append([m[k] for k in ("accuracy","f1","roc_auc","brier")])
    bounds = np.quantile(vals,[.025,.975],axis=0).T
    return {k:[float(x) for x in b] for k,b in zip(("accuracy","f1","roc_auc","brier"),bounds)}
