"""Illustrative decision economics, not clinical guidance or market forecasts."""
import numpy as np
import pandas as pd
from .metrics import check

def risk_groups(y,p):
    y,p = check(y,p)
    # Companion-only cutoffs; not medically validated.
    bands = pd.cut(p,[-.001,.25,.50,.75,1],labels=["low","moderate","high","very_high"],
                   include_lowest=True,right=True)
    return pd.DataFrame({"band":bands,"target":y,"score":p}).groupby(
        "band", observed=False).agg(n=("target","size"),cases=("target","sum"),
        prevalence=("target","mean"),mean_score=("score","mean")).reset_index()

def compare_policies(y,p,threshold=.5,screen_cost=100,benefit_per_detected_case=500,
                     followup_cost=50,screen_sensitivity=.9):
    y,p = check(y,p)
    numbers = [threshold,screen_cost,benefit_per_detected_case,followup_cost,screen_sensitivity]
    if not np.isfinite(numbers).all() or not 0<=threshold<=1 or not 0<=screen_sensitivity<=1 or min(numbers[1:4])<0:
        raise ValueError("Invalid scenario parameters")
    rows=[]
    for name,mask in (("universal",np.ones(len(y),dtype=bool)),("targeted",p>=threshold)):
        screened=int(mask.sum())
        positive=int(y[mask].sum())
        expected_detected=positive*screen_sensitivity
        cost=screened*screen_cost+expected_detected*followup_cost
        gross=expected_detected*benefit_per_detected_case
        net=gross-cost
        rows.append(dict(policy=name,screened=screened,eligible_cases=int(y.sum()),
            expected_detected=expected_detected,expected_missed=float(y.sum()-expected_detected),
            cost=cost,gross_benefit=gross,net_benefit=net,roi_pct=100*net/cost if cost else None))
    return pd.DataFrame(rows)

def sensitivity(y,p,threshold):
    return pd.concat([compare_policies(y,p,threshold,c,b).assign(screen_cost=c,case_benefit=b)
        for c in (50,100,200) for b in (250,500,1000)],ignore_index=True)

def market_scenario(population, eligible_fraction, uptake, annual_price):
    vals=[population,eligible_fraction,uptake,annual_price]
    if not np.isfinite(vals).all() or population<0 or annual_price<0 or not 0<=eligible_fraction<=1 or not 0<=uptake<=1:
        raise ValueError("Invalid hypothetical market assumptions")
    return float(population*eligible_fraction*uptake*annual_price)
