"""Descriptive analysis; all inferential discovery uses the training subset."""
import pandas as pd
from scipy.stats import chi2_contingency, ttest_ind
from .data import FEATURES, CONT, CATS, TARGET

def statistics(df):
    rows=[]
    y=df[TARGET]==1
    for i in CONT:
        name=FEATURES[i]
        a,b=df.loc[~y,name],df.loc[y,name]
        t,p=ttest_ind(a,b,equal_var=False)
        rows.append(dict(feature=name,test="Welch t",statistic=t,p_value=p,
                         mean_0=a.mean(),mean_1=b.mean()))
    for i in CATS:
        name=FEATURES[i]
        table=pd.crosstab(df[name],df[TARGET])
        stat,p,_,expected=chi2_contingency(table,correction=False)
        rows.append(dict(feature=name,test="Pearson chi-square",statistic=stat,p_value=p,
                         min_expected=expected.min()))
    out=pd.DataFrame(rows)
    out["p_bonferroni"]=(out.p_value*len(out)).clip(upper=1)
    return out

def subgroups(df):
    age=pd.cut(df.age,[0,40,50,60,70,120],right=False)
    rows=[]
    for name,group in [("age_band",age),("sex",df.sex)]:
        for key,s in df.groupby(group,observed=True):
            rows.append(dict(group=name,category=str(key),n=len(s),positive=int(s.target.sum()),
                             prevalence=s.target.mean()))
    return pd.DataFrame(rows)
