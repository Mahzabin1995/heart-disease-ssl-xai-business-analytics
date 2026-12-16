"""Explicit CLI, local files only. Never uploads clinical records or checkpoints."""
import argparse
import json
from pathlib import Path
from dataclasses import asdict
import platform
import numpy as np
import pandas as pd
import sklearn
from .data import FEATURES,load_csv,synthetic,split_data,fingerprint
from .baselines import train_models
from .metrics import evaluate,select_threshold,bootstrap
from .eda import statistics,subgroups
from .business import risk_groups,compare_policies,sensitivity,market_scenario
from .plots import curves,training,business_dashboard,explanation_plots

def dump(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv",type=Path)
    source.add_argument("--synthetic",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--model",choices=["baselines","dense","enhanced","both"],default="dense")
    p.add_argument("--pre-epochs",type=int,default=180)
    p.add_argument("--fin-epochs",type=int,default=250)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--no-ssl",action="store_true")
    p.add_argument("--smote",action="store_true")
    p.add_argument("--no-weighted-sampler",action="store_true")
    p.add_argument("--loss",choices=["focal","ce"],default="focal")
    p.add_argument("--shap",action="store_true")
    p.add_argument("--bootstrap",type=int,default=100)
    args=p.parse_args(argv)
    df=synthetic(seed=args.seed) if args.synthetic else load_csv(args.csv)
    split=split_data(df,args.seed)
    x,y=split.xy("train"); xv,yv=split.xy("val"); xt,yt=split.xy("test")
    args.output.mkdir(parents=True,exist_ok=False)
    out=args.output
    dump(out/"manifest.json",dict(dataset="SYNTHETIC software test" if args.synthetic else "local user-provided CSV",
        sha256=None if args.synthetic else fingerprint(args.csv),
        raw_rows=len(df),retained_rows=len(y)+len(yv)+len(yt),
        split_counts={k:{"n":len(t),"positive":int(t.sum())} for k,t in
                      [("train",y),("validation",yv),("test",yt)]},seed=args.seed,
        python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
        sklearn=sklearn.__version__,requested_model=args.model,
        note="Independent companion run; no paper result reproduction claim."))
    dump(out/"preprocessing.json",{"features":list(FEATURES),"continuous_indices":[0,3,4,7,9],
        "mean":split.scaler.mean_.tolist(),"scale":split.scaler.scale_.tolist()})
    statistics(split.train).to_csv(out/"train_statistics.csv",index=False)
    subgroups(split.train).to_csv(out/"train_subgroups.csv",index=False)
    predictors={name:(lambda a,m=model:m.predict_proba(a)[:,1])
                for name,model in train_models(x,y,args.seed).items()}
    if args.model!="baselines":
        import torch
        from .train import TrainConfig,train,predict
        for variant in (["dense","enhanced"] if args.model=="both" else [args.model]):
            cfg=TrainConfig(seed=args.seed,pre_epochs=args.pre_epochs,fin_epochs=args.fin_epochs,
                            variant=variant,device=args.device,use_ssl=not args.no_ssl,
                            use_smote=args.smote,weighted_sampler=not args.no_weighted_sampler,loss=args.loss)
            model,history=train(x,y,xv,yv,cfg)
            dump(out/f"{variant}_config.json",{**asdict(cfg),"torch":torch.__version__})
            dump(out/f"{variant}_history.json",history)
            training(history,out/f"{variant}_training.png")
            torch.save(model.state_dict(),out/f"{variant}_weights.pt")
            predictors[variant]=lambda a,m=model:predict(m,a,args.device)
    rows=[]; test_p={}; thresholds={}
    for name,fn in predictors.items():
        threshold=select_threshold(yv,fn(xv))
        prob=fn(xt); test_p[name]=prob; thresholds[name]=threshold
        rows.append({"model":name,"evaluation":"validation-selected threshold",**evaluate(yt,prob,threshold)})
        rows.append({"model":name,"evaluation":"fixed 0.5",**evaluate(yt,prob)})
        dump(out/f"{name}_ci.json",bootstrap(yt,prob,threshold,args.bootstrap,args.seed))
    pd.DataFrame(rows).to_csv(out/"metrics.csv",index=False)
    curves(yt,test_p,out/"roc_pr.png")
    # Prespecified primary model, never pick a model based on test metrics.
    primary={"baselines":"logistic_regression","both":"dense"}.get(args.model,args.model)
    prob=test_p[primary]; threshold=thresholds[primary]
    bands=risk_groups(yt,prob)
    policies=compare_policies(yt,prob,threshold)
    bands.to_csv(out/"risk_bands.csv",index=False)
    policies.to_csv(out/"screening_scenario.csv",index=False)
    business_dashboard(bands,policies,out/"business_dashboard.png")
    sensitivity(yt,prob,threshold).to_csv(out/"economic_sensitivity.csv",index=False)
    dump(out/"market_scenario.json",{"hypothetical_population":100000,
        "eligible_fraction":.25,"uptake":.2,"annual_price_usd":50,
        "illustrative_value_usd":market_scenario(100000,.25,.2,50),
        "not_a_market_forecast":True})
    if args.shap:
        from .explain import kernel_shap
        imp,local=kernel_shap(predictors[primary],x,xt,seed=args.seed)
        imp.to_csv(out/"shap_global.csv",index=False)
        local.to_csv(out/"shap_local.csv",index=False)
        explanation_plots(imp,local,out/"shap_explanations.png")
    dump(out/"complete.json",{"primary":primary,"status":"completed","shap":args.shap})
    print(f"Completed local run: {out}")

if __name__=="__main__":
    main()
