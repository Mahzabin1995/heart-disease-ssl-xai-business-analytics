"""Local retrospective scoring from a trusted deep-model run directory."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .data import FEATURES,CONT,validate,normalize_header
from .model import Encoder,Classifier
from .train import predict

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--variant",choices=["dense","enhanced"],required=True)
    p.add_argument("--csv",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args(argv)
    if a.output.exists(): raise FileExistsError(a.output)
    if not (a.run/"complete.json").is_file(): raise ValueError("Incomplete run directory")
    meta=json.loads((a.run/"preprocessing.json").read_text())
    if meta["features"]!=list(FEATURES) or meta["continuous_indices"]!=list(CONT):
        raise ValueError("Incompatible preprocessing metadata")
    df=pd.read_csv(a.csv).rename(columns=normalize_header)
    if "target" not in df: df["target"]=0  # placeholder only for schema validation
    df=validate(df)
    x=df.loc[:,FEATURES].to_numpy(dtype=np.float32,copy=True)
    m,s=np.asarray(meta["mean"]),np.asarray(meta["scale"])
    if m.shape!=(5,) or s.shape!=(5,) or not np.isfinite(m).all() or not np.isfinite(s).all() or (s<=0).any():
        raise ValueError("Invalid scaler state")
    x[:,CONT]=(x[:,CONT]-m)/s
    model=Classifier(Encoder(a.variant))
    model.load_state_dict(torch.load(a.run/f"{a.variant}_weights.pt",map_location="cpu",weights_only=True))
    probabilities=predict(model,x)
    pd.DataFrame({"row":np.arange(len(x)),"research_score":probabilities}).to_csv(a.output,index=False)
if __name__=="__main__": main()
