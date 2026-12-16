"""Local PyTorch training; no implicit downloads, endpoints, or online logging."""
from dataclasses import dataclass
import copy
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from .model import SimCLR,Classifier,nt_xent,focal_loss,augment
from .data import mixed_smote

@dataclass(frozen=True)
class TrainConfig:
    seed:int=42
    pre_epochs:int=180
    fin_epochs:int=250
    pre_batch:int=128
    fin_batch:int=64
    pre_lr:float=.003
    fin_lr:float=.001
    max_lr:float=.003
    patience:int=40
    variant:str="dense"
    use_ssl:bool=True
    use_smote:bool=False
    weighted_sampler:bool=True
    loss:str="focal"
    device:str="cpu"

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True,warn_only=True)

def predict(model,x,device="cpu"):
    model.eval()
    chunks=[]
    with torch.no_grad():
        for start in range(0,len(x),256):
            t=torch.as_tensor(x[start:start+256],dtype=torch.float32,device=device)
            chunks.append(model(t).softmax(dim=1)[:,1].cpu().numpy())
    return np.concatenate(chunks)

def train(x,y,xv,yv,cfg):
    if min(cfg.pre_epochs,cfg.fin_epochs,cfg.patience)<1 or min(cfg.pre_batch,cfg.fin_batch)<2:
        raise ValueError("Invalid training settings")
    if cfg.loss not in ("focal","ce"):
        raise ValueError("Unknown loss")
    if len(x)<2 or len(xv)<1 or len(np.unique(y))!=2:
        raise ValueError("Require both training classes and nonempty validation")
    seed_all(cfg.seed)
    device=torch.device(cfg.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    ssl=SimCLR(cfg.variant).to(device)
    history={"pretrain":[],"finetune":[]}
    x_tensor=torch.tensor(x,dtype=torch.float32)
    # Drop incomplete batches to avoid BatchNorm singleton; train split only.
    pre=DataLoader(TensorDataset(x_tensor),batch_size=min(cfg.pre_batch,len(x)),
                   shuffle=True,drop_last=True,generator=torch.Generator().manual_seed(cfg.seed))
    opt=torch.optim.AdamW(ssl.parameters(),lr=cfg.pre_lr,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt,T_0=20,T_mult=2,eta_min=1e-6)
    if cfg.use_ssl:
        for epoch in range(cfg.pre_epochs):
            ssl.train(); values=[]
            for (batch,) in pre:
                batch=batch.to(device)
                opt.zero_grad(set_to_none=True)
                loss=nt_xent(ssl(augment(batch)),ssl(augment(batch)),.2)
                loss.backward(); opt.step()
                values.append(float(loss.detach()))
            sched.step(epoch+1)
            history["pretrain"].append(dict(epoch=epoch+1,loss=float(np.mean(values))))
    model=Classifier(ssl.encoder).to(device)
    # Freeze first layer only if pretrained; freeze BatchNorm running stats too.
    if cfg.use_ssl:
        for p in model.encoder.first.parameters():
            p.requires_grad_(False)
    if cfg.use_smote:
        x,y=mixed_smote(x,y,cfg.seed)
    ds=TensorDataset(torch.tensor(x,dtype=torch.float32),torch.tensor(y,dtype=torch.long))
    sampler=None
    if cfg.weighted_sampler:
        weights=1/np.bincount(y,minlength=2)[y]
        sampler=WeightedRandomSampler(torch.as_tensor(weights,dtype=torch.double),len(y),replacement=True,
                                     generator=torch.Generator().manual_seed(cfg.seed+1))
    loader=DataLoader(ds,batch_size=min(cfg.fin_batch,len(ds)),shuffle=sampler is None,
                      sampler=sampler,drop_last=True,generator=torch.Generator().manual_seed(cfg.seed+2))
    opt=torch.optim.AdamW(filter(lambda p:p.requires_grad, model.parameters()),lr=cfg.fin_lr,weight_decay=1e-4)
    # For very short smoke runs choose safe constant LR instead of tiny OneCycle.
    total=cfg.fin_epochs*len(loader)
    sched=(torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=cfg.max_lr,
             epochs=cfg.fin_epochs,steps_per_epoch=len(loader),pct_start=.3,
             anneal_strategy="cos",div_factor=cfg.max_lr/cfg.fin_lr)
           if total>=10 else None)
    xv_t=torch.tensor(xv,dtype=torch.float32,device=device)
    yv_t=torch.tensor(yv,dtype=torch.long,device=device)
    criterion=focal_loss if cfg.loss=="focal" else nn.functional.cross_entropy
    best=float("inf"); best_state=None; waiting=0
    for epoch in range(cfg.fin_epochs):
        model.train()
        if cfg.use_ssl:
            model.encoder.first.eval()
        values=[]
        for xb,yb in loader:
            opt.zero_grad(set_to_none=True)
            loss=criterion(model(xb.to(device)),yb.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            if sched is not None: sched.step()
            values.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            validation=float(nn.functional.cross_entropy(model(xv_t),yv_t))
        if not np.isfinite(validation):
            raise RuntimeError("Nonfinite validation loss")
        history["finetune"].append(dict(epoch=epoch+1,train_loss=float(np.mean(values)),val_ce=validation))
        if validation<best-1e-6:
            best=validation; best_state=copy.deepcopy(model.state_dict()); waiting=0
        else:
            waiting+=1
            if waiting>=cfg.patience: break
    model.load_state_dict(best_state)
    model.eval()
    return model, history
