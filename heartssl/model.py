"""Two explicitly distinguished encoders: section 3.5 and enhanced variant."""
import torch
from torch import nn
from torch.nn import functional as F

def block(a,b,drop=0):
    return nn.Sequential(nn.Linear(a,b),nn.BatchNorm1d(b),nn.ReLU(),nn.Dropout(drop))

class Encoder(nn.Module):
    """Section 3.5: 11→256→128→128→64→64."""
    def __init__(self, variant="dense"):
        super().__init__()
        if variant not in ("dense","enhanced"):
            raise ValueError("Unknown model variant")
        self.variant=variant
        self.first=block(11,256,.3)
        self.second=block(256,128,.3)
        self.third=block(128,128)
        self.fourth=block(128,64,.25)
        self.last=nn.Linear(64,64)
        # Added design choices, not specified in Section 3.5.
        self.se=nn.Sequential(nn.Linear(128,16),nn.ReLU(),nn.Linear(16,128),nn.Sigmoid()) if variant=="enhanced" else None

    def forward(self,x):
        x=self.second(self.first(x))
        h=self.third(x)
        if self.se is not None:
            h=x+h*self.se(h)
        return self.last(self.fourth(h))

class SimCLR(nn.Module):
    def __init__(self,variant="dense"):
        super().__init__()
        self.encoder=Encoder(variant)
        self.projector=nn.Sequential(nn.Linear(64,64),nn.ReLU(),nn.Linear(64,64))

    def forward(self,x):
        return self.projector(self.encoder(x))

class Classifier(nn.Module):
    def __init__(self,encoder):
        super().__init__()
        self.encoder=encoder
        # Eight latent tokens of width eight: nontrivial attention along tokens.
        # Tokenization, 2 heads, and LayerNorm are companion design choices.
        self.attn=nn.MultiheadAttention(8,2,batch_first=True,dropout=.2) if encoder.variant=="enhanced" else None
        self.norm=nn.LayerNorm(8) if self.attn is not None else None
        self.head=nn.Sequential(nn.Linear(64,32),nn.ReLU(),nn.Dropout(.3),nn.Linear(32,2))

    def forward(self,x):
        z=self.encoder(x)
        if self.attn is not None:
            tokens=z.reshape(-1,8,8)
            a,_=self.attn(tokens,tokens,tokens,need_weights=False)
            z=self.norm(tokens+a).flatten(1)
        return self.head(z)  # raw logits; softmax only for prediction

def nt_xent(z1,z2,temperature=.2):
    if z1.shape!=z2.shape or z1.ndim!=2 or len(z1)<2 or temperature<=0:
        raise ValueError("Need aligned embeddings, batch >=2 and positive temperature")
    z=F.normalize(torch.cat([z1,z2]),dim=1)
    sim=z@z.T/temperature
    n=len(z1)
    sim=sim.masked_fill(torch.eye(2*n,device=z.device,dtype=torch.bool),float("-inf"))
    target=(torch.arange(2*n,device=z.device)+n)%(2*n)
    return F.cross_entropy(sim,target)

def focal_loss(logits,labels,alpha=.25,gamma=2.):
    ce=F.cross_entropy(logits,labels,reduction="none")
    pt=torch.exp(-ce)
    a=torch.where(labels==1,alpha,1-alpha)
    return (a*(1-pt)**gamma*ce).mean()

def augment(x,noise=.15,scale=.15,drop=.10):
    """Two independent views; perturb only scaled continuous values.
    Discrete feature codes are not interpolated or shuffled between patients.
    """
    from .data import CONT
    out=x.clone()
    c=out[:,list(CONT)]
    c=c*(1+(torch.rand_like(c)*2-1)*scale)+torch.randn_like(c)*noise
    c=c.masked_fill(torch.rand_like(c)<drop,0.)
    out[:,list(CONT)]=c
    return out
