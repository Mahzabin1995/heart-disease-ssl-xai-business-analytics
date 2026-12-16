import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,precision_recall_curve

def curves(y,predictions,out):
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for name,p in predictions.items():
        fpr,tpr,_=roc_curve(y,p)
        pr,re,_=precision_recall_curve(y,p)
        axs[0].plot(fpr,tpr,label=name); axs[1].plot(re,pr,label=name)
    axs[0].plot([0,1],[0,1],"--",color="grey")
    for ax,x,ylabel in zip(axs,["False positive rate","Recall"],["True positive rate","Precision"]):
        ax.set(xlabel=x,ylabel=ylabel); ax.legend(fontsize=7); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(out,dpi=160); plt.close(fig)

def training(history,out):
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    p=history["pretrain"]; f=history["finetune"]
    if p: axs[0].plot([a["epoch"] for a in p],[a["loss"] for a in p])
    axs[0].set(title="Contrastive pretraining",xlabel="Epoch",ylabel="NT-Xent")
    for key in ["train_loss","val_ce"]:
        axs[1].plot([a["epoch"] for a in f],[a[key] for a in f],label=key)
    axs[1].legend(); axs[1].set(title="Fine-tuning",xlabel="Epoch",ylabel="Loss")
    fig.tight_layout(); fig.savefig(out,dpi=160); plt.close(fig)

def business_dashboard(bands,policies,out):
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    axs[0].bar(bands.band.astype(str),bands.prevalence,color="#267d99")
    axs[0].set(title="Held-out observed prevalence by score band",ylabel="Observed fraction",ylim=(0,1))
    axs[0].tick_params(axis="x",rotation=20)
    xs=range(len(policies))
    axs[1].bar([i-.18 for i in xs],policies.cost,.36,label="Assumed cost")
    axs[1].bar([i+.18 for i in xs],policies.gross_benefit,.36,label="Assumed gross benefit")
    axs[1].set(xticks=list(xs),xticklabels=policies.policy,title="Illustrative screening economics",ylabel="Scenario USD")
    axs[1].legend()
    fig.tight_layout(); fig.savefig(out,dpi=160); plt.close(fig)

def explanation_plots(importance,local,out):
    from .data import FEATURES
    fig,axs=plt.subplots(1,2,figsize=(12,5))
    imp=importance.sort_values("mean_abs_shap")
    axs[0].barh(imp.feature,imp.mean_abs_shap,color="#267d99")
    axs[0].set(title="Global mean absolute SHAP",xlabel="Probability contribution magnitude")
    a=local.iloc[0][list(FEATURES)].astype(float).sort_values()
    axs[1].barh(a.index,a.values,color=["#3567a5" if v<0 else "#c65743" for v in a])
    axs[1].set(title="Local SHAP: first explained row",xlabel="Signed probability contribution")
    fig.tight_layout(); fig.savefig(out,dpi=160); plt.close(fig)
