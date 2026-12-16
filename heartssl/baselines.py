from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

def train_models(x,y,seed=42):
    models = {
        "random_forest": RandomForestClassifier(n_estimators=200,random_state=seed,n_jobs=1),
        "svm_rbf": SVC(kernel="rbf",probability=True,random_state=seed),
        "logistic_regression": LogisticRegression(max_iter=2000,random_state=seed),
    }
    return {name:model.fit(x,y) for name,model in models.items()}
