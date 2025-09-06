from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

def train_logreg(X_train, y_train):
    clf = LogisticRegression(max_iter=200)
    clf.fit(X_train, y_train)
    return clf

def train_rf(X_train, y_train):
    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)
    return rf

def evaluate_model(model, X, y):
    proba = model.predict_proba(X)[:,1] if hasattr(model, 'predict_proba') else model.decision_function(X)
    pred = (proba >= 0.5).astype(int)
    acc = accuracy_score(y, pred)
    try:
        auc = roc_auc_score(y, proba)
    except ValueError:
        auc = float('nan')
    return acc, auc
