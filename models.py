import time
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve)


DISTANCES = {'euclidean': 'Euclidean', 'manhattan': 'Manhattan', 'minkowski': 'Minkowski'}


def distance(delta, metric='euclidean', p=3.0):
    delta = np.abs(np.asarray(delta, dtype=float))
    if metric == 'euclidean' or (metric == 'minkowski' and p == 2):
        return np.sqrt(np.sum(delta**2, axis=-1))
    if metric == 'manhattan' or (metric == 'minkowski' and p == 1):
        return np.sum(delta, axis=-1)
    if metric == 'minkowski' and np.isfinite(p) and p >= 1:
        return np.sum(delta**p, axis=-1)**(1/p)
    raise ValueError('Metrik jarak atau nilai p tidak valid.')


class LVQ21(ClassifierMixin, BaseEstimator):
    def __init__(self, prototypes_per_class=5, epochs=30, learning_rate=0.05,
                 random_state=42, metric='euclidean', p=3.0, window=0.2):
        self.prototypes_per_class = prototypes_per_class
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.metric = metric
        self.p = p
        self.window = window

    def _step(self, x, label, alpha):
        delta = x - self.prototypes_
        distances = distance(delta, self.metric, self.p)
        winner, runner_up = np.argsort(distances, kind='stable')[:2]
        d1, d2 = distances[[winner, runner_up]]
        c1, c2 = self.prototype_labels_[[winner, runner_up]]
        if not np.isfinite(distances).all():
            raise ValueError('Jarak LVQ tidak valid. Kurangi learning rate.')
        if d1 + d2 == 0:
            return 'zero', winner, runner_up, d1, d2, np.nan
        relative = abs(d1-d2)/(d1+d2)
        if c1 == c2 or label not in (c1, c2):
            return 'class', winner, runner_up, d1, d2, relative
        if relative >= self.window - 1e-12:
            return 'window', winner, runner_up, d1, d2, relative
        for j in (winner, runner_up):
            direction = 1 if self.prototype_labels_[j] == label else -1
            self.prototypes_[j] += direction * alpha * delta[j]
        return 'updated', winner, runner_up, d1, d2, relative

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or not np.isfinite(X).all():
            raise ValueError('Input LVQ2.1 tidak valid.')
        if (self.epochs < 1 or not 0 < self.learning_rate <= 1 or self.prototypes_per_class < 1
                or not 0 < self.window < 1 or self.metric not in DISTANCES
                or not np.isfinite(self.p) or self.p < 1):
            raise ValueError('Parameter LVQ2.1 tidak valid.')
        self.classes_ = np.unique(y)
        if not np.array_equal(self.classes_, [0, 1]):
            raise ValueError('LVQ2.1 ini untuk label 0 dan 1.')
        rng = np.random.default_rng(self.random_state)
        indices, labels = [], []
        for label in self.classes_:
            group = np.flatnonzero(y == label)
            k = min(self.prototypes_per_class, len(group))
            indices.extend(rng.choice(group, k, replace=False))
            labels.extend([label]*k)
        self.prototypes_ = X[indices].copy()
        self.initial_prototypes_ = self.prototypes_.copy()
        self.prototype_labels_ = np.asarray(labels)
        self.n_features_in_ = X.shape[1]
        self.history_ = []
        self.trace_ = None
        for epoch in range(self.epochs):
            alpha = self.learning_rate*(1-0.95*epoch/max(1, self.epochs-1))
            counts = dict(updated=0, zero=0, window=0, **{'class': 0})
            for i in rng.permutation(len(X)):
                before = self.prototypes_.copy() if self.trace_ is None else None
                status, w, r, d1, d2, relative = self._step(X[i], y[i], alpha)
                counts[status] += 1
                if status == 'updated' and self.trace_ is None:
                    self.trace_ = {'epoch': epoch+1, 'sample': int(i), 'label': int(y[i]),
                                   'winner': int(w), 'runner_up': int(r), 'd1': float(d1),
                                   'd2': float(d2), 'relative': float(relative), 'alpha': alpha,
                                   'x': X[i].copy(), 'before': before[[w,r]],
                                   'after': self.prototypes_[[w,r]].copy(),
                                   'classes': self.prototype_labels_[[w,r]].copy()}
            if not np.isfinite(self.prototypes_).all():
                raise ValueError('LVQ2.1 tidak stabil. Kurangi learning rate.')
            self.history_.append({'epoch': epoch+1, 'learning_rate': alpha,
                                  'train_accuracy': float(np.mean(self.predict(X)==y)),
                                  'updated_pairs': counts['updated'],
                                  'skip_class': counts['class'], 'skip_window': counts['window'],
                                  'skip_zero': counts['zero']})
        return self

    def _dist(self, X):
        X = np.asarray(X, dtype=float)
        return distance(X[:, None, :] - self.prototypes_[None, :, :], self.metric, self.p)

    def predict(self, X):
        return self.prototype_labels_[np.argmin(self._dist(X), axis=1)]

    def decision_function(self, X):
        d = self._dist(X)
        d0 = d[:, self.prototype_labels_ == 0].min(axis=1)
        d1 = d[:, self.prototype_labels_ == 1].min(axis=1)
        return d0-d1


def train_models(X, y, C=1.0, gamma='scale', kernel='rbf', prototypes=5, epochs=30,
                 lr=0.05, seed=42, test_size=0.3, metric='euclidean', p=3.0, window=0.2):
    idx = np.arange(len(X))
    train, test = train_test_split(idx, test_size=test_size, random_state=seed, stratify=y)
    xtr, xte = X.iloc[train], X.iloc[test]
    ytr, yte = y.iloc[train], y.iloc[test]
    models = {
        'SVM': make_pipeline(StandardScaler(), SVC(C=C, kernel=kernel, gamma=gamma, probability=True, random_state=seed)),
        'LVQ2.1': make_pipeline(StandardScaler(), LVQ21(prototypes, epochs, lr, seed, metric, p, window))
    }
    rows, cm, curves, predictions = [], {}, {}, {}
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(xtr, ytr)
        fit_s = time.perf_counter()-start
        start = time.perf_counter()
        pred = model.predict(xte)
        pred_ms = (time.perf_counter()-start)*1000
        scores = model.predict_proba(xte)[:,1] if name == 'SVM' else model.decision_function(xte)
        rows.append({'Model': name, 'Accuracy': accuracy_score(yte,pred),
                     'Precision': precision_score(yte,pred,zero_division=0),
                     'Recall': recall_score(yte,pred,zero_division=0),
                     'F1': f1_score(yte,pred,zero_division=0),
                     'ROC-AUC': roc_auc_score(yte,scores), 'Train (s)': fit_s, 'Predict (ms)': pred_ms})
        cm[name] = confusion_matrix(yte,pred,labels=[0,1])
        fpr,tpr,_ = roc_curve(yte,scores)
        curves[name] = (fpr,tpr)
        predictions[name] = (pred,scores)
    lvq = models['LVQ2.1'].named_steps['lvq21']
    return {'models': models, 'metrics': pd.DataFrame(rows), 'cm': cm, 'curves': curves,
            'predictions': predictions, 'train': train, 'test': test,
            'history': pd.DataFrame(lvq.history_), 'trace': lvq.trace_,
            'config': {'kernel':kernel,'C':C,'gamma':gamma,'distance':metric,'p':p,'window':window,
                       'prototypes':prototypes,'epochs':epochs,'learning_rate':lr,'seed':seed,'test_size':test_size}}
