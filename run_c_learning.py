"""Learning curves: classical and quantum models trained on identical stratified
sub-samples of the development cohort and evaluated on the identical full
external cohort (Hungarian, n=294)."""
import json, time, warnings
warnings.filterwarnings('ignore')
from common import *
from quantum import VQC, QSVM
from xgboost import XGBClassifier
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

cl, hu = load('cleveland'), load('hungarian')
X, y = xy(cl); Xe, ye = xy(hu)
SPECS = {'VQC-DR': dict(L=2, lr=0.08), 'VQC-3L': dict(L=3, lr=0.06),
         'VQC-TE': dict(L=2, trainable_enc=True, lr=0.06)}
SIZES = [30, 60, 120, 240, 303]; REPS = 5
R = {}
for n in SIZES:
    for r in range(REPS if n < 303 else 1):
        if n < 303:
            idx, _ = train_test_split(np.arange(len(y)), train_size=n, stratify=y, random_state=100 + r)
        else:
            idx = np.arange(len(y))
        Xs, ys = X[idx], y[idx]
        for name, clf in classical_models().items():
            try:
                pe = make_pipe(clone(clf)).fit(Xs, ys).predict_proba(Xe)[:, 1]
                R.setdefault(name, {}).setdefault(str(n), []).append(float(roc_auc_score(ye, pe)))
            except Exception as e:
                print('fail', name, n, e)
        prep = quantum_prep(4).fit(Xs); A, Ae = prep.transform(Xs), prep.transform(Xe)
        pe = LogisticRegression(C=1, max_iter=1000, random_state=SEED).fit(A, ys).predict_proba(Ae)[:, 1]
        R.setdefault('LR-PCA4', {}).setdefault(str(n), []).append(float(roc_auc_score(ye, pe)))
        # added at the second revision (reviewer 1): matched-input XGBoost and the QSVM on the same sub-samples
        pe = XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, eval_metric='logloss',
                           random_state=SEED, verbosity=0, n_jobs=1).fit(A, ys).predict_proba(Ae)[:, 1]
        R.setdefault('XGBoost-PCA4', {}).setdefault(str(n), []).append(float(roc_auc_score(ye, pe)))
        q = QSVM().fit(A, ys); pe = q.predict_proba(Ae)
        R.setdefault('QSVM', {}).setdefault(str(n), []).append(float(roc_auc_score(ye, pe)))
        R.setdefault('QSVM_audit', {}).setdefault(str(n), []).append(dict(kta=q.kta_, n_neg_eig=q.n_neg_eig_))
        for name, sp in SPECS.items():
            m = VQC(**sp).fit(A, ys); pe = m.predict_proba(Ae)
            R.setdefault(name, {}).setdefault(str(n), []).append(float(roc_auc_score(ye, pe)))
            R.setdefault(name + '_time', {}).setdefault(str(n), []).append(m.train_time_)
        print(n, r, {k: round(v[str(n)][-1], 3) for k, v in R.items() if not k.endswith(('_time', '_audit'))}, flush=True)
json.dump(R, open('res_c.json', 'w'), indent=1)
