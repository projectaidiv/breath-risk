"""تدريب الموديل. شغّله من فولدر المشروع:   python training/train.py
(أو في Colab بعد رفع config.py و clinical.py ثم نزّل فولدر model/ وارفعه على GitHub)

الفكرة: مفيش بيانات مرضى حقيقية، فبنولّد حالات اصطناعية. لكن التصنيف (label) مش قاعدة حادة:
بنحسب نقاط الخطورة ونضيف عليها ضوضاء بتمثّل عوامل غير مقاسة (التزام بالعلاج، تاريخ نوبات سابقة...)،
فالحالات الحدّية بتتداخل زي الواقع، والدقة بتطلع واقعية مش 99%.
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import sklearn
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix, f1_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import clinical as L  # noqa: E402
import config as C  # noqa: E402

rng = np.random.default_rng(C.SEED)

# متوسط وانحراف كل قياس حسب حالة المريض: 0 مستقر، 1 حدّي، 2 متدهور
RR = [(16, 2.5), (21, 4), (27, 5.5)]
SPO2_ASTHMA = [(97, 1.3), (94.5, 2.3), (90, 3.8)]
HR = [(78, 10), (92, 13), (112, 17)]
P_COUGH = [0.25, 0.60, 0.85]
P_WHEEZE = [0.15, 0.50, 0.80]


def make_case():
    profile = int(rng.choice(3, p=[0.45, 0.30, 0.25]))
    copd = bool(rng.random() < 0.5)
    age = rng.normal(67, 9) if copd else rng.normal(40, 17)
    age = int(np.clip(age, *C.AGE_RANGE))
    mu, sd = SPO2_ASTHMA[profile]
    if copd:
        mu -= 5  # مرضى COPD مستواهم الطبيعي أقل (88-92)
    rr = int(np.clip(rng.normal(*RR[profile]), *C.RR_RANGE))
    spo2 = int(np.clip(round(rng.normal(mu, sd)), 60, 100))
    hr = int(np.clip(rng.normal(*HR[profile]), *C.HR_RANGE))
    cough = rng.random() < P_COUGH[profile]
    wheeze = rng.random() < P_WHEEZE[profile]
    cond = "copd" if copd else "asthma"
    return age, cond, rr, spo2, hr, cough, wheeze


def make_data(n):
    X, y, scores = [], [], []
    for _ in range(n):
        case = make_case()
        score = L.risk_score(*case)
        latent = score + rng.normal(0, C.NOISE_SD)  # عوامل غير مقاسة
        y.append(L.rule_label(latent))
        scores.append(score)
        X.append(L.features(*case))
    return np.array(X), np.array(y), np.array(scores)


def metrics(y_true, pred, proba=None, classes=None):
    out = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro")),
        "recall": {k: float(v) for k, v in zip(L.LABELS, recall_score(y_true, pred, labels=L.LABELS, average=None))},
    }
    if proba is not None:
        out["roc_auc_ovr"] = float(roc_auc_score(y_true, proba, multi_class="ovr", average="macro", labels=classes))
    return out


X, y, scores = make_data(C.N_SAMPLES)
idx = np.arange(len(y))
i_tr, i_tmp = train_test_split(idx, test_size=0.3, random_state=C.SEED, stratify=y)
i_val, i_te = train_test_split(i_tmp, test_size=0.5, random_state=C.SEED, stratify=y[i_tmp])
X_tr, y_tr, X_val, y_val, X_te, y_te = X[i_tr], y[i_tr], X[i_val], y[i_val], X[i_te], y[i_te]

# 1) خط أساس بدون تعلم آلي: القواعد فقط (نقاط بدون الضوضاء)
rule_val = np.array([L.rule_label(s) for s in scores[i_val]])
rule_te = np.array([L.rule_label(s) for s in scores[i_te]])

# 2) خط أساس خطي
logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
logreg.fit(X_tr, y_tr)

# 3) Gradient Boosting
gb = GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.08, random_state=C.SEED)
gb.fit(X_tr, y_tr)
cv = cross_val_score(GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.08,
                                                random_state=C.SEED), X_tr, y_tr, cv=5, scoring="f1_macro")

cands = {"logistic_regression": logreg, "gradient_boosting": gb}
val_f1 = {k: f1_score(y_val, m.predict(X_val), average="macro") for k, m in cands.items()}
chosen = max(val_f1, key=val_f1.get)
model = cands[chosen]

rep = {
    "rules_only": {"validation": metrics(y_val, rule_val), "test": metrics(y_te, rule_te)},
}
for k, m in cands.items():
    rep[k] = {
        "validation": metrics(y_val, m.predict(X_val), m.predict_proba(X_val), m.classes_),
        "test": metrics(y_te, m.predict(X_te), m.predict_proba(X_te), m.classes_),
    }

pred = model.predict(X_te)
print(f"chosen model: {chosen}")
for k, v in rep.items():
    print(f"{k:22s} val acc {v['validation']['accuracy']*100:5.1f}%  test acc {v['test']['accuracy']*100:5.1f}%  "
          f"test macro-F1 {v['test']['macro_f1']:.3f}  high-recall {v['test']['recall']['high']*100:5.1f}%")
print(f"5-fold CV macro-F1 (GB, train only): {cv.mean():.3f} +/- {cv.std():.3f}")

res = ROOT / "training" / "results"
res.mkdir(parents=True, exist_ok=True)
fig, ax = plt.subplots(figsize=(4.8, 4.8))
ConfusionMatrixDisplay(confusion_matrix(y_te, pred, labels=L.LABELS), display_labels=L.LABELS).plot(
    ax=ax, cmap="GnBu", colorbar=False)
ax.set_title("Confusion matrix (test set)")
plt.tight_layout(); plt.savefig(res / "confusion_matrix.png", dpi=150); plt.close()

pi = permutation_importance(model, X_val, y_val, n_repeats=10, random_state=C.SEED, scoring="f1_macro")
order = np.argsort(pi.importances_mean)
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.barh([L.FEATURE_NAMES[i] for i in order], pi.importances_mean[order], color="#0B7A75")
ax.set_title("Permutation importance (validation, macro-F1 drop)")
plt.tight_layout(); plt.savefig(res / "feature_importance.png", dpi=150); plt.close()

classes, counts = np.unique(y, return_counts=True)
meta = {
    "chosen_model": chosen,
    "samples": {"total": int(len(y)), "train": int(len(y_tr)), "validation": int(len(y_val)), "test": int(len(y_te))},
    "class_balance": {str(c): int(n) for c, n in zip(classes, counts)},
    "noise_sd": C.NOISE_SD,
    "models": rep,
    "cv_macro_f1": {"mean": float(cv.mean()), "std": float(cv.std())},
    "permutation_importance": {L.FEATURE_NAMES[i]: float(pi.importances_mean[i]) for i in range(len(L.FEATURE_NAMES))},
    "sklearn_version": sklearn.__version__,
    "data": "synthetic, generated from a clinical points score plus noise (educational)",
}
(ROOT / "model").mkdir(exist_ok=True)
joblib.dump(model, ROOT / "model" / "copd_model.joblib", compress=3)
for p in (ROOT / "model" / "meta.json", res / "results.json"):
    p.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
print("saved. scikit-learn", sklearn.__version__, "| class balance:", meta["class_balance"])
