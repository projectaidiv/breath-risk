"""تحميل الموديل والتصنيف. لو الموديل مش شغال الموقع يكمل بالقواعد بدل ما يقع."""
import json
from pathlib import Path

import streamlit as st

import clinical as L

BASE = Path(__file__).parent
MODEL_PATH = BASE / "model" / "copd_model.joblib"
META_PATH = BASE / "model" / "meta.json"
RESULTS_DIR = BASE / "training" / "results"


@st.cache_resource(show_spinner=False)
def load_model():
    """يرجع الموديل أو None لو فيه أي مشكلة (ملف ناقص / اختلاف إصدار المكتبة)."""
    try:
        import joblib
        return joblib.load(MODEL_PATH)
    except Exception:
        return None


def classify(age, condition, rr, spo2, hr, cough, wheeze):
    """يرجع (التصنيف، قاموس الاحتمالات، المصدر: model أو rules)."""
    model = load_model()
    if model is not None:
        try:
            x = [L.features(age, condition, rr, spo2, hr, cough, wheeze)]
            p = model.predict_proba(x)[0]
            probs = {c: float(v) for c, v in zip(model.classes_, p)}
            probs = {k: probs.get(k, 0.0) for k in L.LABELS}
            return max(probs, key=probs.get), probs, "model"
        except Exception:
            pass
    label = L.rule_label(L.risk_score(age, condition, rr, spo2, hr, cough, wheeze))
    return label, {k: (1.0 if k == label else 0.0) for k in L.LABELS}, "rules"


def model_info() -> dict:
    try:
        return json.loads(META_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}
