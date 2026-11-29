"""الموقع الرئيسي — شغّله بالأمر:  streamlit run app.py"""
import math
from datetime import datetime
from html import escape

import pandas as pd
import streamlit as st

import clinical as L
import config as C
from ml import RESULTS_DIR, classify, load_model, model_info
from report import COLORS, build_report
from texts import T

st.set_page_config(page_title="Breath Risk", page_icon="🫁", layout="wide")

NAV = ["assess", "log", "method", "about"]
st.session_state.setdefault("log", [])
st.session_state.setdefault("result", None)


def H(s: str) -> str:
    """يشيل المسافات من أول كل سطر عشان Markdown ميفتكرهاش كود."""
    return "".join(line.strip() for line in s.splitlines())


# ---------------- الشريط الجانبي: اللغة والتنقل ----------------
with st.sidebar:
    default = st.query_params.get("lang", "ar")
    choice = st.radio("🌐", ["العربية", "English"], index=1 if default == "en" else 0, horizontal=True,
                      label_visibility="collapsed")
    lang = "ar" if choice == "العربية" else "en"
    t = T[lang]
    rtl = lang == "ar"
    st.markdown(H(f"<div class='brand'><span>🫁</span><b>{escape(C.APP_NAME_AR if rtl else C.APP_NAME_EN)}</b></div>"),
                unsafe_allow_html=True)
    page = st.radio("nav", NAV, format_func=lambda k: t["nav_" + k], label_visibility="collapsed")
    st.caption(t["model_ok"] if load_model() is not None else t["model_fallback"])
    st.caption(t["privacy"])

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;500;600;700&display=swap');
html, body, .stApp, .stMarkdown, button, label, p, h1, h2, h3, h4, input, textarea, [data-testid="stSidebar"]
    { font-family: 'Cairo', 'Segoe UI', sans-serif; }
#MainMenu, footer { visibility: hidden; }
[class*="viewerBadge"], [data-testid="appCreatorAvatar"], [data-testid="appCreatorLink"] { display: none !important; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 4.5rem; max-width: 1150px; direction: __DIR__; text-align: __ALIGN__; }
[data-testid="stSidebar"] { direction: __DIR__; text-align: __ALIGN__; background: #E6EFED; }
input[type=number], input[type=text] { direction: ltr; text-align: __ALIGN__; }
.brand { display:flex; align-items:center; gap:.6rem; font-size:1.05rem; color:#0B7A75; margin:.4rem 0 1rem; }
.brand span { font-size:1.6rem; }
.top h1 { font-size:1.55rem; margin:0; padding:0; color:#14313A; }
.top p { margin:.2rem 0 1rem; color:#5C6F73; }
.sec { font-weight:700; color:#0B7A75; font-size:.95rem; letter-spacing:.02em; margin:1rem 0 .3rem; }
.card { background:#fff; border:1px solid #D3DEDB; border-radius:16px; padding:1.1rem 1.3rem; margin:.5rem 0;
        box-shadow:0 1px 3px rgba(20,49,58,.05); }
.pill { display:inline-block; padding:.25rem 1rem; border-radius:999px; color:#fff; font-weight:700; font-size:1.05rem; }
.gauge { text-align:center; direction:ltr; margin:.3rem 0 0; }
.gauge svg { width:260px; max-width:100%; }
.gl { display:flex; justify-content:space-between; width:260px; max-width:100%; margin:-4px auto 0;
      font-size:.75rem; color:#5C6F73; direction:ltr; }
.chips { display:flex; gap:.6rem; flex-wrap:wrap; margin:.4rem 0; }
.chip { flex:1; min-width:120px; border-radius:12px; padding:.55rem .8rem; background:#F5F8F7; border:1px solid #D3DEDB;
        border-top-width:4px; }
.chip small { color:#5C6F73; display:block; }
.chip b { font-size:1.25rem; }
.chip i { font-style:normal; font-size:.78rem; }
.bar { display:flex; align-items:center; gap:.6rem; margin:.3rem 0; font-size:.88rem; }
.bar .n { width:7.5rem; color:#14313A; }
.bar .t { flex:1; height:9px; background:#E6EFED; border-radius:5px; overflow:hidden; direction:ltr; }
.bar .t div { height:100%; border-radius:5px; }
.bar .v { width:2.6rem; text-align:end; color:#5C6F73; direction:ltr; }
.empty { color:#5C6F73; text-align:center; padding:3rem 1rem; border:2px dashed #C5D6D2; border-radius:16px; }
.foot { text-align:center; color:#7B8D90; font-size:.8rem; margin-top:2rem; }
</style>
"""
st.markdown(CSS.replace("__DIR__", "rtl" if rtl else "ltr").replace("__ALIGN__", "right" if rtl else "left"),
            unsafe_allow_html=True)
st.markdown(H(f"<div class='top'><h1>{escape(t['title'])}</h1><p>{escape(t['tagline'])}</p></div>"),
            unsafe_allow_html=True)


# ---------------- مكوّنات العرض ----------------
def gauge_html(probs: dict) -> str:
    """عدّاد نصف دائري. الإبرة بتتحدد من احتمالات المستويات."""
    def pt(deg, r):
        a = math.radians(deg)
        return 100 + r * math.cos(a), 100 - r * math.sin(a)

    segs = ""
    for (a0, a1), key in zip(((180, 120), (120, 60), (60, 0)), L.LABELS):
        x0, y0 = pt(a0, 80)
        x1, y1 = pt(a1, 80)
        segs += (f"<path d='M{x0:.1f},{y0:.1f} A80,80 0 0 1 {x1:.1f},{y1:.1f}' stroke='{COLORS[key]}' "
                 f"stroke-width='16' fill='none'/>")
    pos = probs["low"] * (1 / 6) + probs["medium"] * (3 / 6) + probs["high"] * (5 / 6)
    nx, ny = pt(180 - pos * 180, 62)
    svg = (f"<svg viewBox='0 0 200 112'>{segs}<line x1='100' y1='100' x2='{nx:.1f}' y2='{ny:.1f}' "
           f"stroke='#14313A' stroke-width='4' stroke-linecap='round'/><circle cx='100' cy='100' r='7' fill='#14313A'/></svg>")
    labels = "".join(f"<span>{escape(t['gauge_' + k])}</span>" for k in L.LABELS)
    return H(f"<div class='gauge'>{svg}</div><div class='gl'>{labels}</div>")


def bar_html(name, frac, color, value):
    return H(f"<div class='bar'><span class='n'>{escape(name)}</span>"
             f"<span class='t'><div style='width:{max(min(frac, 1), 0) * 100:.0f}%;background:{color}'></div></span>"
             f"<span class='v'>{escape(value)}</span></div>")


def chip_html(label, value, unit, pts):
    color, status = (COLORS["low"], "st_ok") if pts == 0 else (
        (COLORS["medium"], "st_watch") if pts == 1 else (COLORS["high"], "st_alert"))
    return H(f"<div class='chip' style='border-top-color:{color}'><small>{escape(label)}</small>"
             f"<b>{value}</b> <small style='display:inline'>{escape(unit)}</small>"
             f"<br><i style='color:{color}'>{escape(t[status])}</i></div>")


def render_result(res: dict):
    color = COLORS[res["label"]]
    st.markdown(f"<div class='sec'>{escape(t['res_title'])}</div>", unsafe_allow_html=True)
    st.markdown(H(f"""<div class='card' style='text-align:center'>
        <span class='pill' style='background:{color}'>{escape(t['lvl_' + res['label']])}</span>
        <p style='margin:.6rem 0 0'>{escape(t['lvl_desc_' + res['label']])}</p>
        {gauge_html(res['probs'])}
        <div style='color:#5C6F73;font-size:.9rem'>{escape(t['score_label'])}: <b>{res['score']}</b> {escape(t['score_of'])}</div>
        </div>"""), unsafe_allow_html=True)

    bd = res["breakdown"]
    chips = (chip_html(t["rr"].split(" (")[0], res["rr"], t["unit_rr"], bd["resp_rate"])
             + chip_html("SpO2", res["spo2"], "%", bd["spo2"])
             + chip_html(t["hr"].split(" (")[0], res["hr"], t["unit_hr"], bd["heart_rate"]))
    st.markdown(f"<div class='chips'>{chips}</div>", unsafe_allow_html=True)

    for w in res["warns"]:
        st.warning(t[w])
    if res["flags"]:
        st.error("**" + t["flags_title"] + "**\n\n" + "\n".join(f"- {t[f]}" for f in res["flags"]))
        if res["overridden"]:
            st.caption(t["override_note"])

    box = st.error if (res["flags"] or res["label"] == "high") else (st.warning if res["label"] == "medium" else st.success)
    box(f"**{t['adv_title']}:** " + (t["adv_emergency"] if res["flags"] else t["adv_" + res["label"]]))

    drivers = [(k, v) for k, v in bd.items() if v > 0]
    st.markdown(f"<div class='sec'>{escape(t['drivers'])}</div>", unsafe_allow_html=True)
    if drivers:
        st.markdown("".join(bar_html(t["drv_" + k], v / 3, color, f"+{v}") for k, v in drivers), unsafe_allow_html=True)
    else:
        st.caption(t["drivers_none"])

    st.markdown(f"<div class='sec'>{escape(t['probs'])}</div>", unsafe_allow_html=True)
    st.markdown("".join(bar_html(t["lvl_" + k], res["probs"][k], COLORS[k], f"{res['probs'][k] * 100:.0f}%")
                        for k in L.LABELS), unsafe_allow_html=True)
    st.caption(t["src_model"] if res["source"] == "model" else t["src_rules"])
    st.download_button(t["download"], data=build_report(res, t, lang).encode("utf-8"),
                       file_name="risk_report.html", mime="text/html", help=t["download_help"])


# ---------------- صفحة التقييم ----------------
if page == "assess":
    left, right = st.columns([5, 6], gap="large")
    with left:
        with st.form("case"):
            st.markdown(f"<div class='sec'>{escape(t['sec_case'])}</div>", unsafe_allow_html=True)
            case = st.text_input(t["case_id"], placeholder=t["case_id_ph"], max_chars=20)
            c1, c2 = st.columns(2)
            age = c1.number_input(t["age"], min_value=0, max_value=120, value=55, step=1)
            condition = c2.selectbox(t["condition"], L.CONDITIONS, format_func=lambda k: t["cond_" + k])
            st.markdown(f"<div class='sec'>{escape(t['sec_vitals'])}</div>", unsafe_allow_html=True)
            rr = st.slider(t["rr"], *C.RR_RANGE, 16)
            spo2 = st.slider(t["spo2"], *C.SPO2_RANGE, 96)
            hr = st.slider(t["hr"], *C.HR_RANGE, 80)
            st.markdown(f"<div class='sec'>{escape(t['sec_symptoms'])}</div>", unsafe_allow_html=True)
            s1, s2 = st.columns(2)
            cough = s1.toggle(t["cough"])
            wheeze = s2.toggle(t["wheeze"])
            go = st.form_submit_button(t["submit"], type="primary", width="stretch")

        if go:
            errors, warns = L.validate(age, rr, spo2, hr, condition)
            if errors:
                st.session_state.result = None
                for e in errors:
                    st.error(t[e])
            else:
                model_label, probs, source = classify(age, condition, rr, spo2, hr, cough, wheeze)
                flags = L.red_flags(condition, rr, spo2, hr)
                label, overridden = L.final_label(model_label, flags)
                bd = L.breakdown(age, condition, rr, spo2, hr, cough, wheeze)
                res = {
                    "case": case.strip(), "age": age, "condition": condition, "rr": rr, "spo2": spo2, "hr": hr,
                    "cough": cough, "wheeze": wheeze, "label": label, "probs": probs, "source": source,
                    "score": sum(bd.values()), "breakdown": bd, "flags": flags, "overridden": overridden,
                    "warns": warns, "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                }
                st.session_state.result = res
                st.session_state.log.append(res)
    with right:
        if st.session_state.result:
            render_result(st.session_state.result)
        else:
            st.markdown(f"<div class='empty'>🫁<br>{escape(t['empty_hint'])}</div>", unsafe_allow_html=True)
    st.warning(t["disclaimer"])

# ---------------- سجل الجلسة ----------------
elif page == "log":
    st.markdown(f"<div class='sec'>{escape(t['log_title'])}</div>", unsafe_allow_html=True)
    log = st.session_state.log
    if not log:
        st.info(t["log_empty"])
    else:
        df = pd.DataFrame({
            t["c_time"]: [e["time"] for e in log],
            t["c_case"]: [e["case"] or "-" for e in log],
            t["c_cond"]: [t["cond_" + e["condition"]] for e in log],
            t["c_age"]: [e["age"] for e in log],
            t["c_rr"]: [e["rr"] for e in log],
            t["c_spo2"]: [e["spo2"] for e in log],
            t["c_hr"]: [e["hr"] for e in log],
            t["c_score"]: [e["score"] for e in log],
            t["c_risk"]: [t["lvl_" + e["label"]] for e in log],
        })
        st.dataframe(df, width="stretch", hide_index=True)
        counts = pd.Series([t["lvl_" + e["label"]] for e in log]).value_counts()
        order = [t["lvl_" + k] for k in L.LABELS]
        st.markdown(f"<div class='sec'>{escape(t['log_chart'])}</div>", unsafe_allow_html=True)
        st.bar_chart(counts.reindex(order, fill_value=0), color="#0B7A75")
        b1, b2 = st.columns(2)
        b1.download_button(t["log_export"], data=df.to_csv(index=False).encode("utf-8-sig"),
                           file_name="session_log.csv", mime="text/csv")
        if b2.button(t["log_clear"]):
            st.session_state.log = []
            st.session_state.result = None
            st.rerun()

# ---------------- طريقة التقييم ----------------
elif page == "method":
    meta = model_info()
    st.markdown(f"<div class='sec'>{escape(t['m_flow_title'])}</div>", unsafe_allow_html=True)
    st.markdown("\n".join(f"{i}. {s}" for i, s in enumerate(t["m_flow"], 1)))
    st.markdown(f"<div class='sec'>{escape(t['m_points_title'])}</div>", unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(t["points_rows"], columns=[t["p_factor"], t["p_rule"], t["p_pts"]]),
                 width="stretch", hide_index=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"<div class='sec'>{escape(t['m_cuts_title'])}</div>", unsafe_allow_html=True)
        st.markdown("\n".join(f"- {s}" for s in t["m_cuts"]))
    with c2:
        st.markdown(f"<div class='sec'>{escape(t['m_flags_title'])}</div>", unsafe_allow_html=True)
        st.markdown("\n".join(f"- {s}" for s in t["m_flags"]))
    if meta:
        st.markdown(f"<div class='sec'>{escape(t['m_eval_title'])}</div>", unsafe_allow_html=True)
        st.caption(t["m_eval_note"])
        names = {"rules_only": t["m_rules"], "logistic_regression": t["m_logreg"], "gradient_boosting": t["m_gb"]}
        rows = []
        for k, name in names.items():
            m = meta["models"][k]["test"]
            rows.append({t["m_col_model"]: name, t["m_col_acc"]: f"{m['accuracy'] * 100:.1f}%",
                         t["m_col_f1"]: f"{m['macro_f1']:.3f}", t["m_col_high"]: f"{m['recall']['high'] * 100:.1f}%",
                         t["m_col_auc"]: f"{m['roc_auc_ovr']:.3f}" if "roc_auc_ovr" in m else "-"})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        cv = meta["cv_macro_f1"]
        st.caption(f"{t['m_cv']}: {cv['mean']:.3f} ± {cv['std']:.3f}")
        i1, i2 = st.columns(2)
        for col, fname, key in ((i1, "confusion_matrix.png", "m_imgs_cm"), (i2, "feature_importance.png", "m_imgs_fi")):
            if (RESULTS_DIR / fname).exists():
                col.image(str(RESULTS_DIR / fname), caption=t[key])

# ---------------- عن المشروع ----------------
else:
    meta = model_info()
    st.write(t["a_intro"])
    st.subheader(t["a_data_title"])
    st.write(t["a_data"].format(n=meta.get("samples", {}).get("total", C.N_SAMPLES)))
    st.subheader(t["a_model_title"])
    st.write(t["a_model"])
    if meta:
        chosen = meta["chosen_model"]
        m = meta["models"][chosen]["test"]
        st.subheader(t["a_res_title"])
        k1, k2, k3 = st.columns(3)
        k1.metric(t["a_acc"], f"{m['accuracy'] * 100:.1f}%")
        k2.metric(t["a_f1"], f"{m['macro_f1']:.3f}")
        k3.metric(t["a_high"], f"{m['recall']['high'] * 100:.1f}%")
    st.subheader(t["a_limits_title"])
    st.markdown("\n".join(f"- {s}" for s in t["a_limits"]))

st.markdown(f"<div class='foot'>{escape(t['footer'])}</div>", unsafe_allow_html=True)
