"""المنطق السريري: نقاط الخطورة، علامات الخطر الحمراء، التحقق من الإدخال، النصيحة.
هو نفسه المستخدم في التدريب وفي الموقع وفي الاحتياطي (fallback)."""
import config as C

LABELS = ["low", "medium", "high"]
CONDITIONS = ["asthma", "copd"]
FEATURE_NAMES = ["age", "is_copd", "resp_rate", "spo2", "heart_rate", "cough", "wheeze"]


def rr_points(rr: float) -> int:
    if rr <= 8:
        return 3
    if rr <= 11:
        return 1
    if rr <= 20:
        return 0
    if rr <= 24:
        return 2
    return 3


def spo2_points(spo2: float, condition: str) -> int:
    # مرضى COPD هدف الأكسجين عندهم 88-92% فبنستخدم حدود أقل لهم
    cuts = (83, 85, 87) if condition == "copd" else (91, 93, 95)
    if spo2 <= cuts[0]:
        return 3
    if spo2 <= cuts[1]:
        return 2
    if spo2 <= cuts[2]:
        return 1
    return 0


def hr_points(hr: float) -> int:
    if hr <= 40:
        return 3
    if hr <= 50:
        return 1
    if hr <= 90:
        return 0
    if hr <= 110:
        return 1
    if hr <= 130:
        return 2
    return 3


def breakdown(age, condition, rr, spo2, hr, cough, wheeze) -> dict:
    """نقاط كل عامل (بنعرضها للمستخدم عشان يفهم ليه النتيجة كده)."""
    return {
        "resp_rate": rr_points(rr),
        "spo2": spo2_points(spo2, condition),
        "heart_rate": hr_points(hr),
        "cough": C.COUGH_POINTS if cough else 0,
        "wheeze": C.WHEEZE_POINTS if wheeze else 0,
        "age": C.AGE_65_POINTS if age >= C.OLD_AGE else 0,
        "condition": C.COPD_POINTS if condition == "copd" else 0,
    }


def risk_score(age, condition, rr, spo2, hr, cough, wheeze) -> int:
    return sum(breakdown(age, condition, rr, spo2, hr, cough, wheeze).values())


def rule_label(score: float) -> str:
    if score < C.LOW_CUT:
        return "low"
    if score < C.HIGH_CUT:
        return "medium"
    return "high"


def features(age, condition, rr, spo2, hr, cough, wheeze):
    """مدخلات الموديل (نفسها في التدريب وفي الموقع)."""
    return [float(age), 1.0 if condition == "copd" else 0.0, float(rr), float(spo2),
            float(hr), 1.0 if cough else 0.0, 1.0 if wheeze else 0.0]


def red_flags(condition, rr, spo2, hr) -> list:
    """قيم حرجة لازم تطلع خطر عالي حتى لو الموديل قال غير كده."""
    crit_spo2 = C.CRIT_SPO2_COPD if condition == "copd" else C.CRIT_SPO2_ASTHMA
    flags = []
    if spo2 < crit_spo2:
        flags.append("rf_spo2")
    if rr >= C.CRIT_RR_HIGH or rr <= C.CRIT_RR_LOW:
        flags.append("rf_rr")
    if hr >= C.CRIT_HR_HIGH or hr <= C.CRIT_HR_LOW:
        flags.append("rf_hr")
    return flags


def final_label(model_label: str, flags: list):
    """يرجع (التصنيف النهائي، هل تم رفعه بسبب علامة حمراء)."""
    if flags and model_label != "high":
        return "high", True
    return model_label, False


def validate(age, rr, spo2, hr, condition):
    """يرجع (أخطاء تمنع التحليل، تحذيرات)."""
    errors, warns = [], []
    for val, rng in ((age, C.AGE_RANGE), (rr, C.RR_RANGE), (spo2, C.SPO2_RANGE), (hr, C.HR_RANGE)):
        if val is None or not (rng[0] <= val <= rng[1]):
            errors.append("err_range")
            break
    if not errors:
        if spo2 < 75 or hr > 180 or rr > 45:
            warns.append("warn_extreme")
        if condition == "copd" and age < 35:
            warns.append("warn_copd_young")
    return errors, warns
