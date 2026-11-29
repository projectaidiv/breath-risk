"""اختبارات بسيطة للمنطق. شغّلها:  python tests/test_clinical.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import clinical as L  # noqa: E402


def test_points():
    assert L.rr_points(16) == 0 and L.rr_points(22) == 2 and L.rr_points(30) == 3
    assert L.spo2_points(97, "asthma") == 0 and L.spo2_points(91, "asthma") == 3
    assert L.spo2_points(90, "copd") == 0 and L.spo2_points(86, "copd") == 1  # COPD حدودهم أقل
    assert L.hr_points(75) == 0 and L.hr_points(120) == 2


def test_labels():
    assert L.rule_label(2) == "low" and L.rule_label(3) == "medium"
    assert L.rule_label(5) == "medium" and L.rule_label(6) == "high"
    stable = L.risk_score(40, "asthma", 15, 98, 72, False, False)
    sick = L.risk_score(70, "copd", 28, 84, 125, True, True)
    assert L.rule_label(stable) == "low" and L.rule_label(sick) == "high"


def test_red_flags_override():
    flags = L.red_flags("asthma", 16, 88, 80)
    assert flags == ["rf_spo2"]
    assert L.final_label("low", flags) == ("high", True)
    assert L.final_label("high", flags) == ("high", False)
    assert L.red_flags("copd", 18, 88, 80) == []  # 88 طبيعي لمريض COPD


def test_validate():
    assert L.validate(55, 16, 96, 80, "asthma") == ([], [])
    assert L.validate(55, 99, 96, 80, "asthma")[0] == ["err_range"]
    assert "warn_copd_young" in L.validate(25, 16, 96, 80, "copd")[1]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
