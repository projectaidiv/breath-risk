"""تقرير الحالة كملف HTML (يتفتح ويتطبع أو يتحفظ PDF من المتصفح)."""
from html import escape

COLORS = {"low": "#2E9E6B", "medium": "#D99A00", "high": "#D64545"}


def build_report(res: dict, t: dict, lang: str) -> str:
    rtl = lang == "ar"
    rows = [
        (t["report_case"], res["case"] or t["none"]),
        (t["condition"], t["cond_" + res["condition"]]),
        (t["age"], f"{res['age']}"),
        (t["rr"], f"{res['rr']}"),
        (t["spo2"], f"{res['spo2']}"),
        (t["hr"], f"{res['hr']}"),
        (t["cough"], t["yes"] if res["cough"] else t["no"]),
        (t["wheeze"], t["yes"] if res["wheeze"] else t["no"]),
        (t["score_label"], f"{res['score']} {t['score_of']}"),
    ]
    tr = "".join(f"<tr><th>{escape(str(a))}</th><td>{escape(str(b))}</td></tr>" for a, b in rows)
    probs = "".join(
        f"<li>{escape(t['lvl_' + k])}: {res['probs'].get(k, 0) * 100:.0f}%</li>" for k in ("low", "medium", "high"))
    flags = "".join(f"<li>{escape(t[f])}</li>" for f in res["flags"])
    advice = t["adv_emergency"] if res["flags"] else t["adv_" + res["label"]]
    color = COLORS[res["label"]]
    return f"""<!doctype html>
<html lang="{lang}" dir="{'rtl' if rtl else 'ltr'}"><head><meta charset="utf-8">
<title>{escape(t['report_title'])}</title>
<style>
body{{font-family:'Segoe UI',Tahoma,Arial,sans-serif;max-width:720px;margin:28px auto;padding:0 20px;color:#14313A}}
h1{{font-size:21px;color:#0B7A75;border-bottom:3px solid #0B7A75;padding-bottom:8px}}
table{{width:100%;border-collapse:collapse;margin:14px 0}}
th,td{{border:1px solid #D3DEDB;padding:7px 10px;text-align:{'right' if rtl else 'left'}}}
th{{background:#EAF3F1;width:42%}}
.badge{{display:inline-block;padding:6px 16px;border-radius:20px;color:#fff;font-weight:700;background:{color}}}
.box{{border:1px solid #D3DEDB;border-radius:10px;padding:12px 16px;margin:14px 0}}
.dis{{font-size:12px;color:#5C6F73;margin-top:24px}}
button{{padding:8px 18px;margin-top:10px}}
@media print{{button{{display:none}}}}
</style></head><body>
<h1>{escape(t['report_title'])}</h1>
<div>{escape(t['report_date'])}: {escape(res['time'])}</div>
<table>{tr}</table>
<div class="box"><span class="badge">{escape(t['lvl_' + res['label']])}</span>
<p>{escape(t['lvl_desc_' + res['label']])}</p>
<ul>{probs}</ul>
{('<b>' + escape(t['flags_title']) + '</b><ul>' + flags + '</ul>') if flags else ''}
<p><b>{escape(t['adv_title'])}:</b> {escape(advice)}</p></div>
<p class="dis">{escape(t['disclaimer'])}</p>
<button onclick="window.print()">{escape(t['print'])}</button>
</body></html>"""
