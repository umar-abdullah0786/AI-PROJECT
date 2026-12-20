"""Downloadable reports (CSV row, session-history CSV, printable doctor-visit summary).

No UI code here so it can be unit-tested. The summary deliberately contains NO medicine
or dosage information: it is something to show a doctor, not a prescription.
"""
from datetime import datetime
from html import escape
import csv, io

from .data import TIER_NAMES, pretty_symptom

TIER_COLOR = {2: "#DC2626", 1: "#EA580C", 0: "#16A34A"}


def pct(p):
    """Show tiny probabilities as <1% instead of a misleading 0%."""
    return "<1%" if p < 0.005 else f"{p:.0%}"

DOCTOR_QUESTIONS = [
    "Which of these conditions do you think is most likely, and what tests would confirm it?",
    "Which warning signs mean I should go to the emergency department straight away?",
    "Is it safe to keep taking the medicines I already use?",
    "When should I come back if I do not feel better?",
]


def result_row(symptoms, r, when=None):
    """One flat dict per analysis - used for the CSV download and the session history."""
    when = when or datetime.now()
    row = {
        "timestamp": when.strftime("%Y-%m-%d %H:%M:%S"),
        "symptoms": "; ".join(pretty_symptom(s) for s in symptoms),
        "n_symptoms": len(symptoms),
        "urgency": r["urgency_name"],
        "confidence": round(r["confidence"], 4),
        "inconclusive": r["inconclusive"],
    }
    for i, t in enumerate(r["top"], 1):
        row[f"condition_{i}"] = t["disease"]
        row[f"probability_{i}"] = round(t["prob"], 4)
        row[f"condition_{i}_tier"] = TIER_NAMES[t["tier"]]
    return row


def to_csv(rows):
    """List of result_row dicts -> UTF-8 CSV bytes (with BOM so Excel opens it cleanly)."""
    if not rows:
        return b""
    cols = list(dict.fromkeys(k for r in rows for k in r))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("utf-8-sig")


def summary_html(symptoms, r, model_name, when=None):
    """Self-contained printable HTML page (open it and use Print -> Save as PDF)."""
    when = when or datetime.now()
    col = TIER_COLOR[r["urgency"]]
    conds = "".join(
        f"<tr><td>{escape(t['disease'])}</td><td>{pct(t['prob'])}</td>"
        f"<td style='color:{TIER_COLOR[t['tier']]};font-weight:600'>{TIER_NAMES[t['tier']]}</td></tr>"
        for t in r["top"])
    syms = "".join(f"<li>{escape(pretty_symptom(s))}</li>" for s in symptoms)
    why = "".join(f"<li>{escape(pretty_symptom(s))}: {d:+.0%}</li>" for s, d in r["why"])
    qs = "".join(f"<li>{escape(q)}</li>" for q in DOCTOR_QUESTIONS)
    conf_note = ("<p class='note'>The model was <b>not confident</b> about this result "
                 f"(top match {r['confidence']:.0%}). Treat the list as weak hints.</p>"
                 if r["inconclusive"] else "")
    blank = "<span class='blank'></span>"
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Symptom summary - {when:%Y-%m-%d}</title>
<style>
 body{{font-family:Segoe UI,Arial,sans-serif;color:#1F2937;max-width:760px;margin:32px auto;padding:0 24px;line-height:1.5}}
 h1{{font-size:22px;margin:0}} h2{{font-size:15px;margin:24px 0 8px;color:#0F766E;text-transform:uppercase;letter-spacing:.04em}}
 .meta{{color:#6B7280;font-size:13px}}
 .urg{{border-left:6px solid {col};background:#F9FAFB;padding:12px 16px;margin:20px 0;font-size:18px;font-weight:700;color:{col}}}
 table{{border-collapse:collapse;width:100%}} td,th{{border-bottom:1px solid #E5E7EB;padding:6px 8px;text-align:left;font-size:14px}}
 th{{color:#6B7280;font-weight:600}} .note{{background:#FEF3C7;padding:8px 12px;border-radius:6px;font-size:13px}}
 .blank{{display:inline-block;border-bottom:1px solid #9CA3AF;min-width:320px;height:18px}}
 .fill p{{margin:10px 0}} .disc{{margin-top:32px;font-size:12px;color:#6B7280;border-top:1px solid #E5E7EB;padding-top:12px}}
 @media print{{body{{margin:0}}}}
</style></head><body>
<h1>Symptom summary for a doctor visit</h1>
<div class="meta">Generated {when:%d %B %Y, %H:%M} by the Symptom Triage Assistant ({escape(model_name)})</div>
<div class="urg">Suggested urgency: {TIER_NAMES[r['urgency']]}</div>
{conf_note}
<h2>Symptoms reported</h2><ul>{syms}</ul>
<h2>Possible conditions suggested by the model</h2>
<table><tr><th>Condition</th><th>Match</th><th>Urgency of that condition</th></tr>{conds}</table>
<h2>Which symptoms drove the top match</h2><ul>{why}</ul>
<h2>Fill in before your appointment</h2>
<div class="fill">
<p>Name / age: {blank}</p>
<p>When did the symptoms start? {blank}</p>
<p>Are they getting better, worse or staying the same? {blank}</p>
<p>Medicines you already take (and doses): {blank}</p>
<p>Allergies: {blank}</p>
<p>Other conditions / pregnancy: {blank}</p>
</div>
<h2>Questions to ask the doctor</h2><ol>{qs}</ol>
<div class="disc"><b>This is not a diagnosis or a prescription.</b> It was produced by a student machine-learning
prototype trained on a small, largely synthetic public dataset, and it is not clinically validated. Only a
qualified doctor can diagnose you or decide which medicine, dose and duration is right for you.
In an emergency in Pakistan call Rescue 1122 or Edhi 115.</div>
</body></html>"""