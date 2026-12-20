"""Streamlit UI - Symptom Triage Assistant (ML only: no NLP, no speech, no external AI).

Run:  streamlit run app.py
"""
from datetime import datetime
from html import escape

import pandas as pd
import streamlit as st

from src.data import TIER_NAMES, pretty_symptom
from src.predict import load_bundle, predict, ABSTAIN_BELOW, TAU
from src.report import TIER_COLOR, pct, result_row, to_csv, summary_html

st.set_page_config(page_title="Symptom Triage Assistant", page_icon="🩺", layout="wide",
                   initial_sidebar_state="collapsed")

bundle = load_bundle()
SYMPTOMS = bundle["symptoms"]

# ----------------------------------------------------------------------------- text
T = {
    "en": {
        "title": "Symptom Triage Assistant",
        "subtitle": "Pick your symptoms to see possible conditions and how soon you should get medical care.",
        "disclaimer": "Not a doctor - no diagnosis, no prescriptions.",
        "steps": ["Select symptoms", "Analyse", "Read the result"],
        "pick": "Your symptoms",
        "placeholder": "Type to search, e.g. headache, high fever, vomiting",
        "examples": "Or try an example",
        "count": "{n} symptom(s) selected",
        "tip": "Add at least 3 symptoms for a more reliable result.",
        "analyse": "Analyse symptoms",
        "clear": "Clear",
        "empty_title": "Your result will appear here",
        "empty_body": "Select the symptoms you have on the left and press <b>Analyse symptoms</b>. "
                      "You will get the most likely conditions, how urgently to see a doctor and why.",
        "urg": {
            2: ("Possible emergency", "Call <b>Rescue 1122</b> (or Edhi 115) or go to the nearest hospital now. "
                                      "Do not wait for more information from this app."),
            1: ("See a doctor soon", "Book an appointment with a doctor within a day or two."),
            0: ("Routine", "Rest and self-care may be enough. See a doctor if symptoms last more than a few "
                           "days or get worse."),
        },
        "lowconf": "The model is not confident (top match {c:.0%}, below {t:.0%}). Treat the list as weak hints.",
        "conds": "Most likely conditions",
        "followup": "Do you also have any of these? Tap to add",
        "why": "Why this result",
        "why_help": "How much the top match drops if each symptom is removed",
        "download": "Download",
        "dl_summary": "Doctor-visit summary (printable)",
        "dl_csv": "This result (CSV)",
        "summary_help": "Open the file in a browser and use Print → Save as PDF.",
    },
    "ur": {
        "title": "علامات ٹرائیاج اسسٹنٹ",
        "subtitle": "اپنی علامات چنیں اور دیکھیں کہ کون سی بیماریاں ممکن ہیں اور ڈاکٹر کو کتنی جلدی دکھانا ہے۔",
        "disclaimer": "یہ ڈاکٹر نہیں ہے - نہ تشخیص، نہ دوا۔",
        "steps": ["علامات چنیں", "تجزیہ کریں", "نتیجہ پڑھیں"],
        "pick": "آپ کی علامات",
        "placeholder": "تلاش کے لیے لکھیں، مثلاً headache, fever",
        "examples": "یا کوئی مثال آزمائیں",
        "count": "{n} علامات منتخب",
        "tip": "بہتر نتیجے کے لیے کم از کم 3 علامات شامل کریں۔",
        "analyse": "تجزیہ کریں",
        "clear": "صاف کریں",
        "empty_title": "نتیجہ یہاں نظر آئے گا",
        "empty_body": "بائیں طرف اپنی علامات چنیں اور <b>تجزیہ کریں</b> دبائیں۔ آپ کو ممکنہ بیماریاں، "
                      "ڈاکٹر کو دکھانے کی جلدی اور اس کی وجہ نظر آئے گی۔",
        "urg": {
            2: ("ممکنہ ایمرجنسی", "ابھی <b>ریسکیو 1122</b> (یا ایدھی 115) پر کال کریں یا قریبی ہسپتال جائیں۔ "
                                  "اس ایپ پر مزید انتظار نہ کریں۔"),
            1: ("جلد ڈاکٹر سے ملیں", "ایک دو دن کے اندر ڈاکٹر سے وقت لیں۔"),
            0: ("معمول کی حالت", "آرام اور احتیاط کافی ہو سکتی ہے۔ اگر علامات چند دن سے زیادہ رہیں یا بڑھیں "
                                 "تو ڈاکٹر سے ملیں۔"),
        },
        "lowconf": "ماڈل کو یقین نہیں ہے (سب سے زیادہ میچ {c:.0%}، جو {t:.0%} سے کم ہے)۔ فہرست کو صرف اشارہ سمجھیں۔",
        "conds": "سب سے ممکنہ بیماریاں",
        "followup": "کیا آپ کو یہ بھی ہے؟ شامل کرنے کے لیے دبائیں",
        "why": "یہ نتیجہ کیوں",
        "why_help": "ہر علامت ہٹانے سے سب سے اوپر والے میچ میں کتنی کمی آتی ہے",
        "download": "ڈاؤن لوڈ",
        "dl_summary": "ڈاکٹر کے لیے خلاصہ (پرنٹ کے قابل)",
        "dl_csv": "یہ نتیجہ (CSV)",
        "summary_help": "فائل براؤزر میں کھولیں اور Print → Save as PDF کریں۔",
    },
}

EXAMPLES = {
    "❤️ Chest pain": ["chest_pain", "vomiting", "breathlessness", "sweating"],
    "🤒 Fever & chills": ["high_fever", "chills", "sweating", "headache", "nausea", "vomiting", "muscle_pain"],
    "🤧 Cold": ["continuous_sneezing", "runny_nose", "cough", "headache", "chills", "fatigue"],
    "🧴 Skin rash": ["itching", "skin_rash", "nodal_skin_eruptions", "dischromic_patches"],
    "🚻 Burning urine": ["burning_micturition", "bladder_discomfort", "foul_smell_of_urine",
                        "continuous_feel_of_urine"],
}
EXAMPLES = {k: [s for s in v if s in SYMPTOMS] for k, v in EXAMPLES.items()}
URG_ICON = {2: "🚨", 1: "🩺", 0: "✅"}

# ----------------------------------------------------------------------------- state
ss = st.session_state
ss.setdefault("chosen", [])
ss.setdefault("analysed", False)
ss.setdefault("history", [])
ss.setdefault("last_key", None)
ss.setdefault("lang", "en")


def load_example(name):
    ss.chosen = list(EXAMPLES[name])
    ss.analysed = True


def add_followup():
    s = ss.get("followup_pick")
    if s and s not in ss.chosen:
        ss.chosen = ss.chosen + [s]
    ss.followup_pick = None


def clear_all():
    ss.chosen = []
    ss.analysed = False


def on_select():
    if not ss.chosen:
        ss.analysed = False


# ----------------------------------------------------------------------------- style
st.markdown("""
<style>
.block-container{padding-top:3.6rem;padding-bottom:3rem;max-width:1200px}
#MainMenu, footer {visibility:hidden}
.hero{background:linear-gradient(135deg,#0F766E 0%,#115E59 100%);color:#fff;border-radius:18px;
      padding:26px 30px;margin-bottom:18px}
.hero h1{color:#fff;font-size:2rem;margin:0 0 4px 0;padding:0}
.hero p{margin:0;opacity:.92;font-size:1.02rem}
.hero .pill{display:inline-block;margin-top:12px;background:rgba(255,255,255,.16);border:1px solid rgba(255,255,255,.3);
      border-radius:999px;padding:3px 12px;font-size:.85rem}
.steps{display:flex;gap:10px;margin:4px 0 18px 0;flex-wrap:wrap}
.step{display:flex;align-items:center;gap:8px;color:#6B7280;font-size:.92rem}
.step .n{width:26px;height:26px;border-radius:50%;display:flex;align-items:center;justify-content:center;
         background:#E5E7EB;color:#374151;font-weight:700;font-size:.85rem}
.step.on{color:#0F766E;font-weight:600}.step.on .n{background:#0F766E;color:#fff}
.step .sep{color:#D1D5DB;margin-left:6px}
.urg{border-radius:16px;padding:18px 22px;margin-bottom:14px;border:1px solid}
.urg .t{font-size:1.45rem;font-weight:800;margin-bottom:4px}
.urg .d{font-size:1rem;color:#374151}
.conf{background:#FEF3C7;border:1px solid #FDE68A;color:#92400E;border-radius:12px;padding:10px 14px;
      font-size:.92rem;margin-bottom:14px}
.cond{border:1px solid #E5E7EB;border-radius:14px;padding:12px 16px;margin-bottom:10px;background:#fff}
.cond .row{display:flex;align-items:center;gap:10px}
.cond .name{font-weight:700;font-size:1.02rem;flex:1}
.cond .pct{font-weight:700;color:#111827;font-variant-numeric:tabular-nums}
.badge{font-size:.75rem;font-weight:700;border-radius:999px;padding:2px 10px;white-space:nowrap}
.bar{height:8px;background:#F3F4F6;border-radius:99px;margin-top:9px;overflow:hidden}
.bar>div{height:100%;border-radius:99px}
.rank{width:24px;height:24px;border-radius:7px;background:#F0F7F6;color:#0F766E;font-weight:800;
      display:flex;align-items:center;justify-content:center;font-size:.8rem}
.why{display:grid;grid-template-columns:minmax(120px,38%) 1fr 52px;gap:6px 10px;align-items:center;font-size:.92rem;padding-bottom:10px}
.why .b{height:10px;background:#F3F4F6;border-radius:99px;overflow:hidden}
.why .b>div{height:100%;background:#0F766E;border-radius:99px}
.why .v{text-align:right;font-variant-numeric:tabular-nums;color:#374151}
.empty{border:2px dashed #D1D5DB;border-radius:18px;padding:40px 28px;text-align:center;color:#6B7280}
.empty .i{font-size:2.6rem}.empty h3{color:#374151;margin:.4rem 0}
.h{font-weight:700;color:#111827;margin:14px 0 8px 0;font-size:1.02rem}
.foot{color:#9CA3AF;font-size:.8rem;text-align:center;margin-top:30px}
.rtl{direction:rtl;text-align:right}
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.radio("Language / زبان", ["en", "ur"], key="lang", horizontal=True,
             format_func=lambda x: "English" if x == "en" else "اردو")
    st.divider()
    st.markdown("#### 🚑 Emergency (Pakistan)")
    st.markdown("**Rescue 1122** · **Edhi 115**")
    st.divider()
    with st.expander("About the model and its limits"):
        st.markdown(f"""
- Model: **{bundle['name']}**, trained on 304 unique symptom patterns (41 conditions, 132 symptoms).
- Urgency = highest level among the top match and any condition with probability ≥ {TAU:.0%} (safety-first rule).
- Below {ABSTAIN_BELOW:.0%} confidence the result is marked *not confident*.
- The data is a public, largely synthetic benchmark - results are **not clinically validated**.
- The app never suggests medicines or doses.
""")

L = T[ss.lang]
rtl = " rtl" if ss.lang == "ur" else ""

# ----------------------------------------------------------------------------- header
st.markdown(
    f'<div class="hero{rtl}"><h1>🩺 {L["title"]}</h1><p>{L["subtitle"]}</p>'
    f'<span class="pill">⚠️ {L["disclaimer"]}</span></div>', unsafe_allow_html=True)

stage = 2 if (ss.analysed and ss.chosen) else (1 if ss.chosen else 0)
steps = "".join(
    f'<div class="step{" on" if i <= stage else ""}"><span class="n">{i + 1}</span>{s}'
    f'{"<span class=sep>›</span>" if i < 2 else ""}</div>' for i, s in enumerate(L["steps"]))
st.markdown(f'<div class="steps{rtl}">{steps}</div>', unsafe_allow_html=True)

left, right = st.columns([1.1, 1.2], gap="large")

# ----------------------------------------------------------------------------- input
with left:
    with st.container(border=True):
        st.multiselect(L["pick"], SYMPTOMS, key="chosen", format_func=pretty_symptom,
                       placeholder=L["placeholder"], on_change=on_select)
        n = len(ss.chosen)
        st.caption(L["count"].format(n=n) + (f" · {L['tip']}" if 0 < n < 3 else ""))
        b1, b2 = st.columns([2, 1])
        if b1.button(L["analyse"], type="primary", disabled=not ss.chosen, width="stretch"):
            ss.analysed = True
        b2.button(L["clear"], on_click=clear_all, disabled=not ss.chosen, width="stretch")

    st.caption(L["examples"])
    names = list(EXAMPLES)
    for i in range(0, len(names), 3):
        cols = st.columns(3)
        for c, name in zip(cols, names[i:i + 3]):
            c.button(name, key=f"ex_{name}", on_click=load_example, args=(name,), width="stretch")

# ----------------------------------------------------------------------------- result
with right:
    if not (ss.analysed and ss.chosen):
        st.markdown(f'<div class="empty{rtl}"><div class="i">🔍</div><h3>{L["empty_title"]}</h3>'
                    f'<div>{L["empty_body"]}</div></div>', unsafe_allow_html=True)
    else:
        try:
            r = predict(ss.chosen)
        except ValueError as e:
            st.error(str(e)); st.stop()

        # remember each new analysis once for the session history / CSV
        key = tuple(sorted(ss.chosen))
        if key != ss.last_key:
            ss.history.append(result_row(ss.chosen, r)); ss.last_key = key

        u = r["urgency"]; col = TIER_COLOR[u]; title, desc = L["urg"][u]
        st.markdown(
            f'<div class="urg{rtl}" style="background:{col}12;border-color:{col}55">'
            f'<div class="t" style="color:{col}">{URG_ICON[u]} {title}</div><div class="d">{desc}</div></div>',
            unsafe_allow_html=True)
        if r["inconclusive"]:
            st.markdown(f'<div class="conf{rtl}">{L["lowconf"].format(c=r["confidence"], t=ABSTAIN_BELOW)}</div>',
                        unsafe_allow_html=True)

        st.markdown(f'<div class="h{rtl}">{L["conds"]}</div>', unsafe_allow_html=True)
        cards = ""
        for i, t in enumerate(r["top"], 1):
            c = TIER_COLOR[t["tier"]]; w = max(t["prob"] * 100, 1.5)
            cards += (f'<div class="cond"><div class="row"><span class="rank">{i}</span>'
                      f'<span class="name">{escape(t["disease"])}</span>'
                      f'<span class="badge" style="background:{c}1A;color:{c}">{TIER_NAMES[t["tier"]]}</span>'
                      f'<span class="pct">{pct(t["prob"])}</span></div>'
                      f'<div class="bar"><div style="width:{w:.1f}%;background:{c}"></div></div></div>')
        st.markdown(cards, unsafe_allow_html=True)

        if r["follow_up"]:
            st.pills(L["followup"], r["follow_up"], key="followup_pick", on_change=add_followup,
                     format_func=lambda s: "+ " + pretty_symptom(s), selection_mode="single")

        with st.expander(f"💡 {L['why']}", expanded=False):
            st.caption(L["why_help"])
            top = max((abs(d) for _, d in r["why"]), default=0) or 1
            rows = "".join(
                f'<div>{escape(pretty_symptom(s))}</div>'
                f'<div class="b"><div style="width:{abs(d) / top * 100:.0f}%;'
                f'{"background:#9CA3AF" if d < 0 else ""}"></div></div><div class="v">{d:+.0%}</div>'
                for s, d in r["why"])
            st.markdown(f'<div class="why">{rows}</div>', unsafe_allow_html=True)

        st.markdown(f'<div class="h{rtl}">⬇ {L["download"]}</div>', unsafe_allow_html=True)
        d1, d2 = st.columns(2)
        stamp = f"{datetime.now():%Y%m%d_%H%M}"
        d1.download_button(L["dl_summary"], summary_html(ss.chosen, r, bundle["name"]),
                           file_name=f"symptom_summary_{stamp}.html", mime="text/html",
                           width="stretch", help=L["summary_help"], on_click="ignore")
        d2.download_button(L["dl_csv"], to_csv([result_row(ss.chosen, r)]),
                           file_name=f"triage_result_{stamp}.csv", mime="text/csv",
                           width="stretch", on_click="ignore")

# session history goes last so it already includes this run's result
with st.sidebar:
    st.divider()
    st.markdown("#### This session")
    hist = ss.history
    st.caption(f"{len(hist)} analysis(es). Nothing is stored after you close the page.")
    if hist:
        st.dataframe(pd.DataFrame(hist)[["timestamp", "urgency", "condition_1", "probability_1"]],
                     hide_index=True, width="stretch")
        st.download_button("⬇ Session history (CSV)", to_csv(hist),
                           file_name=f"triage_history_{datetime.now():%Y%m%d_%H%M}.csv",
                           mime="text/csv", width="stretch", on_click="ignore")
        if st.button("Clear history", width="stretch"):
            ss.history = []; ss.last_key = None; st.rerun()

st.markdown('<div class="foot">Air University, Kamra Campus · AI Lab CCA · Educational prototype, '
            'not clinically validated · No data is stored or sent anywhere</div>', unsafe_allow_html=True)