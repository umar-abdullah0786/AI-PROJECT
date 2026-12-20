"""Streamlit UI - Symptom-based health triage assistant (ML only)."""
import base64
from datetime import datetime
from html import escape
from pathlib import Path

import streamlit as st

from src.data import pretty_symptom
from src.predict import ABSTAIN_BELOW, TAU, load_bundle, predict
from src.report import result_row, summary_html, to_csv

st.set_page_config(
    page_title="Symptom Triage Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

bundle = load_bundle()
symptoms = bundle["symptoms"]
background_image = base64.b64encode(
    (Path(__file__).parent / "assets" / "medical-background.svg").read_bytes()
).decode("ascii")
examples = {
    "❤️ Chest pain": ["chest_pain", "vomiting", "breathlessness", "sweating"],
    "🤒 Fever & chills": ["high_fever", "chills", "sweating", "headache", "nausea", "vomiting"],
    "🤧 Cold": ["continuous_sneezing", "runny_nose", "cough", "headache", "chills", "fatigue"],
    "🧴 Skin rash": ["itching", "skin_rash", "nodal_skin_eruptions", "dischromic_patches"],
    "🚻 Burning urine": [
        "burning_micturition",
        "bladder_discomfort",
        "foul_smell_of_urine",
        "continuous_feel_of_urine",
    ],
}
examples = {name: [symptom for symptom in values if symptom in symptoms]
            for name, values in examples.items()}

TEXT = {
    "en": {
        "title": "Symptom Triage Assistant",
        "subtitle": "Pick your symptoms to see possible conditions and how soon you should get medical care.",
        "disclaimer": "Not a doctor - no diagnosis, no prescriptions.",
        "steps": ["Select symptoms", "Analyse", "Read the result"],
        "pick": "Your symptoms",
        "placeholder": "Type to search, e.g. headache, high fever, vomiting",
        "count": "{n} symptom(s) selected",
        "tip": "Add at least 3 symptoms for a more reliable result.",
        "analyse": "Analyse symptoms",
        "clear": "Clear",
        "examples": "Or try an example",
        "example_labels": {
            "❤️ Chest pain": "❤️ Chest pain",
            "🤒 Fever & chills": "🤒 Fever & chills",
            "🤧 Cold": "🤧 Cold",
            "🧴 Skin rash": "🧴 Skin rash",
            "🚻 Burning urine": "🚻 Burning urine",
        },
        "empty_title": "Your result will appear here",
        "empty_body": "Select the symptoms you have on the left and press <b>Analyse symptoms</b>. "
                      "Your results will open on a separate screen.",
        "back": "← Back to symptoms",
        "your_symptoms": "Your symptoms",
        "urgency": {
            2: ("Possible emergency", "Call Rescue 1122 (or Edhi 115) or go to the nearest hospital now. "
                "Do not wait for more information from this app."),
            1: ("See a doctor soon", "Book an appointment with a doctor within a day or two."),
            0: ("Routine", "Rest and self-care may be enough. See a doctor if symptoms persist or worsen."),
        },
        "low_confidence": "The model is not confident (top match {confidence:.0%}, below {threshold:.0%}). "
                          "Treat the list as weak hints and consult a doctor.",
        "conditions": "Most likely conditions",
        "tiers": {2: "Emergency", 1: "See a doctor soon", 0: "Routine"},
        "followup": "Do you also have any of these?",
        "why": "💡 Why this result?",
        "why_help": "How much the top match changes if each symptom is removed.",
        "download": "⬇ Download",
        "summary": "Doctor-visit summary (printable)",
        "csv": "This result (CSV)",
        "summary_help": "Open the file in a browser and use Print → Save as PDF.",
        "emergency": "🚑 Emergency",
        "emergency_text": "Call Rescue 1122 or Edhi 115, or go to the nearest hospital for severe symptoms.",
        "about": "About the model and its limits",
        "model": "Model: **{name}**, trained on 304 unique symptom patterns (41 conditions, 132 symptoms).",
        "urgency_rule": "Urgency = highest level among the top match and any condition with probability ≥ {tau:.0%}.",
        "limits": "The training data is a public, largely synthetic benchmark - results are **not clinically validated**.",
        "privacy": "Nothing you select is stored or sent anywhere.",
        "prediction_error": "{error}",
    },
    "ur": {
        "title": "علامات کی ابتدائی جانچ",
        "subtitle": "اپنی علامات منتخب کریں اور ممکنہ بیماریوں اور ڈاکٹر سے رجوع کرنے کی جلدی کے بارے میں جانیں۔",
        "disclaimer": "یہ ڈاکٹر نہیں ہے - نہ تشخیص، نہ دوا تجویز کرتا ہے۔",
        "steps": ["علامات منتخب کریں", "تجزیہ", "نتیجہ دیکھیں"],
        "pick": "آپ کی علامات",
        "placeholder": "تلاش کے لیے لکھیں، مثلاً سر درد، تیز بخار، قے",
        "count": "{n} علامات منتخب",
        "tip": "زیادہ قابلِ اعتماد نتیجے کے لیے کم از کم 3 علامات منتخب کریں۔",
        "analyse": "علامات کا تجزیہ کریں",
        "clear": "صاف کریں",
        "examples": "یا کوئی مثال آزمائیں",
        "example_labels": {
            "❤️ Chest pain": "❤️ سینے میں درد",
            "🤒 Fever & chills": "🤒 بخار اور سردی",
            "🤧 Cold": "🤧 نزلہ",
            "🧴 Skin rash": "🧴 جلد پر خارش",
            "🚻 Burning urine": "🚻 پیشاب میں جلن",
        },
        "empty_title": "آپ کا نتیجہ یہاں ظاہر ہوگا",
        "empty_body": "بائیں جانب اپنی علامات منتخب کریں اور <b>تجزیہ کریں</b> دبائیں۔ "
                      "نتائج ایک الگ صفحے پر کھلیں گے۔",
        "back": "← علامات پر واپس جائیں",
        "your_symptoms": "آپ کی علامات",
        "urgency": {
            2: ("ممکنہ ایمرجنسی", "ابھی ریسکیو 1122 (یا ایدھی 115) پر کال کریں یا قریبی ہسپتال جائیں۔ "
                                "اس ایپ پر مزید انتظار نہ کریں۔"),
            1: ("جلد ڈاکٹر سے ملیں", "ایک یا دو دن کے اندر ڈاکٹر سے وقت لیں۔"),
            0: ("معمول کی حالت", "آرام اور احتیاط کافی ہو سکتی ہے۔ علامات برقرار رہیں یا بڑھیں تو ڈاکٹر سے ملیں۔"),
        },
        "low_confidence": "ماڈل کو یقین نہیں ہے (سب سے زیادہ میچ {confidence:.0%}، جو {threshold:.0%} سے کم ہے)۔ "
                          "فہرست کو صرف اشارہ سمجھیں اور ڈاکٹر سے مشورہ کریں۔",
        "conditions": "سب سے ممکنہ بیماریاں",
        "tiers": {2: "ایمرجنسی", 1: "جلد ڈاکٹر سے ملیں", 0: "معمول"},
        "followup": "کیا آپ کو ان میں سے کوئی علامت بھی ہے؟",
        "why": "💡 یہ نتیجہ کیوں؟",
        "why_help": "ہر علامت کو ہٹانے سے سب سے اوپر والے میچ میں کتنی تبدیلی آتی ہے۔",
        "download": "⬇ ڈاؤن لوڈ",
        "summary": "ڈاکٹر کے لیے خلاصہ (پرنٹ کے قابل)",
        "csv": "یہ نتیجہ (CSV)",
        "summary_help": "فائل براؤزر میں کھولیں اور Print → Save as PDF منتخب کریں۔",
        "emergency": "🚑 ایمرجنسی",
        "emergency_text": "شدید علامات کی صورت میں ریسکیو 1122 یا ایدھی 115 پر کال کریں، یا قریبی ہسپتال جائیں۔",
        "about": "ماڈل اور اس کی حدود",
        "model": "ماڈل: **{name}**، 304 منفرد علامات کے نمونوں (41 بیماریاں، 132 علامات) پر تربیت یافتہ۔",
        "urgency_rule": "فوری نوعیت کا درجہ سب سے اوپر والے میچ اور {tau:.0%} یا اس سے زیادہ امکان والی بیماریوں میں سے زیادہ ہے۔",
        "limits": "تربیتی ڈیٹا عوامی اور زیادہ تر مصنوعی ہے - نتائج کی **طبی توثیق نہیں ہوئی**۔",
        "privacy": "آپ کی منتخب کردہ علامات محفوظ یا کہیں بھیجی نہیں جاتیں۔",
        "prediction_error": "نتیجہ تیار نہیں ہو سکا: {error}",
    },
}

ss = st.session_state
ss.setdefault("chosen", [])
ss.setdefault("page", "select")
ss.setdefault("lang", "en")
L = TEXT[ss.lang]
rtl_class = " rtl" if ss.lang == "ur" else ""


def load_example(name):
    ss.chosen = list(examples[name])
    ss.page = "select"


def clear_symptoms():
    ss.chosen = []


st.markdown(
    """
    <style>
    .stApp {
        background-color:#e9f9f4;
        background-image:
            linear-gradient(rgba(246,255,251,.42),rgba(235,251,246,.42)),
            url("data:image/svg+xml;base64,{background_image}");
        background-size:cover;
        background-position:center center;
        background-repeat:no-repeat;
        background-attachment:fixed;
    }
    .stApp > header,[data-testid="stHeader"] {background:transparent!important}
    .block-container {max-width:1200px;padding-top:2.5rem;padding-bottom:3rem}
    #MainMenu,footer {visibility:hidden}
    .hero {
        background:linear-gradient(135deg,#0f766e 0%,#115e59 100%);
        color:#fff;border-radius:20px;padding:27px 32px;margin-bottom:20px;
    }
    .hero h1 {color:#fff;font-size:2rem;margin:0 0 5px;padding:0}
    .hero p {color:#fff;margin:0;opacity:.92;font-size:1.04rem}
    .hero .notice {
        display:inline-block;margin-top:13px;background:rgba(255,255,255,.15);
        border:1px solid rgba(255,255,255,.3);border-radius:999px;
        padding:5px 13px;font-size:.88rem;
    }
    .rtl {direction:rtl;text-align:right}
    .steps {display:flex;gap:12px;margin:4px 0 20px;flex-wrap:wrap}
    .step {display:flex;align-items:center;gap:9px;color:#0f766e;font-size:.94rem;font-weight:600}
    .step .n {
        width:30px;height:30px;border-radius:50%;display:flex;align-items:center;
        justify-content:center;background:#0f766e;color:#fff;font-weight:700;
    }
    .step .sep {color:#cbd5e1;margin-left:4px}
    .empty {
        border:1px dashed #cbd5e1;border-radius:18px;padding:40px 24px;
        text-align:center;color:#6b7280;background:rgba(255,255,255,.8);
    }
    .empty .icon {font-size:2.3rem}
    .empty h3 {color:#374151;margin:.45rem 0}
    .urgency {border-radius:16px;padding:18px 22px;margin-bottom:14px;border:1px solid}
    .urgency .title {font-size:1.4rem;font-weight:800;margin-bottom:4px}
    .urgency .description {font-size:1rem;color:#374151}
    .condition {
        border:1px solid #e5e7eb;border-radius:15px;padding:12px 16px;
        margin-bottom:10px;background:rgba(255,255,255,.94);
    }
    .condition-row {display:flex;align-items:center;gap:10px}
    .condition-name {font-weight:700;font-size:1.02rem;flex:1;color:#1f2937}
    .condition-pct {font-weight:700;color:#111827;white-space:nowrap}
    .rank {
        width:26px;height:26px;border-radius:8px;background:#eff7f6;color:#0f766e;
        font-weight:800;display:flex;align-items:center;justify-content:center;
    }
    .tier {
        border-radius:999px;padding:3px 11px;font-size:.76rem;font-weight:700;
        white-space:nowrap;
    }
    .bar {height:8px;background:#f3f4f6;border-radius:99px;margin-top:10px;overflow:hidden}
    .bar-fill {height:100%;border-radius:99px}
    .section-title {font-weight:750;color:#111827;margin:14px 0 9px;font-size:1.02rem}
    .symptom-chip {
        display:inline-block;background:#eff7f6;border:1px solid #d5e8e5;color:#0f766e;
        border-radius:999px;padding:5px 11px;margin:3px 4px 3px 0;font-size:.88rem;
    }
    .low-confidence {
        background:#fffbeb;border:1px solid #fde68a;color:#92400e;
        border-radius:12px;padding:11px 14px;margin-bottom:14px;
    }
    @media (max-width:768px) {
        .stApp {background-attachment:scroll;background-position:center center}
    }
    </style>
    """.replace("{background_image}", background_image),
    unsafe_allow_html=True,
)

if ss.lang == "ur":
    st.markdown('<style>.stApp{direction:rtl}</style>', unsafe_allow_html=True)

st.markdown(
    f'<div class="hero{rtl_class}"><h1>🩺 {L["title"]}</h1>'
    f'<p>{L["subtitle"]}</p><span class="notice">⚠️ {L["disclaimer"]}</span></div>',
    unsafe_allow_html=True,
)

stage = 2 if ss.page == "result" else 1 if ss.chosen else 0
step_labels = L["steps"]
step_markup = "".join(
    f'<div class="step"><span class="n">{index + 1}</span>{label}'
    f'{"<span class=sep>›</span>" if index < 2 else ""}</div>'
    for index, label in enumerate(step_labels[:stage + 1])
)
st.markdown(f'<div class="steps{rtl_class}">{step_markup}</div>', unsafe_allow_html=True)

left, right = st.columns([1.1, 1.2], gap="large")

if ss.page == "select":
    with left:
        with st.container(border=True):
            st.multiselect(
                L["pick"],
                symptoms,
                key="chosen",
                format_func=pretty_symptom,
                placeholder=L["placeholder"],
            )
            count = len(ss.chosen)
            st.caption(
                L["count"].format(n=count)
                + (f" · {L['tip']}" if 0 < count < 3 else "")
            )
            analyse, clear = st.columns([2, 1])
            if analyse.button(L["analyse"], type="primary", disabled=not ss.chosen, width="stretch"):
                ss.page = "result"
                st.rerun()
            clear.button(L["clear"], on_click=clear_symptoms, disabled=not ss.chosen, width="stretch")

        st.caption(L["examples"])
        example_names = list(examples)
        for start in range(0, len(example_names), 3):
            buttons = st.columns(3)
            for button, name in zip(buttons, example_names[start:start + 3]):
                button.button(
                    L["example_labels"][name],
                    key=f"example_{name}",
                    on_click=load_example,
                    args=(name,),
                    width="stretch",
                )

    with right:
        st.markdown(
            f'<div class="empty{rtl_class}"><div class="icon">🔍</div><h3>{L["empty_title"]}</h3>'
            f'<div>{L["empty_body"]}</div></div>',
            unsafe_allow_html=True,
        )
else:
    if not ss.chosen:
        ss.page = "select"
        st.rerun()

    with left:
        if st.button(L["back"], width="content"):
            ss.page = "select"
            st.rerun()
        with st.container(border=True):
            st.markdown(
                f'<div class="section-title{rtl_class}">{L["your_symptoms"]}</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="{rtl_class.strip()}">' + "".join(
                    f'<span class="symptom-chip">{escape(pretty_symptom(symptom))}</span>'
                    for symptom in ss.chosen
                ) + "</div>",
                unsafe_allow_html=True,
            )
            st.caption(L["count"].format(n=len(ss.chosen)))

    with right:
        try:
            result = predict(ss.chosen)
        except ValueError as error:
            st.error(L["prediction_error"].format(error=error))
            st.stop()

        urgency = result["urgency"]
        title, description = L["urgency"][urgency]
        color = {2: "#b91c1c", 1: "#ea580c", 0: "#16a34a"}[urgency]
        st.markdown(
            f'<div class="urgency{rtl_class}" style="background:{color}12;border-color:{color}55">'
            f'<div class="title" style="color:{color}">🩺 {title}</div>'
            f'<div class="description">{description}</div></div>',
            unsafe_allow_html=True,
        )

        if result["inconclusive"]:
            st.markdown(
                f'<div class="low-confidence{rtl_class}">'
                f'{L["low_confidence"].format(confidence=result["confidence"], threshold=ABSTAIN_BELOW)}</div>',
                unsafe_allow_html=True,
            )

        st.markdown(
            f'<div class="section-title{rtl_class}">{L["conditions"]}</div>',
            unsafe_allow_html=True,
        )
        cards = []
        for index, condition in enumerate(result["top"], start=1):
            tier_color = {2: "#b91c1c", 1: "#ea580c", 0: "#16a34a"}[condition["tier"]]
            percent = max(condition["prob"] * 100, 1.5)
            cards.append(
                f'<div class="condition"><div class="condition-row">'
                f'<span class="rank">{index}</span>'
                f'<span class="condition-name">{escape(condition["disease"])}</span>'
                f'<span class="tier" style="background:{tier_color}1a;color:{tier_color}">'
                f'{escape(L["tiers"][condition["tier"]])}</span>'
                f'<span class="condition-pct">{condition["prob"]:.0%}</span></div>'
                f'<div class="bar"><div class="bar-fill" '
                f'style="width:{percent:.1f}%;background:{tier_color}"></div></div></div>'
            )
        st.markdown("".join(cards), unsafe_allow_html=True)

        if result["follow_up"]:
            st.markdown(f"**{L['followup']}**")
            st.caption(", ".join(pretty_symptom(symptom) for symptom in result["follow_up"]))

        with st.expander(L["why"]):
            st.caption(L["why_help"])
            for symptom, change in result["why"]:
                st.write(f"- {pretty_symptom(symptom)}: {change:+.0%}")

        st.markdown(f'<div class="section-title{rtl_class}">{L["download"]}</div>', unsafe_allow_html=True)
        stamp = f"{datetime.now():%Y%m%d_%H%M}"
        row = result_row(ss.chosen, result)
        summary_col, csv_col = st.columns(2)
        summary_col.download_button(
            L["summary"],
            summary_html(ss.chosen, result, bundle["name"]),
            file_name=f"symptom_summary_{stamp}.html",
            mime="text/html",
            width="stretch",
            help=L["summary_help"],
            on_click="ignore",
        )
        csv_col.download_button(
            L["csv"],
            to_csv([row]),
            file_name=f"triage_result_{stamp}.csv",
            mime="text/csv",
            width="stretch",
            on_click="ignore",
        )

with st.sidebar:
    st.radio(
        "Language / زبان",
        ["en", "ur"],
        key="lang",
        horizontal=True,
        format_func=lambda value: "English" if value == "en" else "اردو",
    )
    st.markdown(f"#### {L['emergency']}")
    st.markdown(L["emergency_text"])
    st.divider()
    with st.expander(L["about"]):
        st.markdown(f"""
- {L["model"].format(name=bundle['name'])}
- {L["urgency_rule"].format(tau=TAU)}
- {L["limits"]}
- {L["privacy"]}
""")
