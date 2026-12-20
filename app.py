"""Streamlit UI - Symptom-based health triage assistant (ML only)."""
import base64
from datetime import datetime
from html import escape
from pathlib import Path

import streamlit as st

from src.data import TIER_NAMES, pretty_symptom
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

ss = st.session_state
ss.setdefault("chosen", [])
ss.setdefault("page", "select")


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

st.markdown(
    '<div class="hero"><h1>🩺 Symptom Triage Assistant</h1>'
    '<p>Pick your symptoms to see possible conditions and how soon you should get medical care.</p>'
    '<span class="notice">⚠️ Not a doctor - no diagnosis, no prescriptions.</span></div>',
    unsafe_allow_html=True,
)

stage = 2 if ss.page == "result" else 1 if ss.chosen else 0
step_labels = ["Select symptoms", "Analyse", "Read the result"]
step_markup = "".join(
    f'<div class="step"><span class="n">{index + 1}</span>{label}'
    f'{"<span class=sep>›</span>" if index < 2 else ""}</div>'
    for index, label in enumerate(step_labels[:stage + 1])
)
st.markdown(f'<div class="steps">{step_markup}</div>', unsafe_allow_html=True)

left, right = st.columns([1.1, 1.2], gap="large")

if ss.page == "select":
    with left:
        with st.container(border=True):
            st.multiselect(
                "Your symptoms",
                symptoms,
                key="chosen",
                format_func=pretty_symptom,
                placeholder="Type to search, e.g. headache, high fever, vomiting",
            )
            count = len(ss.chosen)
            st.caption(
                f"{count} symptom(s) selected"
                + (" · Add at least 3 symptoms for a more reliable result." if 0 < count < 3 else "")
            )
            analyse, clear = st.columns([2, 1])
            if analyse.button("Analyse symptoms", type="primary", disabled=not ss.chosen, width="stretch"):
                ss.page = "result"
                st.rerun()
            clear.button("Clear", on_click=clear_symptoms, disabled=not ss.chosen, width="stretch")

        st.caption("Or try an example")
        example_names = list(examples)
        for start in range(0, len(example_names), 3):
            buttons = st.columns(3)
            for button, name in zip(buttons, example_names[start:start + 3]):
                button.button(
                    name,
                    key=f"example_{name}",
                    on_click=load_example,
                    args=(name,),
                    width="stretch",
                )

    with right:
        st.markdown(
            '<div class="empty"><div class="icon">🔍</div><h3>Your result will appear here</h3>'
            '<div>Select the symptoms you have on the left and press <b>Analyse symptoms</b>. '
            'Your results will open on a separate screen.</div></div>',
            unsafe_allow_html=True,
        )
else:
    if not ss.chosen:
        ss.page = "select"
        st.rerun()

    with left:
        if st.button("← Back to symptoms", width="content"):
            ss.page = "select"
            st.rerun()
        with st.container(border=True):
            st.markdown('<div class="section-title">Your symptoms</div>', unsafe_allow_html=True)
            st.markdown(
                "".join(
                    f'<span class="symptom-chip">{escape(pretty_symptom(symptom))}</span>'
                    for symptom in ss.chosen
                ),
                unsafe_allow_html=True,
            )
            st.caption(f"{len(ss.chosen)} symptom(s) selected")

    with right:
        try:
            result = predict(ss.chosen)
        except ValueError as error:
            st.error(str(error))
            st.stop()

        urgency = result["urgency"]
        urgency_info = {
            2: ("Possible emergency", "Call your local emergency number or go to the nearest hospital now.",
                "#b91c1c"),
            1: ("See a doctor soon", "Book an appointment with a doctor within a day or two.", "#ea580c"),
            0: ("Routine", "Rest and self-care may be enough. See a doctor if symptoms persist or worsen.",
                "#16a34a"),
        }
        title, description, color = urgency_info[urgency]
        st.markdown(
            f'<div class="urgency" style="background:{color}12;border-color:{color}55">'
            f'<div class="title" style="color:{color}">🩺 {title}</div>'
            f'<div class="description">{description}</div></div>',
            unsafe_allow_html=True,
        )

        if result["inconclusive"]:
            st.markdown(
                f'<div class="low-confidence">The model is not confident '
                f'(top match {result["confidence"]:.0%}, below {ABSTAIN_BELOW:.0%}). '
                'Treat the list as weak hints and consult a doctor.</div>',
                unsafe_allow_html=True,
            )

        st.markdown('<div class="section-title">Most likely conditions</div>', unsafe_allow_html=True)
        cards = []
        for index, condition in enumerate(result["top"], start=1):
            tier_color = {2: "#b91c1c", 1: "#ea580c", 0: "#16a34a"}[condition["tier"]]
            percent = max(condition["prob"] * 100, 1.5)
            cards.append(
                f'<div class="condition"><div class="condition-row">'
                f'<span class="rank">{index}</span>'
                f'<span class="condition-name">{escape(condition["disease"])}</span>'
                f'<span class="tier" style="background:{tier_color}1a;color:{tier_color}">'
                f'{escape(TIER_NAMES[condition["tier"]])}</span>'
                f'<span class="condition-pct">{condition["prob"]:.0%}</span></div>'
                f'<div class="bar"><div class="bar-fill" '
                f'style="width:{percent:.1f}%;background:{tier_color}"></div></div></div>'
            )
        st.markdown("".join(cards), unsafe_allow_html=True)

        if result["follow_up"]:
            st.markdown("**Do you also have any of these?**")
            st.caption(", ".join(pretty_symptom(symptom) for symptom in result["follow_up"]))

        with st.expander("💡 Why this result?"):
            st.caption("How much the top match changes if each symptom is removed.")
            for symptom, change in result["why"]:
                st.write(f"- {pretty_symptom(symptom)}: {change:+.0%}")

        st.markdown('<div class="section-title">⬇ Download</div>', unsafe_allow_html=True)
        stamp = f"{datetime.now():%Y%m%d_%H%M}"
        row = result_row(ss.chosen, result)
        summary_col, csv_col = st.columns(2)
        summary_col.download_button(
            "Doctor-visit summary (printable)",
            summary_html(ss.chosen, result, bundle["name"]),
            file_name=f"symptom_summary_{stamp}.html",
            mime="text/html",
            width="stretch",
            help="Open the file in a browser and use Print → Save as PDF.",
            on_click="ignore",
        )
        csv_col.download_button(
            "This result (CSV)",
            to_csv([row]),
            file_name=f"triage_result_{stamp}.csv",
            mime="text/csv",
            width="stretch",
            on_click="ignore",
        )

with st.sidebar:
    st.markdown("#### 🚑 Emergency")
    st.markdown("Call your local emergency number or go to the nearest hospital for severe symptoms.")
    st.divider()
    with st.expander("About the model and its limits"):
        st.markdown(f"""
- Model: **{bundle['name']}**, trained on 304 unique symptom patterns (41 conditions, 132 symptoms).
- Urgency = highest level among the top match and any condition with probability ≥ {TAU:.0%}.
- The training data is a public, largely synthetic benchmark - results are **not clinically validated**.
- Nothing you select is stored or sent anywhere.
""")
