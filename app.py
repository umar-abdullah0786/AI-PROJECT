"""Streamlit UI - Symptom-based health triage assistant (ML only: no NLP, no speech)."""
import streamlit as st
from src.data import TIER_NAMES, pretty_symptom, load_dedup
from src.predict import load_bundle, predict, ABSTAIN_BELOW, TAU

st.set_page_config(page_title="Symptom Triage Assistant", page_icon="🩺", layout="centered")
bundle = load_bundle()
symptoms = bundle["symptoms"]

st.title("🩺 Symptom Triage Assistant")
st.caption("Machine-learning based preliminary guidance - Air University, Kamra Campus - AI Lab CCA")
st.warning("**Not a doctor.** This tool cannot diagnose or prescribe. It only suggests possible "
           "conditions from the symptoms you pick and tells you how soon to seek professional care.", icon="⚠️")

st.subheader("1. Select your symptoms")
chosen = st.multiselect("Search and pick every symptom you have (type to filter)", symptoms,
                        format_func=pretty_symptom, placeholder="e.g. headache, high fever, vomiting")
if chosen and len(chosen) < 3:
    st.info("Tip: the model was trained on cases with 3+ symptoms. Adding more makes the result more reliable.")

go = st.button("Analyse symptoms", type="primary", disabled=not chosen)
if go or st.session_state.get("last") == chosen and chosen:
    st.session_state["last"] = chosen
    try:
        r = predict(chosen)
    except ValueError as e:                      # error handling shown in the report
        st.error(str(e)); st.stop()

    st.subheader("2. Result")
    if r["urgency"] == 2:
        st.error("🚨 **Possible emergency.** Contact your local emergency number or go to the nearest "
                 "hospital now. Do not wait for more information from this app.")
    elif r["urgency"] == 1:
        st.warning("🟠 **See a doctor soon.** Book an appointment within a day or two.")
    else:
        st.success("🟢 **Routine.** Self-care and rest may be enough, but see a doctor if symptoms persist or worsen.")

    if r["inconclusive"]:
        st.info(f"The model is not confident (top match {r['confidence']:.0%} < {ABSTAIN_BELOW:.0%}). "
                "Treat the list below as weak hints and consult a doctor.")

    st.markdown("**Most likely conditions**")
    for t in r["top"]:
        c1, c2 = st.columns([3, 1])
        c1.write(f"**{t['disease']}** - {TIER_NAMES[t['tier']]}")
        c1.progress(min(max(t["prob"], 0.0), 1.0))
        c2.metric("Match", f"{t['prob']:.0%}", label_visibility="collapsed")

    with st.expander("Why this result? (effect of each symptom on the top match)"):
        for s, d in r["why"]:
            st.write(f"- {pretty_symptom(s)}: {d:+.0%}")
    if r["follow_up"]:
        st.markdown("**Do you also have any of these?** Adding them can sharpen the result:  \n" +
                    ", ".join(pretty_symptom(s) for s in r["follow_up"]))

with st.expander("About the model and its limits"):
    st.markdown(f"""
- Model: **{bundle['name']}** trained on 304 unique symptom patterns, 41 conditions, 132 symptoms.
- Urgency = highest level among the top match and any condition with probability ≥ {TAU:.0%} (safety-first rule).
- The training data is a public, largely synthetic benchmark - results are **not clinically validated**.
- Nothing you select is stored or sent anywhere.
""")
