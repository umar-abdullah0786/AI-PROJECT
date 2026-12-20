"""Inference helpers (no UI code) - used by the Streamlit app and by the tests."""
from functools import lru_cache
import numpy as np, joblib
from .data import ROOT, TIER_NAMES

MODEL_PATH = ROOT / "models" / "final_model.joblib"
TAU = 0.10          # any condition with probability >= TAU can raise the urgency level
ABSTAIN_BELOW = 0.50  # below this top probability the app says "inconclusive"


@lru_cache(maxsize=1)
def load_bundle(path=str(MODEL_PATH)):
    return joblib.load(path)


def _vector(bundle, selected):
    names = bundle["symptoms"]
    if not selected:
        raise ValueError("Select at least one symptom.")
    unknown = [s for s in selected if s not in names]
    if unknown:
        raise ValueError(f"Unknown symptom(s): {unknown}")
    x = np.zeros((1, len(names)), np.uint8)
    for s in selected:
        x[0, names.index(s)] = 1
    return x


def predict(selected, top_k=3, bundle=None):
    """selected: list of symptom keys. Returns a dict with ranked conditions, urgency, confidence."""
    b = bundle or load_bundle()
    x = _vector(b, list(dict.fromkeys(selected)))
    model, classes, tiers = b["model"], b["classes"], np.array(b["tiers"])
    p = model.predict_proba(x)[0]
    order = np.argsort(-p)
    top = [{"disease": classes[i], "prob": float(p[i]), "tier": int(tiers[i])} for i in order[:top_k]]
    flagged = tiers[p >= TAU]
    urgency = int(max(tiers[order[0]], flagged.max() if flagged.size else 0))
    conf = float(p[order[0]])

    # model-agnostic explanation: drop one symptom at a time (occlusion)
    sel = list(dict.fromkeys(selected))
    why = []
    for s in sel:
        z = x.copy(); z[0, b["symptoms"].index(s)] = 0
        if z.sum() == 0:
            why.append((s, conf)); continue
        why.append((s, conf - float(model.predict_proba(z)[0][order[0]])))
    why.sort(key=lambda t: -t[1])

    # follow-up questions: symptoms typical of the leading candidates that were not reported
    score = (p[:, None] * b["profile"]).sum(0)
    names = b["symptoms"]
    follow = [names[j] for j in np.argsort(-score) if names[j] not in sel and score[j] > 0.05][:5]

    return {"top": top, "urgency": urgency, "urgency_name": TIER_NAMES[urgency],
            "confidence": conf, "inconclusive": conf < ABSTAIN_BELOW,
            "n_symptoms": len(sel), "why": why, "follow_up": follow}
