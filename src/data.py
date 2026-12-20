"""Data loading, cleaning and the (team-defined) urgency tiers."""
from pathlib import Path
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

# Raw labels contain typos / trailing spaces; map to clean display names.
LABEL_FIX = {
    "(vertigo) Paroymsal  Positional Vertigo": "Paroxysmal positional vertigo",
    "Peptic ulcer diseae": "Peptic ulcer disease",
    "Osteoarthristis": "Osteoarthritis",
    "Dimorphic hemmorhoids(piles)": "Hemorrhoids (piles)",
    "hepatitis A": "Hepatitis A",
}

# Urgency tiers are a TEAM ASSUMPTION used to study asymmetric errors
# (missing a serious illness is worse than over-warning). They are NOT clinical
# advice and should be reviewed by a medical professional before real use.
# 2 = emergency, 1 = see a doctor soon, 0 = routine / self-care first.
TIER_NAMES = {2: "Emergency", 1: "See a doctor soon", 0: "Routine"}
_EMERGENCY = {"Heart attack", "Paralysis (brain hemorrhage)", "Hypoglycemia"}
_URGENT = {
    "AIDS", "Alcoholic hepatitis", "Bronchial Asthma", "Chicken pox",
    "Chronic cholestasis", "Dengue", "Diabetes", "Drug Reaction",
    "Gastroenteritis", "Hepatitis A", "Hepatitis B", "Hepatitis C",
    "Hepatitis D", "Hepatitis E", "Hypertension", "Hyperthyroidism",
    "Jaundice", "Malaria", "Peptic ulcer disease", "Pneumonia",
    "Tuberculosis", "Typhoid", "Urinary tract infection",
}


def tier_of(disease: str) -> int:
    return 2 if disease in _EMERGENCY else 1 if disease in _URGENT else 0


def clean_label(s: str) -> str:
    s = s.strip()
    return LABEL_FIX.get(s, s)


def clean_columns(cols):
    out = []
    for c in cols:
        c = c.strip().replace(" ", "_")
        out.append(re.sub(r"_+", "_", c))
    return out


def pretty_symptom(s: str) -> str:
    return (s.replace("_", " ").replace("feets", "feet").replace("dischromic", "discoloured")
             .replace("diarrhoea", "diarrhoea").strip().capitalize())


def _load(name):
    df = pd.read_csv(DATA / name)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]  # empty trailing column
    df.columns = clean_columns(df.columns)
    df["prognosis"] = df["prognosis"].map(clean_label)
    return df


def load_raw():
    """(train_raw, test_raw) exactly as published (with duplicates)."""
    return _load("training_data.csv"), _load("test_data.csv")


def load_dedup():
    """Unique symptom-vector rows only: X (uint8), y (str), symptom names."""
    tr, _ = load_raw()
    u = tr.drop_duplicates().reset_index(drop=True)
    X = u.drop(columns="prognosis")
    return X.to_numpy(np.uint8), u["prognosis"].to_numpy(), list(X.columns)
