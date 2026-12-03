"""Shared code for training and the app, so both build model inputs the same way."""
import pickle

import pandas as pd

# Column order the model is trained on. The app never builds a plain list;
# it builds a dict and this module puts the values in this order.
FEATURES = [
    "CGPA",
    "Internships",
    "Projects",
    "Workshops/Certifications",
    "AptitudeTestScore",
    "SoftSkillsRating",
    "ExtracurricularActivities",
    "PlacementTraining",
    "SSC_Marks",
    "HSC_Marks",
]
TARGET = "PlacementStatus"
YES_NO = ["ExtracurricularActivities", "PlacementTraining"]

MODEL_PATH = "model/final_model.pkl"


def load_data(path="data/placementdata.csv"):
    df = pd.read_csv(path)
    for c in YES_NO:
        df[c] = df[c].map({"Yes": 1, "No": 0})
    df[TARGET] = df[TARGET].map({"Placed": 1, "NotPlaced": 0})
    return df


def to_frame(student: dict) -> pd.DataFrame:
    """One student (dict) -> one-row DataFrame in training column order.
    Raises KeyError if a feature is missing, so a wrong form fails loudly."""
    row = {f: student[f] for f in FEATURES}
    for c in YES_NO:
        v = row[c]
        if isinstance(v, str):
            row[c] = 1 if v.strip().lower() == "yes" else 0
    return pd.DataFrame([row], columns=FEATURES).astype(float)


def load_bundle(path=MODEL_PATH):
    with open(path, "rb") as f:
        return pickle.load(f)


def predict(bundle, student: dict) -> float:
    """Probability of getting placed, 0..1."""
    return float(bundle["model"].predict_proba(to_frame(student))[0, 1])


def out_of_range(bundle, student: dict):
    """Features whose value lies outside what the training data covered."""
    msgs = []
    for f, (lo, hi) in bundle["ranges"].items():
        v = float(to_frame(student)[f].iloc[0])
        if v < lo or v > hi:
            msgs.append((f, v, lo, hi))
    return msgs


def what_if(bundle, student: dict):
    """Change in probability for a few realistic improvements."""
    base = predict(bundle, student)
    steps = [
        ("1 aur internship", "Internships", 1),
        ("1 aur project", "Projects", 1),
        ("1 aur certification", "Workshops/Certifications", 1),
        ("Aptitude score +10", "AptitudeTestScore", 10),
        ("Placement training join karo", "PlacementTraining", None),
    ]
    out = []
    for label, f, d in steps:
        s = dict(student)
        if d is None:
            if str(s[f]).lower() in ("1", "yes"):
                continue
            s[f] = 1
        else:
            s[f] = float(s[f]) + d
        out.append((label, predict(bundle, s) - base))
    return sorted(out, key=lambda x: -x[1])
