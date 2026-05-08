import json
import re
import os
import numpy as np
import pandas as pd
from collections import defaultdict
from openai import OpenAI
from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from dotenv import load_dotenv

# Load API key from .env file instead of hardcoding it
load_dotenv()

app = FastAPI()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

# Tracks how often each rule triggers across all requests
rule_counts = defaultdict(int)

# ── MOCK DATASET ──────────────────────────────────────────────────────────────

records = [
    {"patient_age": 82, "diagnosis": "Type 2 Diabetes",        "medication": "Metformin",  "dosage_mg": 2000, "notes": "",                                      "has_allergies": False},
    {"patient_age": 75, "diagnosis": "Type 2 Diabetes",        "medication": "Metformin",  "dosage_mg": 1500, "notes": "Patient stable, reviewed labs.",          "has_allergies": False},
    {"patient_age": 60, "diagnosis": "Type 2 Diabetes",        "medication": "Metformin",  "dosage_mg": 1000, "notes": "HbA1c improving, continue current dose.", "has_allergies": True},
    {"patient_age": 45, "diagnosis": "Type 2 Diabetes",        "medication": "Metformin",  "dosage_mg": 500,  "notes": "Newly diagnosed, starting low dose.",     "has_allergies": False},
    {"patient_age": 55, "diagnosis": "Type 2 Diabetes",        "medication": "Insulin",    "dosage_mg": 20,   "notes": "Switched from oral medication.",          "has_allergies": False},
    {"patient_age": 70, "diagnosis": "Hypertension",           "medication": "Lisinopril", "dosage_mg": 40,   "notes": "BP well controlled.",                    "has_allergies": False},
    {"patient_age": 68, "diagnosis": "Hypertension",           "medication": "Lisinopril", "dosage_mg": 20,   "notes": "",                                      "has_allergies": True},
    {"patient_age": 52, "diagnosis": "Hypertension",           "medication": "Lisinopril", "dosage_mg": 10,   "notes": "First visit, mild hypertension.",         "has_allergies": False},
    {"patient_age": 80, "diagnosis": "Hypertension",           "medication": "Amlodipine", "dosage_mg": 10,   "notes": "Tolerating well.",                       "has_allergies": False},
    {"patient_age": 88, "diagnosis": "Hypertension",           "medication": "Amlodipine", "dosage_mg": 10,   "notes": "",                                      "has_allergies": False},
    {"patient_age": 35, "diagnosis": "Asthma",                 "medication": "Salbutamol", "dosage_mg": 100,  "notes": "Mild intermittent asthma, PRN use.",      "has_allergies": True},
    {"patient_age": 28, "diagnosis": "Asthma",                 "medication": "Salbutamol", "dosage_mg": 200,  "notes": "",                                      "has_allergies": False},
    {"patient_age": 42, "diagnosis": "Asthma",                 "medication": "Salbutamol", "dosage_mg": 100,  "notes": "Seasonal flare, reviewed inhaler use.",   "has_allergies": True},
    {"patient_age": 10, "diagnosis": "Asthma",                 "medication": "Salbutamol", "dosage_mg": 200,  "notes": "Pediatric patient, guardian present.",    "has_allergies": False},
    {"patient_age": 7,  "diagnosis": "Asthma",                 "medication": "Salbutamol", "dosage_mg": 400,  "notes": "",                                      "has_allergies": False},
    {"patient_age": 77, "diagnosis": "Heart Failure",          "medication": "Furosemide", "dosage_mg": 80,   "notes": "Fluid retention improving.",              "has_allergies": False},
    {"patient_age": 83, "diagnosis": "Heart Failure",          "medication": "Furosemide", "dosage_mg": 120,  "notes": "",                                      "has_allergies": True},
    {"patient_age": 65, "diagnosis": "Heart Failure",          "medication": "Furosemide", "dosage_mg": 40,   "notes": "Stable, follow up in 4 weeks.",           "has_allergies": False},
    {"patient_age": 71, "diagnosis": "Heart Failure",          "medication": "Furosemide", "dosage_mg": 80,   "notes": "Weight stable, no new symptoms.",        "has_allergies": False},
    {"patient_age": 90, "diagnosis": "Heart Failure",          "medication": "Furosemide", "dosage_mg": 120,  "notes": "",                                      "has_allergies": False},
    {"patient_age": 58, "diagnosis": "Chronic Kidney Disease", "medication": "Lisinopril", "dosage_mg": 5,    "notes": "eGFR stable, monitoring closely.",        "has_allergies": False},
    {"patient_age": 63, "diagnosis": "Chronic Kidney Disease", "medication": "Metformin",  "dosage_mg": 1000, "notes": "",                                      "has_allergies": False},
    {"patient_age": 74, "diagnosis": "Chronic Kidney Disease", "medication": "Furosemide", "dosage_mg": 40,   "notes": "Managing fluid balance.",                 "has_allergies": True},
    {"patient_age": 55, "diagnosis": "Chronic Kidney Disease", "medication": "Amlodipine", "dosage_mg": 5,    "notes": "BP target not yet reached.",              "has_allergies": False},
    {"patient_age": 69, "diagnosis": "Chronic Kidney Disease", "medication": "Lisinopril", "dosage_mg": 10,   "notes": "Reviewed labs, creatinine rising.",       "has_allergies": False},
]

df = pd.DataFrame(records)

# ── SCHEMA ────────────────────────────────────────────────────────────────────

class ClinicalNote(BaseModel):
    patient_age: int
    diagnosis: str
    medication: str
    dosage_mg: int
    notes: str
    has_allergies: bool

# ── RULES ─────────────────────────────────────────────────────────────────────

def run_rules(note: ClinicalNote) -> list:
    triggered = []

    if not note.notes.strip():
        triggered.append("empty_notes")
    elif len(note.notes.strip()) < 10:
        triggered.append("notes_too_short")

    if not note.diagnosis.strip():
        triggered.append("missing_diagnosis")

    if note.medication == "Metformin" and note.dosage_mg >= 2000 and note.patient_age >= 75:
        triggered.append("high_dosage_elderly")

    if note.medication == "Metformin" and note.diagnosis == "Chronic Kidney Disease":
        triggered.append("metformin_ckd_contraindication")

    if note.medication == "Salbutamol" and note.dosage_mg >= 400 and note.patient_age <= 12:
        triggered.append("high_pediatric_dose")

    if note.patient_age >= 88 and not note.notes.strip():
        triggered.append("elderly_high_risk_undocumented")

    if note.has_allergies and "allerg" not in note.notes.lower():
        triggered.append("allergy_not_documented_in_notes")

    if note.medication == "Furosemide" and note.dosage_mg >= 120 and note.patient_age >= 75:
        triggered.append("high_furosemide_elderly")

    if note.medication == "Lisinopril" and note.dosage_mg > 40:
        triggered.append("lisinopril_above_max_dose")

    return triggered

# ── LLM EXPLANATION ───────────────────────────────────────────────────────────

def explain_issues(note: ClinicalNote, triggered_rules: list) -> list:
    if not triggered_rules:
        return []

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "user",
                "content": f"""You are a clinical documentation assistant. A physician submitted a note that failed these quality checks:

Rules triggered: {triggered_rules}

Clinical note:
{json.dumps(note.model_dump(), indent=2)}

For each triggered rule return a JSON array where each item has:
- "rule": the rule name
- "explanation": one sentence explaining the clinical issue in plain English
- "suggestion": one sentence telling the physician how to fix it

Return ONLY the JSON array, nothing else."""
            }
        ]
    )

    raw = re.sub(r"```json|```", "", response.choices[0].message.content.strip()).strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        response2 = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": f"Fix this broken JSON and return only valid JSON, nothing else:\n{raw}"}]
        )
        raw2 = re.sub(r"```json|```", "", response2.choices[0].message.content.strip()).strip()
        return json.loads(raw2)

# ── CLUSTERING ────────────────────────────────────────────────────────────────

def find_similar_patients(note: ClinicalNote, df: pd.DataFrame, n_clusters: int = 4) -> dict:
    features = df[["patient_age", "diagnosis", "medication", "dosage_mg", "has_allergies"]].copy()

    le_diagnosis = LabelEncoder()
    le_medication = LabelEncoder()
    features["diagnosis_enc"] = le_diagnosis.fit_transform(features["diagnosis"])
    features["medication_enc"] = le_medication.fit_transform(features["medication"])
    features["has_allergies"] = features["has_allergies"].astype(int)

    numeric = features[["patient_age", "diagnosis_enc", "medication_enc", "dosage_mg", "has_allergies"]]
    scaler = StandardScaler()
    scaled = scaler.fit_transform(numeric)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(scaled)

    try:
        note_diag_enc = le_diagnosis.transform([note.diagnosis])[0]
    except ValueError:
        note_diag_enc = -1

    try:
        note_med_enc = le_medication.transform([note.medication])[0]
    except ValueError:
        note_med_enc = -1

    note_features = np.array([[
        note.patient_age,
        note_diag_enc,
        note_med_enc,
        note.dosage_mg,
        int(note.has_allergies)
    ]])

    note_cluster = kmeans.predict(scaler.transform(note_features))[0]
    cluster_members = df[df["cluster"] == note_cluster]

    return {
        "cluster_id": int(note_cluster),
        "similar_patient_count": len(cluster_members),
        "avg_age": round(cluster_members["patient_age"].mean(), 1),
        "common_diagnosis": cluster_members["diagnosis"].mode()[0],
        "common_medication": cluster_members["medication"].mode()[0],
        "avg_dosage_mg": round(cluster_members["dosage_mg"].mean(), 1),
        "pct_with_empty_notes": round(
            (cluster_members["notes"].str.strip() == "").mean() * 100, 1
        ),
    }

# ── ENDPOINTS ─────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "running"}


@app.post("/check")
def check_note(note: ClinicalNote):
    triggered = run_rules(note)

    for rule in triggered:
        rule_counts[rule] += 1

    issues = explain_issues(note, triggered)
    cluster_info = find_similar_patients(note, df)

    return {
        "risk_level": "high" if len(triggered) >= 2 else "medium" if len(triggered) == 1 else "clear",
        "issues": issues,
        "similar_patients": cluster_info,
        "rule_trigger_counts": dict(rule_counts)
    }


@app.get("/metrics")
def get_metrics():
    """Returns how often each rule has triggered since the server started."""
    return {"rule_trigger_counts": dict(rule_counts)}