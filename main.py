import json
import os
import pandas as pd
import numpy as np
import re
from openai import OpenAI
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from dotenv import load_dotenv

# Load API key from .env file instead of hardcoding it
load_dotenv()

client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

# ── MOCK DATASET ──────────────────────────────────────────────────────────────
# 25 synthetic patient records. In a real system this would come from a database.

records = [
    {"patient_age": 82, "diagnosis": "Type 2 Diabetes",       "medication": "Metformin",   "dosage_mg": 2000, "notes": "",                                      "has_allergies": False},
    {"patient_age": 75, "diagnosis": "Type 2 Diabetes",       "medication": "Metformin",   "dosage_mg": 1500, "notes": "Patient stable, reviewed labs.",          "has_allergies": False},
    {"patient_age": 60, "diagnosis": "Type 2 Diabetes",       "medication": "Metformin",   "dosage_mg": 1000, "notes": "HbA1c improving, continue current dose.", "has_allergies": True},
    {"patient_age": 45, "diagnosis": "Type 2 Diabetes",       "medication": "Metformin",   "dosage_mg": 500,  "notes": "Newly diagnosed, starting low dose.",     "has_allergies": False},
    {"patient_age": 55, "diagnosis": "Type 2 Diabetes",       "medication": "Insulin",     "dosage_mg": 20,   "notes": "Switched from oral medication.",          "has_allergies": False},
    {"patient_age": 70, "diagnosis": "Hypertension",          "medication": "Lisinopril",  "dosage_mg": 40,   "notes": "BP well controlled.",                    "has_allergies": False},
    {"patient_age": 68, "diagnosis": "Hypertension",          "medication": "Lisinopril",  "dosage_mg": 20,   "notes": "",                                      "has_allergies": True},
    {"patient_age": 52, "diagnosis": "Hypertension",          "medication": "Lisinopril",  "dosage_mg": 10,   "notes": "First visit, mild hypertension.",         "has_allergies": False},
    {"patient_age": 80, "diagnosis": "Hypertension",          "medication": "Amlodipine",  "dosage_mg": 10,   "notes": "Tolerating well.",                       "has_allergies": False},
    {"patient_age": 88, "diagnosis": "Hypertension",          "medication": "Amlodipine",  "dosage_mg": 10,   "notes": "",                                      "has_allergies": False},
    {"patient_age": 35, "diagnosis": "Asthma",                "medication": "Salbutamol",  "dosage_mg": 100,  "notes": "Mild intermittent asthma, PRN use.",      "has_allergies": True},
    {"patient_age": 28, "diagnosis": "Asthma",                "medication": "Salbutamol",  "dosage_mg": 200,  "notes": "",                                      "has_allergies": False},
    {"patient_age": 42, "diagnosis": "Asthma",                "medication": "Salbutamol",  "dosage_mg": 100,  "notes": "Seasonal flare, reviewed inhaler use.",   "has_allergies": True},
    {"patient_age": 10, "diagnosis": "Asthma",                "medication": "Salbutamol",  "dosage_mg": 200,  "notes": "Pediatric patient, guardian present.",    "has_allergies": False},
    {"patient_age": 7,  "diagnosis": "Asthma",                "medication": "Salbutamol",  "dosage_mg": 400,  "notes": "",                                      "has_allergies": False},
    {"patient_age": 77, "diagnosis": "Heart Failure",         "medication": "Furosemide",  "dosage_mg": 80,   "notes": "Fluid retention improving.",              "has_allergies": False},
    {"patient_age": 83, "diagnosis": "Heart Failure",         "medication": "Furosemide",  "dosage_mg": 120,  "notes": "",                                      "has_allergies": True},
    {"patient_age": 65, "diagnosis": "Heart Failure",         "medication": "Furosemide",  "dosage_mg": 40,   "notes": "Stable, follow up in 4 weeks.",           "has_allergies": False},
    {"patient_age": 71, "diagnosis": "Heart Failure",         "medication": "Furosemide",  "dosage_mg": 80,   "notes": "Weight stable, no new symptoms.",        "has_allergies": False},
    {"patient_age": 90, "diagnosis": "Heart Failure",         "medication": "Furosemide",  "dosage_mg": 120,  "notes": "",                                      "has_allergies": False},
    {"patient_age": 58, "diagnosis": "Chronic Kidney Disease","medication": "Lisinopril",  "dosage_mg": 5,    "notes": "eGFR stable, monitoring closely.",        "has_allergies": False},
    {"patient_age": 63, "diagnosis": "Chronic Kidney Disease","medication": "Metformin",   "dosage_mg": 1000, "notes": "",                                      "has_allergies": False},
    {"patient_age": 74, "diagnosis": "Chronic Kidney Disease","medication": "Furosemide",  "dosage_mg": 40,   "notes": "Managing fluid balance.",                 "has_allergies": True},
    {"patient_age": 55, "diagnosis": "Chronic Kidney Disease","medication": "Amlodipine",  "dosage_mg": 5,    "notes": "BP target not yet reached.",              "has_allergies": False},
    {"patient_age": 69, "diagnosis": "Chronic Kidney Disease","medication": "Lisinopril",  "dosage_mg": 10,   "notes": "Reviewed labs, creatinine rising.",       "has_allergies": False},
]

df = pd.DataFrame(records)


# ── RULES ─────────────────────────────────────────────────────────────────────

def run_rules(note: dict) -> list:
    """
    Checks a clinical note against all rules.
    Returns a list of triggered rule names.
    """
    triggered = []

    # 1. Empty notes field
    if not note.get("notes", "").strip():
        triggered.append("empty_notes")

    # 2. Notes too short to be meaningful (under 10 characters)
    elif len(note.get("notes", "").strip()) < 10:
        triggered.append("notes_too_short")

    # 3. Missing diagnosis
    if not note.get("diagnosis", "").strip():
        triggered.append("missing_diagnosis")

    # 4. High Metformin dosage in elderly patients
    if (note.get("medication") == "Metformin"
            and note.get("dosage_mg", 0) >= 2000
            and note.get("patient_age", 0) >= 75):
        triggered.append("high_dosage_elderly")

    # 5. Metformin in CKD patients — contraindicated
    if (note.get("medication") == "Metformin"
            and note.get("diagnosis") == "Chronic Kidney Disease"):
        triggered.append("metformin_ckd_contraindication")

    # 6. High Salbutamol dosage in pediatric patients (under 12)
    if (note.get("medication") == "Salbutamol"
            and note.get("dosage_mg", 0) >= 400
            and note.get("patient_age", 0) <= 12):
        triggered.append("high_pediatric_dose")

    # 7. Very elderly patient (88+) with no notes — higher documentation standard
    if note.get("patient_age", 0) >= 88 and not note.get("notes", "").strip():
        triggered.append("elderly_high_risk_undocumented")

    # 8. Known allergies but no mention in notes
    if (note.get("has_allergies")
            and "allerg" not in note.get("notes", "").lower()):
        triggered.append("allergy_not_documented_in_notes")

    # 9. High Furosemide dose in elderly — risk of electrolyte imbalance
    if (note.get("medication") == "Furosemide"
            and note.get("dosage_mg", 0) >= 120
            and note.get("patient_age", 0) >= 75):
        triggered.append("high_furosemide_elderly")

    # 10. Lisinopril dosage above recommended maximum (40mg)
    if (note.get("medication") == "Lisinopril"
            and note.get("dosage_mg", 0) > 40):
        triggered.append("lisinopril_above_max_dose")

    return triggered


# ── LLM EXPLANATION ───────────────────────────────────────────────────────────

def explain_issues(note: dict, triggered_rules: list) -> list:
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
{json.dumps(note, indent=2)}

For each triggered rule return a JSON array where each item has:
- "rule": the rule name
- "explanation": one sentence explaining the clinical issue in plain English
- "suggestion": one sentence telling the physician how to fix it

Return ONLY the JSON array, nothing else."""
            }
        ]
    )

    raw = response.choices[0].message.content.strip()
    raw = re.sub(r"```json|```", "", raw).strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # If the LLM still returns bad JSON, retry once with a stricter prompt
        response2 = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {
                    "role": "user",
                    "content": f"Fix this broken JSON and return only valid JSON, nothing else:\n{raw}"
                }
            ]
        )
        raw2 = re.sub(r"```json|```", "", response2.choices[0].message.content.strip()).strip()
        return json.loads(raw2)






# ── CLUSTERING ────────────────────────────────────────────────────────────────

# Encode the dataset once so we can reuse it for every new note
def prepare_dataset(df: pd.DataFrame):
    """
    Converts the mock dataset into numeric features for K-means.
    K-means only works on numbers, so we encode categorical fields.
    """
    features = df[["patient_age", "diagnosis", "medication", "dosage_mg", "has_allergies"]].copy()

    # Encode diagnosis and medication as numbers
    le_diagnosis = LabelEncoder()
    le_medication = LabelEncoder()
    features["diagnosis_enc"] = le_diagnosis.fit_transform(features["diagnosis"])
    features["medication_enc"] = le_medication.fit_transform(features["medication"])
    features["has_allergies"] = features["has_allergies"].astype(int)

    numeric = features[["patient_age", "diagnosis_enc", "medication_enc", "dosage_mg", "has_allergies"]]

    # Standardize so age and dosage don't dominate just because they're larger numbers
    scaler = StandardScaler()
    scaled = scaler.fit_transform(numeric)

    return scaled, scaler, le_diagnosis, le_medication


def find_similar_patients(note: dict, df: pd.DataFrame, n_clusters: int = 4) -> dict:
    """
    Fits K-means on the dataset, assigns the new note to a cluster,
    and returns a summary of similar patients in that cluster.
    """
    scaled, scaler, le_diag, le_med = prepare_dataset(df)

    # Fit K-means on the dataset
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(scaled)

    # Encode the incoming note the same way
    try:
        note_diagnosis_enc = le_diag.transform([note["diagnosis"]])[0]
    except ValueError:
        note_diagnosis_enc = -1  # Unknown diagnosis not in training data

    try:
        note_medication_enc = le_med.transform([note["medication"]])[0]
    except ValueError:
        note_medication_enc = -1

    note_features = np.array([[
        note["patient_age"],
        note_diagnosis_enc,
        note_medication_enc,
        note["dosage_mg"],
        int(note.get("has_allergies", False))
    ]])

    note_scaled = scaler.transform(note_features)
    note_cluster = kmeans.predict(note_scaled)[0]

    # Summarise the cluster this note belongs to
    cluster_members = df[df["cluster"] == note_cluster]

    summary = {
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

    return summary




# ── TEST ──────────────────────────────────────────────────────────────────────

test_note = {
    "patient_age": 82,
    "diagnosis": "Type 2 Diabetes",
    "medication": "Metformin",
    "dosage_mg": 2000,
    "notes": "",
    "has_allergies": True
}

triggered = run_rules(test_note)
print("Triggered rules:", triggered)

issues = explain_issues(test_note, triggered)
print("\nIssues:")
for issue in issues:
    print(f"  [{issue['rule']}] {issue['explanation']}")
    print(f"  → {issue['suggestion']}")
    print()

cluster_info = find_similar_patients(test_note, df)
print("Similar patient cluster:")
for key, value in cluster_info.items():
    print(f"  {key}: {value}")