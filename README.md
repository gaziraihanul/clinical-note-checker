# Clinical Note Quality Checker

A REST API that performs AI-assisted quality and risk checks on physician clinical notes. Combines rule-based logic, LLM-generated explanations, and K-means patient clustering to help clinicians spot and fix documentation issues before they become clinical risks.

## What it does
- Accepts a structured clinical note as a JSON payload
- Runs 10 rule-based checks (dosage safety, documentation completeness, contraindications, allergy documentation)
- Sends triggered rules to an LLM for plain-English explanations and suggested fixes
- Uses K-means clustering to identify which group of similar patients the incoming patient resembles
- Tracks how often each rule triggers across all requests via a `/metrics` endpoint

## Tech stack
Python, FastAPI, Groq (LLaMA 3.1), scikit-learn, Pandas, Pydantic

## Run locally

1. Clone the repo
2. Create a virtual environment: `python -m venv venv`
3. Activate it: `source venv/bin/activate` (Mac) or `venv\Scripts\activate` (Windows)
4. Install dependencies: `pip install -r requirements.txt`
5. Create a `.env` file with your Groq API key: `GROQ_API_KEY=your-key-here`
6. Run the server: `uvicorn app:app --reload`
7. Open interactive docs at `http://127.0.0.1:8000/docs`

## Endpoints

`GET /` — health check

`POST /check` — run quality and risk check on a clinical note

`GET /metrics` — see how often each rule has triggered since the server started

## Example request

```json
{
  "patient_age": 82,
  "diagnosis": "Type 2 Diabetes",
  "medication": "Metformin",
  "dosage_mg": 2000,
  "notes": "",
  "has_allergies": true
}
```

## Example response

```json
{
  "risk_level": "high",
  "issues": [
    {
      "rule": "empty_notes",
      "explanation": "The clinical note is empty and does not contain relevant information about the patient's condition.",
      "suggestion": "Add a description of the patient's condition and any procedures performed."
    },
    {
      "rule": "high_dosage_elderly",
      "explanation": "2000mg Metformin is high for an 82-year-old and may increase risk of adverse effects.",
      "suggestion": "Consider reducing dosage to 1000mg or lower for elderly patients."
    }
  ],
  "similar_patients": {
    "cluster_id": 1,
    "similar_patient_count": 5,
    "avg_age": 65.0,
    "common_diagnosis": "Type 2 Diabetes",
    "common_medication": "Metformin",
    "avg_dosage_mg": 1200.0,
    "pct_with_empty_notes": 40.0
  },
  "rule_trigger_counts": {
    "empty_notes": 1,
    "high_dosage_elderly": 1,
    "allergy_not_documented_in_notes": 1
  }
}
```

## Rules implemented

| Rule | Description |
|---|---|
| `empty_notes` | Notes field is blank |
| `notes_too_short` | Notes under 10 characters |
| `missing_diagnosis` | Diagnosis field is blank |
| `high_dosage_elderly` | Metformin ≥2000mg for patients 75+ |
| `metformin_ckd_contraindication` | Metformin prescribed with Chronic Kidney Disease |
| `high_pediatric_dose` | Salbutamol ≥400mg for patients under 12 |
| `elderly_high_risk_undocumented` | Patient 88+ with empty notes |
| `allergy_not_documented_in_notes` | Allergies flagged but not mentioned in notes |
| `high_furosemide_elderly` | Furosemide ≥120mg for patients 75+ |
| `lisinopril_above_max_dose` | Lisinopril above 40mg maximum |