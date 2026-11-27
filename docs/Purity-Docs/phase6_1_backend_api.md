# Phase 6.1 – Flask API Foundation and Model Inference Integration Documentation

**Project:** Purity – Water Quality Classification and Potability Prediction System  
**Academic Context:** Tribhuvan University, BCA 8th Semester, Project III  
**Module:** Backend REST API & Inference Engine  
**Status:** Completed, Verified, and Tested  
**Date:** November 2026  

---

## 1. Backend Architecture

The backend is structured as a modular, lightweight Flask RESTful service designed to serve predictions from the finalized, custom-built machine learning algorithms without relying on third-party ML frameworks (`sklearn`, `scipy`, `seaborn`, `tensorflow`, `pytorch`, `joblib`).

```text
backend/
├── app/
│   ├── __init__.py          # Application Factory (create_app), CORS, error handlers
│   ├── config.py            # Environment-aware configuration (Dev, Test, Prod)
│   ├── routes/
│   │   ├── __init__.py      # Blueprint aggregation under /api prefix
│   │   ├── health.py        # GET /api/health (Readiness and liveness)
│   │   ├── model_info.py    # GET /api/models (Sanitized metadata & schema)
│   │   └── prediction.py    # POST /api/predict (9-feature validation & inference)
│   ├── services/
│   │   ├── __init__.py
│   │   └── model_service.py # Thread-safe singleton model loader and inference engine
│   └── utils/
│       ├── __init__.py
│       └── validation.py    # Canonical 9-feature schema & data-type validation
├── tests/
│   ├── __init__.py
│   └── test_api.py          # Comprehensive 21-test API test suite
├── .env.example             # Clean configuration template
└── run.py                   # Development server entrypoint
```

### Architectural Principles:
1. **Separation of Concerns:** Route handlers remain thin, delegating schema validation to `validation.py` and ML execution to `model_service.py`.
2. **Singleton Model Loading:** The three finalized models and preprocessing objects are loaded **once** at server startup. Reloading the 100-tree Random Forest graph (~59 MB) on each HTTP request is completely avoided, allowing inference requests to execute directly against the in-memory model instances.
3. **Immutability & Safety:** Serialized JSON model files in `models/final/` are strictly read-only during inference; no fitting, updating, or data mutation occurs at runtime.
4. **Security & Information Isolation:** Internal model weights, tree node splits, dual coefficients, support vectors, and host filesystem paths are never exposed through API responses.

---

## 2. API Endpoints Summary

| HTTP Method | Route | Description | Success Code | Error Codes |
|:---|:---|:---|:---:|:---:|
| `GET` | `/api/health` | Backend and model service health check | `200 OK` | `503 Service Unavailable` |
| `GET` | `/api/models` | Finalized models metadata and feature schema | `200 OK` | `503 Service Unavailable` |
| `POST` | `/api/predict` | Multimodel water potability prediction | `200 OK` | `400 Bad Request`, `503 Service Unavailable`, `500 Server Error` |

---

## 3. Nine-Feature Input Contract

Every prediction request must supply the **canonical nine physicochemical parameters** established during exploratory data analysis (Phase 2):

| # | Feature Name | Expected Type | Description |
|:---:|:---|:---:|:---|
| 1 | `ph` | Numeric / Null | Acidity / alkalinity measure ($0.0 - 14.0$) |
| 2 | `Hardness` | Numeric / Null | Calcium and magnesium concentration ($\text{mg/L}$) |
| 3 | `Solids` | Numeric / Null | Total dissolved solids – TDS ($\text{ppm}$) |
| 4 | `Chloramines` | Numeric / Null | Residual disinfectant concentration ($\text{ppm}$) |
| 5 | `Sulfate` | Numeric / Null | Dissolved sulfate mineral concentration ($\text{mg/L}$) |
| 6 | `Conductivity` | Numeric / Null | Electrical conductivity ($\mu\text{S/cm}$) |
| 7 | `Organic_carbon` | Numeric / Null | Total organic carbon – TOC ($\text{mg/L}$) |
| 8 | `Trihalomethanes` | Numeric / Null | Disinfection by-products concentration ($\mu\text{g/L}$) |
| 9 | `Turbidity` | Numeric / Null | Measure of water clarity ($\text{NTU}$) |

### Validation Rules:
- **Exact Key Names:** Keys are case-sensitive (`ph`, `Hardness`, `Solids`, `Chloramines`, `Sulfate`, `Conductivity`, `Organic_carbon`, `Trihalomethanes`, `Turbidity`). Any missing or extra keys result in `HTTP 400 Bad Request`.
- **Numeric Types:** Values must be standard integer or floating-point numbers.
- **Strict Boolean Rejection:** Booleans (`true`, `false`) are explicitly rejected with `HTTP 400`.
- **Strict Non-Finite Rejection:** Infinite values (`inf`, `-inf`) and string representations (`"NaN"`, `"null"`) are strictly rejected.

---

## 4. Missing-Value Handling

The Purity training pipeline employed **Mean Imputation** fitted strictly on the 2,620 outer training records.

For incoming client predictions:
- A parameter measurement may be omitted or unmeasured by supplying `null` (or an empty string `""`).
- **All 9 keys must remain present** in the JSON object, but values may be `null`.
- The API maps `null` / `""` to `np.nan` and applies the **frozen training-derived imputation means**:
  - `ph`: $7.09502$
  - `Hardness`: $196.69840$
  - `Solids`: $22006.04459$
  - `Chloramines`: $7.10602$
  - `Sulfate`: $333.81904$
  - `Conductivity`: $426.13632$
  - `Organic_carbon`: $14.27130$
  - `Trihalomethanes`: $66.66890$
  - `Turbidity`: $3.96744$
- **No Test-Time Re-Fitting:** The imputer and scaler never recalculate means or variances from incoming requests; they apply the frozen moments loaded from `models/final/preprocessing.json`.

---

## 5. Model Loading and Inference Workflow

```
[Client Request: POST /api/predict]
               │
               ▼
   [Validation: validation.py]
   ├── Check JSON body structure
   ├── Enforce 9 canonical feature keys
   ├── Reject booleans / non-numerics
   └── Map nulls to np.nan
               │
               ▼ (Single-row DataFrame X)
 [ModelService: model_service.py (Singleton)]
   │
   ├── 1. Apply Frozen Mean Imputation (X_imp = imputer.transform(X))
   │
   ├── 2. Apply Frozen Standard Scaling (X_proc = scaler.transform(X_imp))
   │
   ├── 3. Logistic Regression (LR-2)
   │      ├── Predict probability: σ(X_proc · w + b)
   │      └── Predict class: prob >= 0.50 -> 1, else 0
   │
   ├── 4. Support Vector Machine (SVM-3)
   │      ├── Compute decision margin: f(x) = Σ α_i y_i K(x_i, x) + b
   │      └── Predict class: f(x) >= 0 -> 1, else 0
   │
   └── 5. Random Forest (RF-Base)
          ├── Compute vote proportion: (1/B) Σ I(tree_b(x) == 1)
          └── Predict class: majority vote {0, 1}
               │
               ▼
[Structured Multi-Model JSON Response]
```

---

## 6. Meaning of Model Outputs

The API intentionally presents independent predictions from each model candidate rather than an artificial ensemble:

### 1. Logistic Regression (`LR-2`)
- **`predicted_class`:** `0` (Non-potable) or `1` (Potable).
- **`estimated_probability_class_1`:** Sigmoid output $\sigma(z) \in [0.0, 1.0]$.
- **Interpretation:** Represents the linear model's estimated probability of potability. It is **uncalibrated** and reflects the model's logistic loss minimization.

### 2. Support Vector Machine (`SVM-3`)
- **`predicted_class`:** `0` (Non-potable) or `1` (Potable).
- **`decision_score`:** Raw continuous decision score (margin) computed via the kernel expansion $f(\mathbf{x}) = \sum_{i=1}^{N_{\text{sv}}} \alpha_i y_i K(\mathbf{x}_i, \mathbf{x}) + b$.
- **Interpretation:** **Not a probability** and not a geometric distance to the hyperplane. It represents the uncalibrated dual evaluation margin. The classification decision follows the established rule: $\text{score} \ge 0.0$ predicts potable (Class 1); $\text{score} < 0.0$ predicts non-potable (Class 0).

### 3. Random Forest (`RF-Base`)
- **`predicted_class`:** `0` (Non-potable) or `1` (Potable).
- **`class_1_vote_proportion`:** Proportion of the 100 constituent decision trees voting for potable ($[0.0, 1.0]$).
- **Interpretation:** An empirical voting frequency across the ensemble, **not a calibrated Bayesian probability**.

---

## 7. HTTP Status Codes and Error Schema

All error responses strictly return a unified JSON schema:

```json
{
  "success": false,
  "error": {
    "code": "ERROR_CODE_STRING",
    "message": "Human-readable explanation of error.",
    "details": {
      "field_name": "Specific field error description."
    }
  }
}
```

| HTTP Status | Error Code | Trigger Condition |
|:---:|:---|:---|
| `400` | `INVALID_JSON_BODY` | Request body is empty or malformed JSON. |
| `400` | `MISSING_FEATURES_OBJECT` | Missing top-level `"features"` key. |
| `400` | `INVALID_FEATURES_STRUCTURE` | `"features"` is not a JSON dictionary. |
| `400` | `INVALID_FEATURE_KEYS` | Missing, unexpected, or misspelled feature keys. |
| `400` | `INVALID_FEATURE_VALUES` | Booleans, non-numeric strings, or infinite values. |
| `405` | `METHOD_NOT_ALLOWED` | Wrong HTTP method used on an endpoint (e.g. GET `/api/predict`). |
| `404` | `NOT_FOUND` | Requesting an unmapped URL path. |
| `503` | `MODEL_SERVICE_UNAVAILABLE` | Model artifacts missing, corrupted, or uninitialized. |
| `500` | `INTERNAL_SERVER_ERROR` | Unhandled server exception during request processing. |

---

## 8. Practical Request Examples

### Example 1: Multimodel Prediction (`POST /api/predict`)

#### Request:
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "ph": 7.2,
      "Hardness": 180.0,
      "Solids": 18500.0,
      "Chloramines": 6.8,
      "Sulfate": 310.0,
      "Conductivity": 420.0,
      "Organic_carbon": 12.5,
      "Trihalomethanes": 62.0,
      "Turbidity": 3.2
    }
  }'
```

#### Success Response (`200 OK`):
```json
{
  "success": true,
  "results": {
    "logistic_regression": {
      "model_name": "Logistic Regression",
      "predicted_class": 0,
      "predicted_label": "Non-potable",
      "estimated_probability_class_1": 0.38421
    },
    "svm": {
      "model_name": "Support Vector Machine",
      "predicted_class": 0,
      "predicted_label": "Non-potable",
      "decision_score": -0.21953
    },
    "random_forest": {
      "model_name": "Random Forest",
      "predicted_class": 0,
      "predicted_label": "Non-potable",
      "class_1_vote_proportion": 0.41
    }
  }
}
```

---

### Example 2: Prediction with Missing Parameters (`POST /api/predict`)

#### Request:
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "ph": null,
      "Hardness": 195.0,
      "Solids": 21000.0,
      "Chloramines": "",
      "Sulfate": null,
      "Conductivity": 430.0,
      "Organic_carbon": 14.0,
      "Trihalomethanes": 65.0,
      "Turbidity": 3.8
    }
  }'
```

#### Success Response (`200 OK`):
```json
{
  "success": true,
  "results": {
    "logistic_regression": {
      "model_name": "Logistic Regression",
      "predicted_class": 0,
      "predicted_label": "Non-potable",
      "estimated_probability_class_1": 0.38914
    },
    "svm": {
      "model_name": "Support Vector Machine",
      "predicted_class": 0,
      "predicted_label": "Non-potable",
      "decision_score": -0.19827
    },
    "random_forest": {
      "model_name": "Random Forest",
      "predicted_class": 0,
      "predicted_label": "Non-potable",
      "class_1_vote_proportion": 0.39
    }
  }
}
```

---

### Example 3: Health Check (`GET /api/health`)

#### Request:
```bash
curl -X GET http://localhost:5000/api/health
```

#### Success Response (`200 OK`):
```json
{
  "success": true,
  "status": "healthy",
  "backend": "operational",
  "model_service": {
    "initialized": true,
    "models_loaded": {
      "logistic_regression": true,
      "svm": true,
      "random_forest": true
    }
  }
}
```

---

### Example 4: Model Information (`GET /api/models`)

#### Request:
```bash
curl -X GET http://localhost:5000/api/models
```

#### Success Response (`200 OK`):
```json
{
  "success": true,
  "data": {
    "manifest_version": "1.0.0",
    "project_name": "Purity - Water Quality Classification and Potability Prediction System",
    "academic_context": "Tribhuvan University, BCA 8th Semester, Project III",
    "feature_count": 9,
    "canonical_features": [
      "ph",
      "Hardness",
      "Solids",
      "Chloramines",
      "Sulfate",
      "Conductivity",
      "Organic_carbon",
      "Trihalomethanes",
      "Turbidity"
    ],
    "preprocessing": {
      "pipeline": "Mean Imputation + Manual Standard Scaling",
      "training_records_used": 2620
    },
    "models": {
      "logistic_regression": {
        "model_name": "Logistic Regression",
        "candidate_id": "LR-2",
        "algorithm": "Manual Logistic Regression",
        "output_type": "estimated_probability_class_1",
        "decision_threshold": 0.5
      },
      "svm": {
        "model_name": "Support Vector Machine",
        "candidate_id": "SVM-3",
        "algorithm": "Manual Support Vector Machine (RBF Kernel)",
        "output_type": "decision_score",
        "decision_rule": "score >= 0 -> class 1, score < 0 -> class 0"
      },
      "random_forest": {
        "model_name": "Random Forest",
        "candidate_id": "RF-Base",
        "algorithm": "Manual Random Forest Classifier",
        "output_type": "class_1_vote_proportion",
        "n_estimators": 100
      }
    }
  }
}
```

---

## 9. How to Start and Run the Backend

### Prerequisites:
Ensure the Python virtual environment has dependencies installed:
```powershell
.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
```

### Starting the Server:
Run the entrypoint script:
```powershell
.venv\Scripts\python.exe backend/run.py
```
Output:
```text
Starting Purity Flask API on http://0.0.0.0:5000 (env=development, debug=False)
 * Serving Flask app 'backend.app'
 * Debug mode: off
 * Running on all addresses (0.0.0.0)
 * Running on http://127.0.0.1:5000
```

---

## 10. Automated Testing

Run the dedicated 21-test API suite:
```powershell
.venv\Scripts\python.exe -m unittest backend/tests/test_api.py -v
```

Run the entire repository test suite (257 tests):
```powershell
.venv\Scripts\python.exe -m unittest discover -s backend -v
```

---

## 11. Scientific and Health Disclaimer

> [!WARNING]
> **Academic Decision-Support Prototype Only**  
> Predictions returned by this API are statistical outputs derived from mathematical classification algorithms (`LR-2`, `SVM-3`, `RF-Base`) trained on historical physicochemical water measurements.  
> **These predictions do not certify drinking water safety**, do not constitute microbiological or sanitary approval, and cannot substitute for certified laboratory testing (e.g., microbial culture, heavy metal spectrometry) or official regulatory compliance evaluations conducted under Nepal National Drinking Water Quality Standards (NDWQS) or WHO guidelines.
