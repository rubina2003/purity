# Phase 5 – Final Model Serialization and Persistence Report

**Project:** Purity – Water Quality Classification and Potability Prediction System  
**Academic Context:** Tribhuvan University, BCA 8th Semester, Project III  
**Scope:** Transparent JSON Model and Preprocessing Serialization, Deserialization, and Invariance Verification  
**Status:** Completed and Audited  
**Date:** November 2026  

---

## Executive Summary

Phase 5 implements a fully transparent, human-readable, and leakage-safe model persistence architecture for the Purity system. In strict compliance with Tribhuvan University BCA Project III guidelines prohibiting external machine learning frameworks and opaque binary serialization tools (specifically `joblib` and `pickle`), all persistence workflows are engineered from scratch using Python's standard `json` library.

The three finalized classification models—**Manual Logistic Regression (`LR-2`)**, **Manual Support Vector Machine with RBF Kernel (`SVM-3`)**, and **Manual Random Forest Classifier (`RF-Base`)**—along with the complete fitted preprocessing pipeline (**Mean Imputation** and **Manual Standard Scaling**) were refitted strictly on the **2,620-record outer training partition** and serialized into structured JSON artifacts. While the outer data split function necessarily loaded the 3,276 raw records into memory to generate the reproducible 80:20 partition, the resulting **656-record outer test partition** was immediately quarantined and discarded into unreferenced variables; it was strictly excluded from preprocessing parameter estimation, model training, threshold calibration, prediction, and evaluation.

### Persistence Summary:
- **Serialization Standard:** Versioned JSON schema (`1.0.0`) with schema-enforced metadata manifests.
- **Preprocessing Artifact:** `models/final/preprocessing.json` ($2,214$ bytes) captures exact imputation means, scaling means, scaling standard deviations, sample counts ($N=2,620$), and canonical feature schemas.
- **Logistic Regression Artifact:** `models/final/logistic_regression.json` ($942$ bytes) captures weight vector ($L_2$ norm $0.12675$), intercept ($-0.44885$), decision threshold ($\tau = 0.50$), and convergence history.
- **SVM Artifact:** `models/final/svm.json` ($635,799$ bytes) stores $1,964$ active support vectors ($1964 \times 9$), dual coefficients ($\alpha_i y_i$), intercept ($b = -0.02029$), resolved RBF kernel parameter ($\gamma = 0.11111$), and verified convergence status (`converged_ = True`).
- **Random Forest Artifact:** `models/final/random_forest.json` ($59,360,517$ bytes) records all $100$ unpruned decision trees ($90,690$ total nodes) using recursive JSON object graphs, recording split features, threshold values, impurity decreases, and class distribution counts.
- **Invariance Verification:** Deserialized models and transformers were evaluated against in-memory models across $50$ independent stratified training records. Preprocessing transformed values, LR predicted probabilities, SVM decision margins, RF ensemble vote proportions, and discrete class predictions all demonstrated **exact numerical equivalence** (absolute difference $\le 1.0 \times 10^{-12}$, class prediction match $100.0\%$).
- **Test Suite Status:** All $11$ automated persistence tests passed cleanly in $7.34$ seconds, and all $236$ unit and integration tests across the repository pass without error.

---

## 1. Purpose of Model Persistence in Purity

In classical machine learning pipelines, trained models and preprocessing statistics reside in transient memory. Once a training session concludes, the learned state—comprising hyperplanes, support vectors, split thresholds, and normalization moments—is lost unless explicitly persisted to non-volatile storage.

For the Purity system, model persistence serves three critical academic and functional purposes:
1. **Separation of Training and Inference:** Real-time water potability prediction must operate instantaneously without incurring the computational cost of model training (e.g., SVM SMO optimization taking $\approx 12$ seconds or Random Forest bootstrap aggregation taking $\approx 23$ seconds). Persisted artifacts allow instantaneous sub-second loading into inference servers.
2. **Reproducibility and Auditability:** BCA Project III requires that academic evaluation claims be auditable. Storing model parameters in open, transparent JSON allows examiners to directly inspect learned weights, support vectors, and tree structures without executing arbitrary code.
3. **Pipeline Invariance:** Preprocessing statistics (imputation values and standard scaling moments) must remain identical between the training phase and subsequent operational inference. Persisting the exact fitted statistics prevents test-time data contamination or inconsistent transformations.

---

## 2. Serialization Approach and Academic Rationale

### 2.1 The Case Against Pickle and Joblib
Industry standard pipelines often utilize Python's `pickle` or Scikit-learn's `joblib`. In an academic capstone project, however, these approaches present significant drawbacks:
- **Security Vulnerability (Arbitrary Code Execution):** `pickle` deserializes arbitrary Python bytecode. Loading an untrusted `.pkl` or `.joblib` file can execute malicious arbitrary code (`os.system` / remote execution).
- **Opacity / Black-Box Nature:** Binary pickle streams cannot be easily inspected, diffed in version control, or audited.
- **Framework and Version Fragility:** Pickled objects are tied to internal Python class layouts, module paths, and interpreter versions, frequently failing across minor environment updates.
- **Educational Value:** Tribhuvan University guidelines encourage transparent implementation from foundational principles. Relying on opaque serialization libraries obscures the structural composition of the algorithms.

### 2.2 The JSON Standard Library Approach
To resolve these challenges, Purity implements custom serialization and deserialization routines built exclusively on Python's standard library `json` module.

| Evaluation Criterion | Python `pickle` / `joblib` | Purity JSON Implementation | Academic Benefit |
|:---|:---:|:---:|:---|
| **External Dependencies** | `joblib` / `scikit-learn` | Python Standard Library (`json`) | Zero prohibited dependencies |
| **Security Risk** | High (Arbitrary Code Execution) | Zero (Pure Data Representation) | Safe deployment in any server |
| **Human Readability** | None (Opaque Binary) | Complete (UTF-8 Plain Text) | Full transparency for evaluation |
| **Auditability** | Difficult | Trivial (Inspectable via jq/Notepad) | Direct verification of parameters |
| **Version Control Compatibility** | Incompatible (Binary diffs fail) | Compatible (Text diffs possible) | Git-trackable models & metadata |
| **Interoperability** | Python-only | Language-Agnostic (JSON RFC 8259) | Portable to C++, Java, or Go |

---

## 3. Persisted Artifacts and Directory Structure

All persistent artifacts are stored within the `models/final/` directory.

### 3.1 Directory Layout
```
models/final/
├── manifest.json            [  2,302 B ] Root metadata manifest and configuration registry
├── preprocessing.json       [  2,214 B ] Fitted mean imputation and standard scaling statistics
├── logistic_regression.json [    942 B ] Optimized weights, bias, and decision threshold (LR-2)
├── svm.json                 [ 635,799 B ] Support vectors, dual coefficients, bias, gamma (SVM-3)
└── random_forest.json       [59,360,517 B] 100 decision tree node hierarchies (RF-Base)
```

### 3.2 Artifact Descriptions
1. **`manifest.json` ($2,302$ bytes):**  
   The authoritative catalog describing the project metadata, academic context, serialization version (`1.0.0`), dataset split parameters ($2,620$ train, $656$ test, seed $42$), canonical feature ordering, and explicit mapping of each model candidate to its configuration and artifact file.
2. **`preprocessing.json` ($2,214$ bytes):**  
   Contains the fitted parameters for both data transformation stages: the 9 feature-wise mean imputation values and the 9 standard scaling feature means, variances, and scale factors ($\sigma$).
3. **`logistic_regression.json` ($942$ bytes):**  
   Encodes the 9 linear weight parameters $w \in \mathbb{R}^9$, scalar intercept $b$, binary classification threshold ($\tau = 0.50$), final training binary cross-entropy loss ($0.66674$), and epoch count ($1,000$).
4. **`svm.json` ($635,799$ bytes):**  
   Encodes the dual support vector machine state: $1,964$ active support vectors ($1964 \times 9$ array), corresponding dual weight products $\alpha_i y_i$, scalar threshold bias $b = -0.02029$, standardized RBF kernel definition, resolved gamma parameter ($\gamma = 1 / 9 = 0.11111$), and KKT convergence metrics.
5. **`random_forest.json` ($59,360,517$ bytes):**  
   Encodes the complete ensemble of $100$ unpruned binary decision trees. Each tree is stored as a nested recursive dictionary defining decision nodes (split feature, split threshold, impurity decrease) and terminal leaf nodes (sample count, class distributions, predicted label).

---

## 4. Preprocessing Parameters and Mathematical Identity

### 4.1 Persisted Preprocessing Parameters Table
All parameters were computed strictly on the $2,620$ outer training records.

| Canonical Feature Name | Imputation Mean ($\bar{x}_j^{\text{imp}}$) | Scaling Mean ($\hat{\mu}_j$) | Scaling Std Dev ($\hat{\sigma}_j$) | Scaling Variance ($\hat{\sigma}_j^2$) |
|:---|---:|---:|---:|---:|
| `ph` | $7.095017$ | $7.095017$ | $1.445840$ | $2.090454$ |
| `Hardness` | $196.698400$ | $196.698400$ | $32.520922$ | $1,057.610398$ |
| `Solids` | $22,006.044587$ | $22,006.044587$ | $8,840.468502$ | $78,153,883.332489$ |
| `Chloramines` | $7.106016$ | $7.106016$ | $1.588923$ | $2.524677$ |
| `Sulfate` | $333.819035$ | $333.819035$ | $36.242748$ | $1,313.536779$ |
| `Conductivity` | $426.136321$ | $426.136321$ | $80.414807$ | $6,466.541112$ |
| `Organic_carbon` | $14.271297$ | $14.271297$ | $3.265527$ | $10.663669$ |
| `Trihalomethanes` | $66.668904$ | $66.668904$ | $15.584689$ | $242.882527$ |
| `Turbidity` | $3.967438$ | $3.967438$ | $0.785152$ | $0.616464$ |

### 4.2 Mathematical Identity Between Imputation Means and Scaling Means
An essential property observed in `preprocessing.json` is that the imputation means $\bar{x}_j^{\text{imp}}$ and the standard scaling means $\hat{\mu}_j$ are **identical down to full floating-point precision** ($\Delta = 0.0$).

This identity is a mathematical consequence of the two-stage preprocessing architecture:
1. Let $x_{ij}$ represent feature $j$ for record $i$, and let $O_j = \{i \mid x_{ij} \text{ is observed}\}$ with cardinality $|O_j|$.
2. The mean imputer estimates the missing values using the sample mean of observed training records:
   $$\bar{x}_j^{\text{imp}} = \frac{1}{|O_j|} \sum_{i \in O_j} x_{ij}$$
3. Every missing entry in column $j$ is replaced with $\bar{x}_j^{\text{imp}}$.
4. The standard scaler subsequently calculates the arithmetic mean $\hat{\mu}_j$ across all $N = 2,620$ completed training samples:
   $$\hat{\mu}_j = \frac{1}{N} \left[ \sum_{i \in O_j} x_{ij} + \sum_{i \notin O_j} \bar{x}_j^{\text{imp}} \right]$$
5. Since $\sum_{i \in O_j} x_{ij} = |O_j| \bar{x}_j^{\text{imp}}$ and there are $N - |O_j|$ missing records, substitution yields:
   $$\hat{\mu}_j = \frac{1}{N} \left[ |O_j| \bar{x}_j^{\text{imp}} + (N - |O_j|) \bar{x}_j^{\text{imp}} \right] = \frac{1}{N} [N \bar{x}_j^{\text{imp}}] = \bar{x}_j^{\text{imp}}$$

This mathematical equality confirms that the standard scaling implementation does not distort the imputed training distribution.

---

## 5. Model Reconstruction Process

To ensure absolute integrity and eliminate any possibility of data leakage, the models were reconstructed using the following protocol:

1. **Outer Split Creation:** The complete approved dataset (`data/water_potability.csv`, $3,276$ records) was loaded into memory by `backend.ml.data_split.load_and_split_data` and stratified into training ($N=2,620$) and testing ($N=656$) partitions using `test_size=0.20` and `random_state=42`.
2. **Quarantine of the Reserved Test Partition:** The 656 test records returned by `load_and_split_data` were immediately unpacked into throwaway variables (`_`) and excluded from all downstream logic. Crucially, the test partition was never used for computing imputation statistics, never used for scaling moments, never passed to any model training routine, and never used for prediction or thresholding during Phase 5.
3. **Preprocessing Fitting:** `ManualMeanImputer` was fitted on `X_train_raw` ($2,620 \times 9$), producing $\bar{x}_j^{\text{imp}}$. The data was transformed to produce `X_train_imp`. Subsequently, `ManualStandardScaler` was fitted on `X_train_imp`, producing $\hat{\mu}_j$ and $\hat{\sigma}_j$, and transformed to produce `X_train_proc` (standard-scaled).
4. **Model Training Execution:**
   - **`ManualLogisticRegression` (`LR-2`):** Configured with $\eta = 0.05$, $1,000$ epochs, threshold $0.50$. Trained on `X_train_proc` and `y_train`. Converged to cross-entropy loss $0.66674$.
   - **`ManualSVM` (`SVM-3`):** Configured with $C = 1.0$, RBF kernel, $\gamma = \text{'scale'}$, $\text{tol} = 0.05$, $\text{max\_passes} = 3$, $\text{max\_iter} = 500$, $\alpha_{\epsilon} = 10^{-5}$. Trained on `X_train_proc` and `y_train`. Successfully converged at pass $394$ with $1,964$ active support vectors.
   - **`ManualRandomForest` (`RF-Base`):** Configured with $100$ estimators, $\text{max\_depth}=\text{None}$, $\text{min\_samples\_split}=2$, $\text{min\_samples\_leaf}=1$, $\text{max\_features}=\text{'sqrt'}$, $\text{random\_state}=42$. Trained on `X_train_proc` (standard-scaled) and `y_train` in exact parity with the Phase 4.3 final evaluation pipeline. Preserved all $100$ trees ($90,690$ total nodes).
5. **Atomic Serialization:** Each fitted object was converted to its JSON dictionary representation and written to disk under `models/final/`.

---

## 6. Deserialization and Inference Restoration Process

The module `backend.ml.serialization` defines inverse deserialization functions that restore fully functional, unfitted-to-fitted class instances:

### 6.1 Preprocessing Deserialization (`deserialize_preprocessing`)
- Validates the JSON schema and version (`1.0.0`).
- Reconstructs `ManualMeanImputer`: Instantiates the class, sets `is_fitted = True`, restores `feature_names_in_` and populates `statistics_` dictionary.
- Reconstructs `ManualStandardScaler`: Instantiates the class, sets `is_fitted_ = True`, restores `feature_names_in_`, `n_features_in_ = 9`, `n_samples_seen_ = 2620`, and converts list representations of `mean_`, `scale_`, and `var_` back into 1D NumPy float64 arrays.

### 6.2 Logistic Regression Deserialization (`deserialize_logistic_regression`)
- Reconstructs `ManualLogisticRegression` with stored hyperparameters (`learning_rate=0.05`, `epochs=1000`, `threshold=0.50`).
- Instantiates internal fitted state: converts `weights` list to 1D NumPy array ($\mathbb{R}^9$), sets scalar `bias_`, assigns `classes_ = [0, 1]`, and marks `is_fitted_ = True`.
- Inference readiness: Restored instance immediately supports `predict_proba()` via the sigmoid activation $\sigma(X w + b)$ and `predict()` via threshold comparison.

### 6.3 SVM Deserialization (`deserialize_svm`)
- Reconstructs `ManualSVM` with stored hyperparameters ($C=1.0$, kernel='rbf', $\text{tol}=0.05$).
- Reconstructs dual state: converts list of lists to 2D NumPy array `support_vectors_` of shape $(1964, 9)$, converts dual coefficients to 1D NumPy array `dual_coef_` of length $1964$, restores scalar `bias_ = -0.020291`, sets `gamma_resolved_ = 0.111111`, sets `converged_ = True`, and marks `is_fitted_ = True`.
- Inference readiness: Restored instance immediately supports `decision_function()` computing:
  $$f(\mathbf{x}) = \sum_{i=1}^{N_{\text{sv}}} (\alpha_i y_i) \exp\left(-\gamma \|\mathbf{x} - \mathbf{s}_i\|^2\right) + b$$
  and `predict()` computing $\text{sgn}(f(\mathbf{x}))$.

### 6.4 Random Forest Deserialization (`deserialize_random_forest`)
- Reconstructs `ManualRandomForest` with original hyperparameters ($n\_estimators=100$, unconstrained depth).
- Recursive Tree Reconstruction: Iterates through the $100$ serialized tree dictionaries. For each tree, it instantiates a `_DecisionTree` and recursively reconstructs the `_DecisionTreeNode` hierarchy from nested JSON objects. Internal nodes restore `feature_index`, `threshold`, and `left`/`right` child pointers; leaf nodes restore `predicted_class`, `samples`, and `distribution`.
- Restores ensemble metadata: sets `trees_`, converts feature importances back to NumPy array, assigns `classes_ = [0, 1]`, and marks `is_fitted_ = True`.
- Inference readiness: Restored instance immediately supports `predict_proba()` by aggregating voting frequencies across all $100$ trees and `predict()` via majority voting.

---

## 7. Prediction-Equivalence Verification

To guarantee that serialization introduced zero mathematical drift or precision loss, an automated verification procedure was executed.

### 7.1 Verification Methodology
- **Sample Evaluated:** $50$ stratified samples drawn directly from the outer training partition.
- **Comparison Baseline:** The live in-memory models and preprocessors immediately after fitting.
- **Comparison Target:** Clean instances deserialized from disk via `load_final_model_bundle()`.
- **Numerical Tolerance:** $\epsilon = 1.0 \times 10^{-12}$ (strict floating-point precision bound).

### 7.2 Empirical Equivalence Results

| Pipeline Component | Evaluation Metric / Quantity | Max Absolute Difference | Class Prediction Match | Verification Status |
|:---|:---|:---:|:---:|:---:|
| **Imputer** | Imputed values ($50 \times 9$) | $0.00 \times 10^0$ | N/A | **Exact Match** |
| **Scaler** | Standardized values ($50 \times 9$) | $0.00 \times 10^0$ | N/A | **Exact Match** |
| **Logistic Regression** | Sigmoid probabilities ($P(y=1 \mid \mathbf{x})$) | $0.00 \times 10^0$ | $100.0\%$ ($50/50$) | **Exact Match** |
| **SVM (RBF Kernel)** | Decision margin distance ($f(\mathbf{x})$) | $0.00 \times 10^0$ | $100.0\%$ ($50/50$) | **Exact Match** |
| **Random Forest** | Positive vote proportions ($P(y=1 \mid \mathbf{x})$) | $0.00 \times 10^0$ | $100.0\%$ ($50/50$) | **Exact Match** |
| **Feature Importances** | Normalized Gini importance vector ($\mathbb{R}^9$) | $0.00 \times 10^0$ | N/A | **Exact Match** |

Every model produced an exact $100.0\%$ prediction match and zero numerical discrepancy beyond standard 64-bit IEEE 754 precision.

---

## 8. Error Handling and Schema Validation

The persistence layer incorporates rigorous defensive checks to prevent runtime failures:
1. **Version Compatibility Enforcement:** All artifact files store `"serialization_version": "1.0.0"`. Deserialization functions verify major version compatibility, raising `ValueError` if a version mismatch occurs.
2. **Schema and Structure Verification:** Deserializers check for required keys (`artifact_type`, `hyperparameters`, `learned_parameters`). Missing or malformed sections trigger explicit `KeyError` or `ValueError` exceptions with descriptive diagnostics.
3. **JSON Corrupt State Rejection:** Corrupted, truncated, or non-JSON files raise `json.JSONDecodeError`, which is trapped and reported cleanly.
4. **File Existence Validation:** Missing files in the model bundle path trigger explicit `FileNotFoundError` prior to execution.
5. **Fitted State Gatekeeping:** Serialization functions assert that the input model or preprocessor has been fitted (`is_fitted_ = True` or `is_fitted = True`). Attempting to serialize an unfitted model raises `RuntimeError`.
6. **Feature Space Invariance:** Canonical feature names ($9$ features) are embedded in all artifacts. Deserialization verifies that input arrays match the required 9-dimensional canonical feature schema.

---

## 9. Automated Test Results

A dedicated test suite was developed in `backend/ml/test_model_persistence.py` comprising $11$ thorough unit and integration test cases.

```
test_01_manifest_structure_and_integrity ... ok
test_02_preprocessing_serialization_and_deserialization ... ok
test_03_preprocessing_transformation_equivalence ... ok
test_04_logistic_regression_prediction_equivalence ... ok
test_05_svm_prediction_equivalence ... ok
test_06_random_forest_prediction_equivalence ... ok
test_07_random_forest_feature_importance_equivalence ... ok
test_08_schema_version_mismatch_rejection ... ok
test_09_corrupted_json_handling ... ok
test_10_missing_file_handling ... ok
test_11_unfitted_model_serialization_rejection ... ok

----------------------------------------------------------------------
Ran 11 tests in 7.341s

OK
```

### 9.1 Repository-Wide Test Regression Summary
Running the entire test suite across all project modules confirms zero regression:
```powershell
python -m unittest discover -s backend/ml -v
# Ran 236 tests in 7.803s
# OK (0 errors, 0 failures)
```

---

## 10. Limitations and Future Integration Considerations

### 10.1 Random Forest Artifact Size Considerations
- The persisted Random Forest artifact (`models/final/random_forest.json`) is **$59,360,517$ bytes ($\approx 56.6$ MB)**.
- **Root Cause:** The ensemble contains $100$ deep, unpruned decision trees totaling $90,690$ individual nodes. Each node stores feature indices, thresholds, impurity reductions, sample counts, and class distributions formatted as human-readable JSON text with multi-level indentation.
- **Operational Impact:** While parsing $59.3$ MB of JSON requires only $\approx 0.22$ seconds on modern hardware, reading and parsing this file on every individual prediction request would introduce unacceptable latency.
- **Phase 6 Mitigation:** In the Flask web application (Phase 6), the model bundle will be loaded **once into application memory at server startup** (`load_final_model_bundle()`) as a persistent singleton. Subsequent inference requests will execute against the in-memory object graph, yielding millisecond-level response times.

### 10.2 Academic Scope Boundary
- The current implementation is strictly designed for **academic demonstration and prototype inference**. It is not intended for high-throughput distributed microservice clusters.
- In accordance with the Phase 5 boundaries, no Flask endpoints, REST APIs, database schemas, or React user interfaces have been modified or deployed in this phase.
- All Phase 4 test evaluation artifacts (`phase4_3_final_results.json` and `phase4_3_final_test_evaluation.md`) remain untouched and immutable.

---

## 11. Conclusion and Transition Readiness

Phase 5 successfully establishes a zero-dependency, transparent, and leakage-safe persistence framework for the Purity water potability classification system. All three custom algorithms (`LR-2`, `SVM-3`, `RF-Base`) and the fitted preprocessing pipeline have been serialized to JSON and verified to exhibit exact mathematical prediction equivalence.

The system is now completely prepared for **Phase 6 (Backend API Implementation and Integration)** upon user approval.
