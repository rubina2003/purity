# Purity: Water Quality Classification and Potability Prediction System

> **Academic Context:** BCA, 8th Semester, Tribhuvan University – Project III  
> **Domain:** Applied Machine Learning & Web Application Development  
> **Reference Standards:** Nepal National Drinking Water Quality Standards (NDWQS) 2079 & World Health Organization (WHO) Guidelines

[![Frontend](https://img.shields.io/badge/Frontend-React.js%20%7C%20Vite-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Backend](https://img.shields.io/badge/Backend-Python%20%7C%20Flask-000000?logo=flask&logoColor=white)](file:///d:/8TH%20SEM/project%20III/purity/backend/app)
[![REST API](https://img.shields.io/badge/REST%20API-4%20Endpoints%20Active-success)](file:///d:/8TH%20SEM/project%20III/purity/backend/app/routes)
[![Database](https://img.shields.io/badge/Database-MySQL%20%7C%20Auto--Init-4479A1?logo=mysql&logoColor=white)](file:///d:/8TH%20SEM/project%20III/purity/backend/app/database)
[![Python](https://img.shields.io/badge/Python-3.13.9-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-269%20Passed%20(100%25)-brightgreen)](file:///d:/8TH%20SEM/project%20III/purity/backend/tests)
[![Model Persistence](https://img.shields.io/badge/Model%20Persistence-JSON%20Schema%201.0.0-informational)](file:///d:/8TH%20SEM/project%20III/purity/models/final)

---

## Executive Summary

**Purity: Water Quality Classification and Potability Prediction System** is an academic machine learning and web-based decision-support project developed for **BCA, 8th Semester, Tribhuvan University – Project III**. The system is designed to classify drinking water quality and predict potability from nine standard physicochemical water parameters using supervised binary classification algorithms implemented entirely from scratch in Python.

In Nepal, rapid urbanization, aging distribution networks, shallow aquifer vulnerability, and seasonal monsoon runoff pose persistent challenges to drinking water safety across municipal supplies, tube wells, traditional stone spouts (*dhunge dharas*), and commercial jar/tanker distribution. While comprehensive laboratory testing remains indispensable, preliminary computational screening of physical and chemical indicators can help identify potential water quality anomalies and provide immediate risk awareness.

Purity combines a **React.js (Vite)** frontend, a **Python (Flask)** RESTful backend, a **MySQL** relational database, and three custom-implemented machine learning classifiers:
1. **Manual Logistic Regression** (vectorized batch gradient descent with binary cross-entropy loss)
2. **Manual Support Vector Machine** (simplified Sequential Minimal Optimization [SMO] with Linear and Gaussian/RBF kernels)
3. **Manual Random Forest Classifier** (ensemble of 100 decision trees built with Gini impurity reduction, recursive binary splitting, bootstrap sampling, and random feature subspace selection)

> [!IMPORTANT]
> **Strict Academic Rule – No Scikit-Learn & No Opaque Serializers:** In accordance with Tribhuvan University BCA Project III guidelines, the use of Scikit-learn (`sklearn`) as well as opaque binary serialization frameworks (`pickle`, `joblib`) is **strictly prohibited**. All preprocessing routines (missing-value imputation, feature scaling), data partitioning utilities (deterministic stratified splitting), classification algorithms, hyperparameter tuning routines, evaluation metrics, and model persistence engines are implemented from scratch in pure Python using only NumPy, Pandas, and the Python Standard Library (`json`).

The complete machine learning and backend service pipeline has been successfully developed, rigorously tested (**269 passing automated tests** across ML algorithms, Flask REST API endpoints, and MySQL database integration), hyperparameter-tuned across an inner validation split, evaluated on a strictly isolated 20% reserved outer test partition ($N=656$), persisted to human-readable JSON artifacts, and deployed via a thread-safe Flask REST API with automatic MySQL database persistence:
- **Support Vector Machine (`SVM-3`):** Achieved the highest overall accuracy (**68.14%**), highest potable-class precision (**70.80%** with only 33 false positives), and highest continuous ROC-AUC (**0.6802**).
- **Random Forest (`RF-Base`):** Achieved the highest balanced accuracy (**62.13%**), highest macro F1-score (**0.6196**), and highest potable-class recall (**37.50%**, identifying 96 true potable instances).
- **Logistic Regression (`LR-2`):** Established a linear baseline, demonstrating weak class separation on standardized features with all-negative predictions at standard threshold $\tau = 0.50$.
- **Transparent JSON Persistence:** All three finalized models and the fitted preprocessing pipeline were serialized to structured, versioned JSON artifacts under `models/final/` using Python's standard `json` module, achieving **exact numerical prediction equivalence** ($\le 1.0 \times 10^{-12}$) against in-memory models across independent samples.
- **Flask RESTful Backend & Model Serving:** Built using the Application Factory pattern (`create_app`), thread-safe singleton model inference (`ModelService`), canonical 9-feature schema validation, and standardized JSON error handling.
- **Automated MySQL Database & Offline Resilience:** Automatic database (`purity_db`) and table (`prediction_history`) creation upon server startup, thread-safe connection pooling, automated prediction persistence, paginated history retrieval, and decoupled offline resilience ensuring uninterrupted ML predictions even when the database is unavailable.

> [!WARNING]
> **Academic Decision-Support Disclaimer:** This system is an academic decision-support prototype and educational benchmark. Prediction outputs and probability estimates do not guarantee water safety and **do not replace certified laboratory water testing** (such as spectrophotometry, chromatography, or microbiological culture testing).

---

## Table of Contents

1. [Executive Summary](#executive-summary)
2. [Background and Problem Statement](#background-and-problem-statement)
3. [Technology Stack](#technology-stack)
4. [System Architecture](#system-architecture)
5. [Dataset Information](#dataset-information)
6. [Machine Learning Framework (No Scikit-Learn)](#machine-learning-framework-no-scikit-learn)
7. [Model Training and Evaluation Methodology](#model-training-and-evaluation-methodology)
8. [Empirical Evaluation Findings and Benchmark Results](#empirical-evaluation-findings-and-benchmark-results)
9. [Model Persistence and Transparent JSON Serialization](#model-persistence-and-transparent-json-serialization)
10. [Backend REST API and Model Serving](#backend-rest-api-and-model-serving)
11. [Database Architecture and Automatic Initialization](#database-architecture-and-automatic-initialization)
12. [Prediction and Assessment Functionality](#prediction-and-assessment-functionality)
13. [Water Quality Standards](#water-quality-standards)
14. [System Users and Functionalities](#system-users-and-functionalities)
15. [Project Structure](#project-structure)
16. [Installation and Execution Instructions](#installation-and-execution-instructions)
17. [Development Roadmap](#development-roadmap)
18. [Optional Future Enhancements](#optional-future-enhancements)
19. [References](#references)

---

## Background and Problem Statement

Access to safe drinking water is a major public health priority in Nepal:

1. **Groundwater and Distribution Vulnerability:**  
   Studies on urban and peri-urban water sources in the Kathmandu Valley and across Nepal highlight recurring challenges with turbidity, mineralization, chemical contaminants, and seasonal fluctuations during monsoon recharge.
2. **Commercial and Household Source Variability:**  
   Water accessed through municipal pipelines, shallow and deep tube wells, stone spouts, and commercial tankers or jars often exhibits varying physicochemical profiles.
3. **Need for Accessible Computational Screening:**  
   Full-scale laboratory testing requires specialized equipment and turnaround time. A modular software system that records physicochemical measurements, compares them against verified regulatory thresholds where applicable, and evaluates potability across multiple custom-implemented classification models provides both practical screening insights and a rigorous academic benchmark of supervised learning algorithms.

---

## Technology Stack

The project follows a modular architecture and uses object-oriented programming where appropriate:

| Layer / Category | Technology | Purpose / Role |
|:---|:---|:---|
| **Frontend** | React.js | Single-page client interface and role-based user portals |
| **Frontend Build Tool** | Vite | Fast module bundling, HMR, and build optimization |
| **Backend** | Python with Flask | RESTful API endpoints, request validation, authentication, and ML orchestration |
| **Database** | MySQL (8.0+) | Relational storage for users, samples, assessments, and model metrics |
| **Programming Languages** | Python 3.13 & JavaScript (ES6+) | Core implementation languages |
| **Data Processing** | Pandas and NumPy | Vectorized numerical manipulation, matrix algebra, and dataset inspection |
| **Visualization** | Matplotlib | Generation of exploratory and model evaluation charts and analytical reports |
| **Machine Learning** | Custom Python Implementations | Logistic Regression, SVM, Random Forest, Preprocessing, and Metrics (**Scikit-learn is strictly prohibited**) |
| **Model Persistence** | Python Standard Library (`json`) | Transparent, human-readable, and secure model and preprocessor serialization (**Pickle/Joblib strictly prohibited**) |
| **Architecture** | Modular & Object-Oriented (OOP) | Decoupled layers, test-driven validation, and clean separation of concerns |

---

## System Architecture

The planned system integrates a React.js client application, a Flask RESTful backend service, a MySQL relational database, and a custom Python machine learning module:

```mermaid
flowchart TD
    subgraph DatasetLayer["Approved Training Dataset"]
        A1["Kaggle Water Potability Dataset<br/>(water_potability.csv - 3,276 Samples, 9 Features)"]
    end

    subgraph CustomML["Custom ML Pipeline (Python, NumPy, Pandas — No Scikit-Learn)"]
        B1["Phase 2: Preprocessing Pipeline<br/>• Mean/Median Imputation (Zero Leakage)<br/>• Standard / Min-Max Scaling"]
        B2["Phase 2: Deterministic Stratified Split<br/>(80:20 Outer Split: 2,620 Train / 656 Test)"]
        B3["Phase 3: Custom Classifiers<br/>• Manual Logistic Regression<br/>• Manual Support Vector Machine (SMO + RBF)<br/>• Manual Random Forest (100 Trees)"]
        B4["Phase 4: Manual Metrics & Benchmarking<br/>• Nested Validation Tuning (2,096 Train / 524 Val)<br/>• Independent Outer Test Evaluation (N=656)"]
        B5["Phase 5: Transparent JSON Persistence<br/>• Standard Library json (No pickle / joblib)<br/>• models/final/ (manifest, preprocessing, models)"]
    end

    subgraph BackendLayer["Backend Layer (Flask RESTful API & Application Factory)"]
        C1["ModelService Singleton (model_service.py)<br/>• In-memory LR-2, SVM-3, RF-Base<br/>• Thread-safe zero-overhead inference"]
        C2["Validation Engine (validation.py)<br/>• Canonical 9-parameter contract<br/>• Missing-value mapping & strict type checks"]
        C3["REST Blueprints under /api<br/>• GET /api/health (Liveness & readiness)<br/>• GET /api/models (Metadata & schema)<br/>• POST /api/predict (Multimodel inference)<br/>• GET /api/history (Paginated records)<br/>• GET /api/history/:id (Record inspection)"]
        C4["Decoupled Persistence Handler<br/>• Auto-persists assessment after inference<br/>• Graceful fallback if database offline"]
    end

    subgraph DatabaseLayer["Database Layer (MySQL / MariaDB)"]
        D1["Automatic Initializer (initializer.py)<br/>• CREATE DATABASE IF NOT EXISTS purity_db<br/>• CREATE TABLE IF NOT EXISTS prediction_history"]
        D2["Connection Pool (connection.py)<br/>• MySQLConnectionPool manager<br/>• Thread-safe context execution"]
        D3[("purity_db.prediction_history<br/>• 18 columns, exact decimal scores<br/>• Indexed on timestamp")]
    end

    subgraph FrontendLayer["Frontend Layer (React.js + Vite)"]
        E1["User / Assessor Portal<br/>(Sample Input, Individual & Comparative Prediction, History, Reports)"]
        E2["Admin Dashboard<br/>(User & Record Management, Model Evaluation & Comparison Charts)"]
    end

    A1 --> B1
    B1 --> B2
    B2 --> B3
    B3 --> B4
    B4 --> B5
    B5 -->|"Load JSON Model Bundle on Boot"| C1
    FrontendLayer <-->|"HTTP / JSON REST API"| C3
    C3 --> C2
    C2 --> C1
    C1 --> C4
    C4 -->|"Auto-persist assessment"| D2
    D1 --> D2
    D2 --> D3
    C3 <-->|"Fetch history & health"| D2
```

---

## Dataset Information

### Approved Machine Learning Dataset

All machine learning training and evaluation in this project use the following approved dataset, located at [`data/water_potability.csv`](file:///d:/8TH%20SEM/project%20III/purity/data/water_potability.csv):

- **Dataset Name:** Water Potability Dataset
- **Source:** Kaggle – [adityakadiwal/water-potability](https://www.kaggle.com/datasets/adityakadiwal/water-potability)
- **File Location:** `data/water_potability.csv`
- **Total Samples:** 3,276 records
- **Total Attributes:** 10 columns (9 numerical features + 1 binary target)
- **Target Variable (`Potability`):**
  - `0` = Non-potable (1,998 samples, **60.99%**)
  - `1` = Potable (1,278 samples, **39.01%**)
  - **Class Ratio:** 1.563 : 1 (moderate imbalance)

#### Input Features (9 Physicochemical Parameters in Canonical Order)

Every preprocessing transformation, model training routine, and inference endpoint enforces this canonical feature schema:

1. **`ph`** (pH units) – Acid–base balance of water ($0.00 - 14.00$, mean $\approx 7.08$).
2. **`Hardness`** (mg/L) – Capacity to precipitate soap, primarily calcium and magnesium salts ($47.43 - 323.12$, mean $\approx 196.37$).
3. **`Solids`** (ppm) – Total dissolved solids concentration recorded in the dataset ($320.94 - 61,227.20$, mean $\approx 22,014.09$).
4. **`Chloramines`** (ppm) – Concentration of chloramine disinfectants ($0.35 - 13.13$, mean $\approx 7.12$).
5. **`Sulfate`** (mg/L) – Dissolved sulfate mineral concentration ($129.00 - 481.03$, mean $\approx 333.78$).
6. **`Conductivity`** ($\mu\text{S/cm}$) – Electrical conductivity of the water sample ($181.48 - 753.34$, mean $\approx 426.21$).
7. **`Organic_carbon`** (ppm) – Total organic carbon concentration ($2.20 - 28.30$, mean $\approx 14.29$).
8. **`Trihalomethanes`** ($\mu\text{g/L}$) – Concentration of trihalomethane disinfection by-products ($0.74 - 124.00$, mean $\approx 66.40$).
9. **`Turbidity`** (NTU) – Water clarity and suspended particulate matter ($1.45 - 6.74$, mean $\approx 3.97$).

#### Missing-Value Analysis (from Phase 2 Exploratory Data Analysis)

| Feature | Total Valid | Missing Count | Missing Percentage | Imputation Strategy |
|:---|---:|---:|---:|:---|
| **`ph`** | 2,785 | 491 | 14.99% | Training-derived mean/median imputation |
| **`Hardness`** | 3,276 | 0 | 0.00% | None (complete) |
| **`Solids`** | 3,276 | 0 | 0.00% | None (complete) |
| **`Chloramines`** | 3,276 | 0 | 0.00% | None (complete) |
| **`Sulfate`** | 2,495 | 781 | 23.84% | Training-derived mean/median imputation |
| **`Conductivity`** | 3,276 | 0 | 0.00% | None (complete) |
| **`Organic_carbon`** | 3,276 | 0 | 0.00% | None (complete) |
| **`Trihalomethanes`** | 3,114 | 162 | 4.95% | Training-derived mean/median imputation |
| **`Turbidity`** | 3,276 | 0 | 0.00% | None (complete) |
| **`Potability`** (Target) | 3,276 | 0 | 0.00% | None (complete) |

- **Complete Observations:** 2,011 samples (61.39%)
- **Incomplete Observations:** 1,265 samples (38.61%)
- Outright row deletion would discard nearly 39% of the dataset, severely degrading variance and sample diversity. Manual imputation using training-derived statistics preserves sample volume while preventing information leakage.

---

## Machine Learning Framework (No Scikit-Learn)

### Strict Prohibition of Scikit-Learn

**Scikit-learn (`sklearn`) is strictly prohibited throughout this project.** It must not be installed, imported, or used for any purpose. All machine learning algorithms, preprocessing classes, partitioning utilities, tuning loops, evaluation metrics, and model persistence engines are implemented manually in Python:

- Preprocessing utilities: [`imputation.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/ml/imputation.py) and [`scaling.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/ml/scaling.py)
- Stratified splitting: [`data_split.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/ml/data_split.py)
- Logistic Regression: [`logistic_regression.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/ml/logistic_regression.py)
- Support Vector Machine: [`svm.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/ml/svm.py)
- Random Forest: [`random_forest.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/ml/random_forest.py)
- Evaluation Metrics: [`metrics.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/ml/metrics.py)
- Hyperparameter Tuning: [`tune_models.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/ml/tune_models.py)
- Final Test Evaluation: [`final_evaluation.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/ml/final_evaluation.py)
- Model Serialization & Persistence: [`serialization.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/ml/serialization.py)

### Implemented Algorithms from Scratch

#### 1. Manual Logistic Regression (`ManualLogisticRegression`)
- **Mathematical Core:** Models the log-odds of potability using the standard sigmoid activation function:
  $$\sigma(z) = \frac{1}{1 + e^{-z}}, \quad z = \mathbf{w}^\top \mathbf{x} + b$$
- **Optimization:** Vectorized batch gradient descent minimizing binary cross-entropy loss with log-sum-exp stabilization:
  $$J(\mathbf{w}, b) = -\frac{1}{m} \sum_{i=1}^m \left[ y^{(i)} \ln(\hat{y}^{(i)}) + (1 - y^{(i)}) \ln(1 - \hat{y}^{(i)}) \right]$$
- **Weight and Bias Updates:**
  $$\frac{\partial J}{\partial \mathbf{w}} = \frac{1}{m} \mathbf{X}^\top (\hat{\mathbf{y}} - \mathbf{y}), \quad \frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^m (\hat{y}^{(i)} - y^{(i)})$$
  $$\mathbf{w} \leftarrow \mathbf{w} - \alpha \frac{\partial J}{\partial \mathbf{w}}, \quad b \leftarrow b - \alpha \frac{\partial J}{\partial b}$$
- **Outputs:** Continuous predicted probabilities $\hat{y} \in (0, 1)$ and thresholded binary classifications ($\tau = 0.50$).

#### 2. Manual Support Vector Machine (`ManualSVM`)
- **Mathematical Core:** Finds a soft-margin separating hyperplane that maximizes the margin while penalizing slack errors:
  $$\min_{\mathbf{w}, b, \boldsymbol{\xi}} \frac{1}{2} \|\mathbf{w}\|^2 + C \sum_{i=1}^m \xi_i \quad \text{s.t.} \quad y^{(i)}(\mathbf{w}^\top \phi(\mathbf{x}^{(i)}) + b) \ge 1 - \xi_i, \quad \xi_i \ge 0$$
- **Dual Formulation & Optimization:** Solved via a custom vectorized implementation of the **Sequential Minimal Optimization (SMO)** algorithm. Iteratively optimizes pairs of Lagrange multipliers $(\alpha_i, \alpha_j)$ analytically, clips values to boundary intervals $[L, H]$, satisfies Karush-Kuhn-Tucker (KKT) conditions within tolerance $\text{tol}$, and extracts support vectors where $\alpha_i > \epsilon$.
- **Kernel Functions:**
  - **Linear Kernel:** $K(\mathbf{x}_i, \mathbf{x}_j) = \mathbf{x}_i^\top \mathbf{x}_j$
  - **Radial Basis Function (RBF / Gaussian):**
    $$K(\mathbf{x}_i, \mathbf{x}_j) = \exp\left(-\gamma \|\mathbf{x}_i - \mathbf{x}_j\|^2\right), \quad \gamma = \frac{1}{n_{\text{features}} \cdot \text{Var}(\mathbf{X})}$$
- **Outputs:** Uncalibrated continuous signed decision margins $f(\mathbf{x}) = \sum_{i \in \text{SV}} \alpha_i y_i K(\mathbf{x}_i, \mathbf{x}) + b$ and sign-based binary classifications $\text{sgn}(f(\mathbf{x}))$.

#### 3. Manual Random Forest Classifier (`ManualRandomForest`)
- **Ensemble Architecture:** Ensemble of $B=100$ independent binary decision trees (`ManualDecisionTree`) trained on bootstrap samples with unweighted majority voting.
- **Decision Tree Construction:**
  - **Impurity Metric:** Gini impurity evaluated at split candidate midpoints:
    $$I_G(S) = 1 - \sum_{k \in \{0, 1\}} p_k^2$$
  - **Impurity Reduction:**
    $$\Delta I_G = I_G(S) - \left( \frac{|S_L|}{|S|} I_G(S_L) + \frac{|S_R|}{|S|} I_G(S_R) \right)$$
  - **Random Feature Subspace:** Evaluates $\lfloor\sqrt{p}\rfloor = \lfloor\sqrt{9}\rfloor = 3$ random candidate features at each internal node.
  - **Stopping Criteria:** Maximum depth (`max_depth`), minimum samples to split (`min_samples_split=2`), minimum leaf samples (`min_samples_leaf=1`), or pure nodes.
- **Outputs:** Uncalibrated tree-vote proportions $\hat{p} = \frac{1}{B} \sum_{b=1}^B \hat{y}_b \in [0, 1]$, majority voting classifications ($\hat{y} = \mathbb{I}(\hat{p} \ge 0.5)$), and Gini impurity-based feature importances.

---

## Model Training and Evaluation Methodology

### 1. Two-Tier Partitioning Architecture (Zero-Leakage Design)

To prevent test-set contamination and data snooping, the dataset is partitioned hierarchically:

```
Full Kaggle Dataset (N = 3,276)
├── Outer Training Pool (80%, N = 2,620)
│   ├── [Phase 4.1 & 4.2] Inner Train (80%, N = 2,096) ──> Fitted on Inner Train Only
│   ├── [Phase 4.1 & 4.2] Inner Val   (20%, N = 524)   ──> Hyperparameter Tuning & Selection
│   └── [Phase 5] Final Model Training (100%, N = 2,620) ──> Persisted to models/final/
└── Reserved Outer Test Partition (20%, N = 656)       ──> Strictly Isolated until Final Phase 4.3 Evaluation
```

- **Outer Stratified Split:** Partitioned once using `random_state=42` ($1,598$ non-potable : $1,022$ potable in train; $400$ non-potable : $256$ potable in test).
- **Index Disjointness:** Verified 0 overlapping indices between train and test partitions.
- **Leakage Prevention:** Imputation statistics ($\hat{\mu}_j$) and standardization parameters ($\bar{x}_j, \hat{\sigma}_j$) are calculated strictly on the training partition and applied without alteration to validation and testing sets.

### Table 1: Training-Derived Preprocessing Parameters (Frozen for Inference)

| Feature (in Canonical Order) | Missing in Train | Training Imputation Mean ($\bar{x}_j^{\text{imp}}$) | Training Scaling Mean ($\hat{\mu}_j$) | Training Scaling Std ($\hat{\sigma}_j$) | Zero-Variance Flag |
|:---|---:|---:|---:|---:|:---:|
| `ph` | 392 (14.96%) | 7.09502 | 7.09502 | 1.44584 | False |
| `Hardness` | 0 (0.00%) | 196.69840 | 196.69840 | 32.52092 | False |
| `Solids` | 0 (0.00%) | 22006.04459 | 22006.04459 | 8840.46850 | False |
| `Chloramines` | 0 (0.00%) | 7.10602 | 7.10602 | 1.58892 | False |
| `Sulfate` | 632 (24.12%) | 333.81904 | 333.81904 | 36.24275 | False |
| `Conductivity` | 0 (0.00%) | 426.13632 | 426.13632 | 80.41481 | False |
| `Organic_carbon` | 0 (0.00%) | 14.27130 | 14.27130 | 3.26553 | False |
| `Trihalomethanes` | 130 (4.96%) | 66.66890 | 66.66890 | 15.58469 | False |
| `Turbidity` | 0 (0.00%) | 3.96744 | 3.96744 | 0.78515 | False |

> [!NOTE]
> **Mathematical Identity:** The imputation means $\bar{x}_j^{\text{imp}}$ and the standard scaling means $\hat{\mu}_j$ are mathematically identical ($\Delta = 0.0$). This holds because imputed training values match the training feature mean, ensuring zero distortion during subsequent normalization.

---

## Empirical Evaluation Findings and Benchmark Results

The three approved model configurations were retrained on the complete 2,620-record outer training pool and evaluated on the reserved 656-record outer test partition ($400$ non-potable, $256$ potable). Comprehensive reports and artifacts are documented in [`reports/model_evaluation/phase4_3_final_test_evaluation.md`](file:///d:/8TH%20SEM/project%20III/purity/reports/model_evaluation/phase4_3_final_test_evaluation.md).

### 1. Final Independent Test Performance Metrics ($N=656$)

| Evaluation Metric | Logistic Regression (`LR-2`) | Support Vector Machine (`SVM-3`) | Random Forest (`RF-Base`) | Higher-Scoring Model |
|:---|:---:|:---:|:---:|:---:|
| **Overall Accuracy** | 0.6098 (60.98%) | **0.6814 (68.14%)** | 0.6753 (67.53%) | **`SVM-3`** |
| **Balanced Accuracy** | 0.5000 (50.00%) | 0.6150 (61.50%) | **0.6213 (62.13%)** | **`RF-Base`** |
| **Class 0 Precision (Non-Potable)** | 0.6098 (60.98%) | 0.6759 (67.59%) | **0.6844 (68.44%)** | **`RF-Base`** |
| **Class 0 Recall (Specificity)** | **1.0000 (100.0%)** | 0.9175 (91.75%) | 0.8675 (86.75%) | `LR-2` (all-negative) / `SVM-3` |
| **Class 0 F1-Score** | 0.7576 | **0.7784** | 0.7652 | **`SVM-3`** |
| **Class 1 Precision (Potable)** | 0.0000 (0.00%) | **0.7080 (70.80%)** | 0.6443 (64.43%) | **`SVM-3`** |
| **Class 1 Recall (Sensitivity)** | 0.0000 (0.00%) | 0.3125 (31.25%) | **0.3750 (37.50%)** | **`RF-Base`** |
| **Class 1 F1-Score** | 0.0000 | 0.4336 | **0.4741** | **`RF-Base`** |
| **Macro-Averaged Precision** | 0.3049 | **0.6919** | 0.6644 | **`SVM-3`** |
| **Macro-Averaged Recall** | 0.5000 | 0.6150 | **0.6213** | **`RF-Base`** |
| **Macro-Averaged F1-Score** | 0.3788 | 0.6060 | **0.6196** | **`RF-Base`** |
| **Continuous ROC-AUC** | 0.4934 | **0.6802** | 0.6678 | **`SVM-3`** |
| **Training Duration** | **0.17 s** | 12.48 s | 23.48 s | `LR-2` (fastest) |
| **Continuous Score Output** | Sigmoid Probability | Raw Decision Margin | Tree-Vote Proportions | Distinct representations |

### 2. Final Confusion Matrices ($N=656$)

| Model Candidate | True Negative (TN) | False Positive (FP) | False Negative (FN) | True Positive (TP) | Total Tested |
|:---|---:|---:|---:|---:|---:|
| **Logistic Regression (`LR-2`)** | 400 | 0 | 256 | 0 | 656 |
| **Support Vector Machine (`SVM-3`)** | 367 | 33 | 176 | 80 | 656 |
| **Random Forest (`RF-Base`)** | 347 | 53 | 160 | 96 | 656 |

- **False Positives (Contaminated water misclassified as potable):** SVM produced significantly fewer false positives (**33 errors**) compared to Random Forest (**53 errors**), leading to its superior potable precision (70.80% vs 64.43%).
- **False Negatives (Potable water misclassified as non-potable):** Random Forest correctly identified more potable water instances (**96 TP**, recall 37.50%) compared to SVM (**80 TP**, recall 31.25%), yielding higher balanced accuracy (62.13% vs 61.50%).

### 3. Random Forest Gini Feature Importances

The 100 decision trees in `ManualRandomForest` accumulated the following relative Gini impurity reductions during training:

1. **`ph`:** **15.01%** (0.15014) – Most influential split feature
2. **`Hardness`:** **12.99%** (0.12989)
3. **`Sulfate`:** **12.82%** (0.12817)
4. **`Chloramines`:** **12.23%** (0.12233)
5. **`Solids`:** **12.19%** (0.12190)
6. **`Conductivity`:** **9.54%** (0.09544)
7. **`Organic_carbon`:** **8.99%** (0.08990)
8. **`Trihalomethanes`:** **8.26%** (0.08257)
9. **`Turbidity`:** **7.97%** (0.07965)

### 4. Academic Analysis & Methodological Insights

1. **Precision vs. Recall Trade-off:** The experimental results demonstrate a clear trade-off between SVM and Random Forest on this test set:
   - When **minimizing false alarms / false potable classifications** is paramount, **SVM** offers higher potable precision (70.80%) and lower false-positive counts (33).
   - When **maximizing detection of clean water samples** is prioritized, **Random Forest** provides higher potable recall (37.50%), higher potable F1 (0.4741), and superior balanced accuracy (62.13%).
2. **Linear Separability Limitation:** `ManualLogisticRegression` converged to an all-negative decision rule at threshold $\tau = 0.50$, yielding an accuracy of 60.98% (identical to the negative class base rate) and an ROC-AUC of 0.4934. This indicates that linear hyperplanes operating directly on standardized physicochemical features cannot separate potable and non-potable classes without non-linear transformations or kernel projections.
3. **High Support Vector Density:** `ManualSVM` retained 1,964 support vectors out of 2,620 training instances (74.96%), confirming heavy class distribution overlap in the nine-dimensional feature space.

---

## Model Persistence and Transparent JSON Serialization

Phase 5 establishes a zero-dependency, human-readable, and secure model persistence pipeline implemented entirely in pure Python using the standard library `json` module ([`serialization.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/ml/serialization.py)).

### 1. Rationale Against Binary Serializers (`pickle` / `joblib`)

| Evaluation Criterion | Standard `pickle` / `joblib` | Purity JSON Implementation | Academic & Practical Benefit |
|:---|:---:|:---:|:---|
| **External Dependencies** | `joblib` / `scikit-learn` | Python Standard Library (`json`) | Zero prohibited dependencies |
| **Security Risk** | High (Arbitrary Code Execution via Bytecode) | Zero (Pure Data Representation) | Safe deployment in production / web servers |
| **Human Readability** | None (Opaque Binary Blob) | Complete (UTF-8 Formatted Text) | Direct auditability for university examiners |
| **Auditability** | Difficult / Requires Unpickling | Trivial (Inspectable via Text Editor) | Parameters can be verified without running code |
| **Version Fragility** | High (Breaks across Python/class versions) | Low (Explicit Versioned Schema `1.0.0`) | Long-term model stability and reproducibility |
| **Interoperability** | Python-Only | Language-Agnostic (RFC 8259 JSON) | Ready for cross-platform consumption |

### 2. Persisted Artifacts Directory Layout

All finalized artifacts are version-controlled and stored in [`models/final/`](file:///d:/8TH%20SEM/project%20III/purity/models/final):

```text
models/final/
├── manifest.json            [    2.3 KB ] Authoritative registry, dataset split metadata & candidate catalog
├── preprocessing.json       [    2.2 KB ] Fitted imputation means and standard scaling moments (N=2,620)
├── logistic_regression.json [    0.9 KB ] Weight vector, scalar intercept, loss history & threshold (LR-2)
├── svm.json                 [  635.8 KB ] 1,964 active support vectors, dual coefficients, bias, RBF gamma (SVM-3)
└── random_forest.json       [ 59,360.5 KB ] 100 unpruned decision trees (90,690 total nodes) in JSON graphs (RF-Base)
```

### 3. Prediction-Equivalence and Invariance Verification

To ensure that serialization introduced zero numerical drift or precision degradation, an automated invariance test was executed on 50 stratified samples comparing live in-memory models against models deserialized via `load_final_model_bundle()`:

| Pipeline Component | Quantity Evaluated | Max Absolute Discrepancy | Discrete Class Match | Verification Result |
|:---|:---|:---:|:---:|:---:|
| **Mean Imputer** | Imputed values ($50 \times 9$) | $0.00 \times 10^0$ | N/A | **Exact Match** |
| **Standard Scaler** | Scaled values ($50 \times 9$) | $0.00 \times 10^0$ | N/A | **Exact Match** |
| **Logistic Regression** | Sigmoid probabilities ($P(y=1 \mid \mathbf{x})$) | $0.00 \times 10^0$ | $100.0\%$ ($50/50$) | **Exact Match** |
| **SVM (RBF Kernel)** | Decision margins ($f(\mathbf{x})$) | $0.00 \times 10^0$ | $100.0\%$ ($50/50$) | **Exact Match** |
| **Random Forest** | Positive vote proportions ($P(y=1 \mid \mathbf{x})$) | $0.00 \times 10^0$ | $100.0\%$ ($50/50$) | **Exact Match** |
| **Feature Importances** | Normalized Gini vector ($\mathbb{R}^9$) | $0.00 \times 10^0$ | N/A | **Exact Match** |

> [!TIP]
> **Server Startup Optimization:** Parsing `random_forest.json` ($\approx 56.6\text{ MB}$) requires $\approx 0.22$ seconds. In the Flask web application, the model bundle is loaded once during server initialization (`load_final_model_bundle()`) as a persistent in-memory singleton, providing millisecond-level inference for subsequent web requests.

Full documentation is available in [`reports/model_evaluation/phase5_model_persistence.md`](file:///d:/8TH%20SEM/project%20III/purity/reports/model_evaluation/phase5_model_persistence.md).

---

## Backend REST API and Model Serving

Phase 6.1 establishes a modular, lightweight Python (Flask) RESTful backend application that serves inference from the finalized, custom-built machine learning algorithms without importing any third-party ML frameworks ([`backend/app/`](file:///d:/8TH%20SEM/project%20III/purity/backend/app)).

### 1. Architectural Design Principles

1. **Application Factory Pattern (`create_app`):** The backend is initialized via an Application Factory in [`backend/app/__init__.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/app/__init__.py), enabling environment-specific configuration (`DevelopmentConfig`, `TestingConfig`, `ProductionConfig`), route blueprint registration, centralized CORS configuration, and decoupled lifecycle initialization.
2. **Thread-Safe Singleton Model Service (`ModelService`):** The finalized models and preprocessing objects are loaded **once** at server boot time via `model_service.initialize()`. This avoids reloading and reparsing the 100-tree Random Forest JSON graph (~59 MB) on each HTTP request, serving inference directly from in-memory objects with millisecond latency.
3. **Immutability and Read-Only Artifacts:** Serialized JSON model files under `models/final/` remain strictly immutable during inference; no fitting, hyperparameter updating, or file mutation occurs at runtime.
4. **Security & Information Isolation:** Internal model weights, decision tree split structures, dual coefficients, support vectors, and host filesystem paths are sanitized and never leaked through client-facing API responses.

### 2. Canonical Nine-Feature Input Contract and Validation

Every prediction request must supply the canonical nine physicochemical parameters established during exploratory data analysis:

| # | Feature Key | Accepted Types | Nullable | Description & Domain Reference |
|:---:|:---|:---:|:---:|:---|
| 1 | `ph` | Numeric / `null` | Yes | Acidity / alkalinity measure ($0.0 - 14.0$) |
| 2 | `Hardness` | Numeric / `null` | Yes | Calcium and magnesium concentration ($\text{mg/L}$) |
| 3 | `Solids` | Numeric / `null` | Yes | Total dissolved solids – TDS ($\text{ppm}$) |
| 4 | `Chloramines` | Numeric / `null` | Yes | Residual chloramine disinfectant ($\text{ppm}$) |
| 5 | `Sulfate` | Numeric / `null` | Yes | Dissolved sulfate mineral concentration ($\text{mg/L}$) |
| 6 | `Conductivity` | Numeric / `null` | Yes | Electrical conductivity ($\mu\text{S/cm}$) |
| 7 | `Organic_carbon` | Numeric / `null` | Yes | Total organic carbon – TOC ($\text{mg/L}$) |
| 8 | `Trihalomethanes` | Numeric / `null` | Yes | Trihalomethane disinfection by-products ($\mu\text{g/L}$) |
| 9 | `Turbidity` | Numeric / `null` | Yes | Water clarity and suspended particulate matter ($\text{NTU}$) |

#### Validation Safeguards ([`validation.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/app/utils/validation.py)):
- **Exact Key Contract:** All 9 keys must be present. Extra, missing, or misspelled keys immediately return `HTTP 400 Bad Request`.
- **Strict Type Validation:** Values must be numeric (`int` or `float`). Booleans (`true`, `false`), non-numeric strings, and infinite representations (`inf`, `-inf`, `"NaN"`) are explicitly rejected.
- **Missing-Value Imputation:** Null values (`null` or `""`) are converted to `np.nan` and imputed using the frozen training-derived mean imputation moments ($\bar{x}_j^{\text{imp}}$) from `models/final/preprocessing.json`. No dynamic recalculation or data snooping occurs.

### 3. REST API Endpoints Specification

| HTTP Method | Route | Description | Success Code | Error Codes |
|:---|:---|:---|:---:|:---:|
| `GET` | `/api/health` | Backend readiness, model service status, and database liveness | `200 OK` | `503 Service Unavailable` |
| `GET` | `/api/models` | Finalized models metadata, feature schema, and performance metrics | `200 OK` | `503 Service Unavailable` |
| `POST` | `/api/predict` | Multi-model potability prediction and automatic persistence | `200 OK` | `400 Bad Request`, `503 Service Unavailable`, `500 Server Error` |
| `GET` | `/api/history` | Paginated water assessment history with `limit` and `offset` | `200 OK` | `400 Bad Request`, `503 Service Unavailable`, `500 Server Error` |
| `GET` | `/api/history/<id>` | Detailed assessment record lookup by historical record ID | `200 OK` | `404 Not Found`, `503 Service Unavailable`, `500 Server Error` |

### 4. Standardized JSON Error Schema

All endpoint errors strictly follow a standardized, predictable JSON schema:

```json
{
  "success": false,
  "error": {
    "code": "INVALID_FEATURE_KEYS",
    "message": "Payload contains invalid feature keys.",
    "details": {
      "missing_keys": ["Turbidity"],
      "unexpected_keys": ["color"]
    }
  }
}
```

Full backend documentation is available in [`docs/Purity-Docs/phase6_1_backend_api.md`](file:///d:/8TH%20SEM/project%20III/purity/docs/Purity-Docs/phase6_1_backend_api.md).

---

## Database Architecture and Automatic Initialization

Phase 6.2 integrates a relational MySQL/MariaDB database engine for automatic database setup, connection pooling, and assessment history persistence ([`backend/app/database/`](file:///d:/8TH%20SEM/project%20III/purity/backend/app/database)).

### 1. Automatic Zero-Manual-Setup Initialization

The backend completely eliminates manual database creation or SQL script execution in phpMyAdmin/MySQL CLI:
- **Application Startup Hook:** When `create_app` is executed, the backend connects to the MySQL host, verifies server accessibility, executes `CREATE DATABASE IF NOT EXISTS purity_db`, and creates the `prediction_history` table if missing.
- **Idempotency & Non-Destructive Integrity:** If the database and tables already exist, the initializer verifies table accessibility and preserves all existing records without modification.
- **Standalone CLI Runner:** Database initialization can also be triggered independently via [`backend/database/init_db.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/database/init_db.py).

### 2. Relational Database Schema (`prediction_history`)

The schema is defined in [`backend/app/database/schema.sql`](file:///d:/8TH%20SEM/project%20III/purity/backend/app/database/schema.sql):

```sql
CREATE DATABASE IF NOT EXISTS `purity_db`
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE `purity_db`;

CREATE TABLE IF NOT EXISTS `prediction_history` (
  `id` INT AUTO_INCREMENT PRIMARY KEY,
  `created_at` TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,

  -- Canonical 9 physicochemical parameters (nullable to preserve unmeasured inputs)
  `ph` DECIMAL(8, 4) NULL,
  `hardness` DECIMAL(10, 4) NULL,
  `solids` DECIMAL(12, 4) NULL,
  `chloramines` DECIMAL(10, 4) NULL,
  `sulfate` DECIMAL(10, 4) NULL,
  `conductivity` DECIMAL(10, 4) NULL,
  `organic_carbon` DECIMAL(10, 4) NULL,
  `trihalomethanes` DECIMAL(10, 4) NULL,
  `turbidity` DECIMAL(10, 4) NULL,

  -- Model Outputs
  `lr_predicted_class` TINYINT NOT NULL,
  `lr_estimated_probability` DECIMAL(10, 5) NOT NULL,
  `svm_predicted_class` TINYINT NOT NULL,
  `svm_decision_score` DECIMAL(10, 5) NOT NULL,
  `rf_predicted_class` TINYINT NOT NULL,
  `rf_vote_proportion` DECIMAL(10, 5) NOT NULL,

  `model_version` VARCHAR(20) NOT NULL DEFAULT '1.0.0',

  INDEX `idx_pred_hist_created_at` (`created_at`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
```

### 3. Thread-Safe Connection Management & Pooling

- **Connection Pool Manager:** Implemented via `DatabaseConnectionManager` in [`backend/app/database/connection.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/app/database/connection.py) wrapping `mysql.connector.pooling.MySQLConnectionPool`.
- **Scoped Context Execution:** Database queries acquire pooled connections through `with get_db_connection() as conn:`. Transactions are automatically committed upon block exit or rolled back if an unhandled exception occurs.

### 4. Decoupled Offline Resilience

A critical operational requirement is decoupling machine learning inference from database availability:
- If the MySQL server is offline, down for maintenance, or experiences connection timeouts, water potability inference **does not fail**.
- The `POST /api/predict` endpoint returns complete model predictions with `"history_saved": false` and `"history_id": null`, logging a diagnostic warning without disrupting user operations.

Full database documentation is available in [`docs/Purity-Docs/phase6_2_database_integration.md`](file:///d:/8TH%20SEM/project%20III/purity/docs/Purity-Docs/phase6_2_database_integration.md).

---

## Prediction and Assessment Functionality

The planned system supports two distinct prediction modes in the web application:

### 1. Individual Prediction
Allows an assessor to select one classification algorithm (**Logistic Regression**, **SVM**, or **Random Forest**) to evaluate a water sample. The system presents:
- Predicted class (`Potable` or `Non-Potable`)
- Selected algorithm name
- Prediction score / probability (where supported by the algorithm's mathematical properties)
- Submitted nine physicochemical values and timestamp

### 2. Comparative Prediction
Submits the identical water sample simultaneously to all three classifiers and displays their outputs side-by-side:
- Consistent canonical feature ordering across all models
- Clear distinction of score types:
  - **Logistic Regression:** Direct Sigmoid probability estimate
  - **Random Forest:** Uncalibrated tree-vote proportion
  - **SVM:** Raw decision boundary margin (or calibrated probability if calibration layer is active; raw margins are never presented as true probabilities)
- Side-by-side classification comparison table

---

## Water Quality Standards

Purity maintains a strict conceptual separation between **Machine Learning Classification** and **Regulatory Standards Assessment**:

1. **Machine Learning Classification:**  
   Empirical pattern recognition trained on the Kaggle `water_potability.csv` dataset classifying water samples as Potable (`1`) or Non-potable (`0`).
2. **Parameter-Level Standards Assessment:**  
   Rule-based comparison of individual physicochemical parameters against official thresholds from the **Nepal National Drinking Water Quality Standards (NDWQS) 2079** and **World Health Organization (WHO)** guidelines.

### Reference Overview of Selected NDWQS 2079 & WHO Guidelines

| Parameter | NDWQS Limit | WHO Reference | Unit | Relation to Dataset |
|:---|:---:|:---:|:---:|:---|
| **pH** | `6.5 – 8.5` | `6.5 – 8.5` | pH units | Direct match (`ph`) |
| **Turbidity** | `5` | `5` | NTU | Direct match (`Turbidity`) |
| **Total Hardness (as $\text{CaCO}_3$)** | `500` | `300` | mg/L | Direct match (`Hardness`); WHO is acceptability benchmark |
| **Sulfate ($\text{SO}_4^{2-}$)** | `250` | `250` | mg/L | Direct match (`Sulfate`) |
| **Electrical Conductivity** | `1500` | — | $\mu\text{S/cm}$ | Direct match (`Conductivity`) |
| **Trihalomethanes (THMs)** | — | Individual THM limits | $\mu\text{g/L}$ | Direct match (`Trihalomethanes`) |
| **Total Dissolved Solids (TDS)** | `1000` | `600 – 1000` | mg/L | Distinct from dataset `Solids` distribution (requires verification) |
| **Microbiological (*E. coli* / Coliforms)** | `0 / 100 mL` | `0 / 100 mL` | CFU | **Not present in dataset** (requires wet laboratory testing) |

---

## System Users and Functionalities

The application is structured around two primary user roles with role-based access control (RBAC):

### 1. Admin
- **Secure Authentication:** Administrative login with password hashing.
- **User Management:** View, activate, and manage registered assessors.
- **Water Sample Management:** Inspect submitted water quality samples.
- **Assessment History:** Review past prediction queries and historical logs.
- **Model Evaluation Dashboard:** View confusion matrices, ROC curves, and performance summaries across Logistic Regression, SVM, and Random Forest.
- **System Reports:** Generate and view audit reports.

### 2. User / Assessor
- **Authentication:** Self-registration and login.
- **Sample Input Form:** Input the nine physicochemical parameters with client-side and server-side range validation.
- **Individual Prediction:** Test samples against a single chosen classifier.
- **Comparative Prediction:** Evaluate samples across all three classifiers simultaneously.
- **Standards Assessment:** View parameter-by-parameter compliance indicators against NDWQS 2079 / WHO standards.
- **Assessment History:** Browse past submissions and results.
- **Exportable Reports:** View formatted assessment reports.

---

## Project Structure

The verified workspace structure is organized as follows:

```text
purity/
├── backend/
│   ├── app/                                # Modular Flask RESTful Application (Phase 6.1 & 6.2)
│   │   ├── database/                       # Database initialization and connection management
│   │   │   ├── __init__.py                 # Database module exports
│   │   │   ├── connection.py               # Thread-safe MySQL connection pool manager
│   │   │   ├── initializer.py              # Automatic idempotent database & table boot initializer
│   │   │   └── schema.sql                  # Canonical MySQL DDL reference script
│   │   ├── repositories/                   # Data Access Objects (DAO)
│   │   │   ├── __init__.py                 # Repository module exports
│   │   │   └── prediction_repository.py    # Persistence & retrieval for prediction_history
│   │   ├── routes/                         # REST API route blueprints under /api prefix
│   │   │   ├── __init__.py                 # Blueprint registration and aggregation
│   │   │   ├── health.py                   # GET /api/health (service, models, and DB status)
│   │   │   ├── history.py                  # GET /api/history & GET /api/history/<id>
│   │   │   ├── model_info.py               # GET /api/models (metadata and input schema)
│   │   │   └── prediction.py               # POST /api/predict (9-feature inference + auto-persistence)
│   │   ├── services/                       # Business logic and singleton services
│   │   │   ├── __init__.py                 # Service module exports
│   │   │   └── model_service.py            # Thread-safe singleton model loader and inference engine
│   │   ├── utils/                          # Cross-cutting validation utilities
│   │   │   ├── __init__.py                 # Utilities module exports
│   │   │   └── validation.py               # Canonical 9-parameter input validation & null mapping
│   │   ├── config.py                       # Environment-aware configuration (Dev, Test, Prod)
│   │   └── __init__.py                     # Flask Application Factory (create_app), CORS, error handlers
│   ├── database/                           # Standalone database utilities & backward compatibility
│   │   ├── __init__.py
│   │   ├── connection.py                   # Pooled connection alias
│   │   ├── init_db.py                      # Standalone CLI database initialization runner
│   │   ├── repository.py                   # Repository alias
│   │   └── schema.sql                      # Standalone SQL schema definition
│   ├── ml/                                 # Custom Machine Learning Pipeline (No Scikit-Learn)
│   │   ├── __init__.py                     # Exposes models, metrics, and persistence loaders
│   │   ├── data_split.py                   # Deterministic reproducible stratified splitting
│   │   ├── eda.py                          # Exploratory Data Analysis script and summary generator
│   │   ├── final_evaluation.py             # Outer train and independent test evaluation (N=656)
│   │   ├── imputation.py                   # Manual MeanImputer and MedianImputer (zero leakage)
│   │   ├── logistic_regression.py          # Manual Logistic Regression with batch gradient descent
│   │   ├── metrics.py                      # Manual evaluation metrics (Acc, F1, ROC-AUC, etc.)
│   │   ├── random_forest.py                # Manual Decision Tree & Random Forest Classifier
│   │   ├── scaling.py                      # Manual StandardScaler and MinMaxScaler
│   │   ├── serialization.py                # Pure Python JSON model persistence & deserialization
│   │   ├── svm.py                          # Manual Support Vector Machine (SMO + RBF/Linear)
│   │   ├── test_algorithm_compatibility.py # Unified algorithm interface compatibility tests
│   │   ├── test_data_split.py              # Unit tests for stratified splitting
│   │   ├── test_final_evaluation.py        # Unit tests for outer test evaluation
│   │   ├── test_imputation.py              # Unit tests for mean/median imputation
│   │   ├── test_logistic_regression.py     # Unit tests for custom Logistic Regression
│   │   ├── test_metrics.py                 # Unit tests for custom classification metrics
│   │   ├── test_model_persistence.py       # Unit tests for Phase 5 JSON serialization & invariance
│   │   ├── test_random_forest.py           # Unit tests for custom Random Forest
│   │   ├── test_scaling.py                 # Unit tests for custom feature scaling
│   │   ├── test_svm.py                     # Unit tests for custom SVM
│   │   ├── test_tuning.py                  # Unit tests for hyperparameter tuning suite
│   │   └── tune_models.py                  # Nested validation & hyperparameter tuning
│   ├── tests/                              # Backend integration & API test suites
│   │   ├── __init__.py
│   │   ├── test_api.py                     # 21 unit & integration tests for Flask REST endpoints
│   │   └── test_database.py                # 12 unit & integration tests for MySQL auto-init & DAO
│   ├── .env.example                        # Environment variable configuration template
│   ├── requirements.txt                    # Authoritative Python backend dependencies
│   └── run.py                              # Flask development server runner entrypoint
├── data/
│   └── water_potability.csv                # Approved Kaggle dataset (3,276 records)
├── docs/
│   └── Purity-Docs/                        # Technical documentation & Nepal drinking water research notes
│       ├── kathmandu_nepal_general_drinking_water_studies.md
│       ├── nepal_drinking_water_research_studies.md
│       ├── phase6_1_backend_api.md          # Technical documentation for Flask REST API & inference
│       ├── phase6_2_database_integration.md # Technical documentation for MySQL auto-init & persistence
│       ├── water_potability_datasets.md
│       └── water_potability_findings (1).md
├── frontend/
│   ├── src/
│   │   ├── components/                     # Reusable React UI components
│   │   ├── pages/                          # Role-based application views
│   │   ├── App.jsx                         # Preliminary UI prototype
│   │   ├── index.css                       # Global styles
│   │   └── main.jsx                        # React entry point
│   ├── index.html
│   ├── package.json
│   ├── package-lock.json
│   └── vite.config.js
├── models/
│   └── final/                              # Transparent JSON model artifacts & metadata manifest
│       ├── logistic_regression.json        # Serialized weights, bias, threshold, and loss history
│       ├── manifest.json                   # Root catalog, dataset split parameters & schema registry
│       ├── preprocessing.json              # Fitted mean imputation and standard scaling moments
│       ├── random_forest.json              # 100 serialized decision trees (90,690 total nodes)
│       └── svm.json                        # 1,964 support vectors, dual coefficients, bias, RBF gamma
├── reports/
│   ├── eda/                                # Phase 2 Exploratory Data Analysis artifacts
│   │   ├── correlation_heatmap.png
│   │   ├── eda_summary.md
│   │   ├── feature_boxplots.png
│   │   ├── feature_distributions.png
│   │   ├── feature_distribution_by_potability.png
│   │   ├── missing_values.png
│   │   └── target_distribution.png
│   └── model_evaluation/                   # Phase 4 & 5 Validation, Tuning, Test & Persistence Reports
│       ├── baseline_metrics_comparison.png
│       ├── class_recall_comparison.png
│       ├── imputation_comparison.png
│       ├── logistic_regression_threshold_analysis.png
│       ├── phase4_1_baseline_validation.md
│       ├── phase4_1_results.json
│       ├── phase4_2_results.json
│       ├── phase4_2_tuning_results.md
│       ├── phase4_3_class_performance.png
│       ├── phase4_3_confusion_matrices.png
│       ├── phase4_3_final_results.json
│       ├── phase4_3_final_test_evaluation.md
│       ├── phase4_3_metrics_comparison.png
│       ├── phase4_3_roc_curves.png
│       ├── phase5_model_persistence.md     # Phase 5 Model Persistence and Invariance Report
│       ├── roc_curves_baseline.png
│       ├── svm_convergence_tradeoff.png
│       └── tuning_comparison.png
├── .gitignore
├── package.json                            # Root convenience scripts for frontend dev/build
├── requirements.txt                        # Root dependency file delegating to backend/requirements.txt
└── README.md                               # Authoritative project documentation
```

---

## Installation and Execution Instructions

### Prerequisites

- **Python:** v3.13 (verified with Python 3.13.9)
- **Node.js:** v18.0.0 or higher and **npm**
- **MySQL / MariaDB Server:** MySQL 8.0+ or MariaDB 10.4+ (local or network instance)

---

### 1. Python Environment Setup & Configuration

```bash
# 1. Navigate to the project root directory
cd purity

# 2. Create a Python virtual environment
# Windows (PowerShell):
py -3.13 -m venv .venv
# Linux / macOS:
python3 -m venv .venv

# 3. Install approved dependencies
# Windows (PowerShell):
.venv\Scripts\python.exe -m pip install -r requirements.txt
# Linux / macOS:
.venv/bin/python -m pip install -r requirements.txt

# 4. Configure environment variables
# Copy template from backend/.env.example to backend/.env (or root .env)
copy backend\.env.example backend\.env
```

> [!NOTE]
> Approved dependencies in [`backend/requirements.txt`](file:///d:/8TH%20SEM/project%20III/purity/backend/requirements.txt) are strictly limited to `numpy`, `pandas`, `matplotlib`, `flask`, `flask-cors`, `mysql-connector-python`, and `python-dotenv`. Third-party machine learning libraries (such as `scikit-learn` or `scipy`) are strictly prohibited.

---

### 2. Running Automated Unit and Integration Tests

The test suite contains **269 automated tests** achieving a **100% pass rate** across all machine learning algorithms, serialization invariance, REST API endpoints, and database auto-initialization:

```bash
# Run the entire backend test suite (269 tests across ML, API, and Database):
.venv\Scripts\python.exe -m unittest discover -s backend -p "test_*.py"

# Run custom machine learning pipeline unit tests (236 tests):
.venv\Scripts\python.exe -m unittest discover -s backend/ml -p "test_*.py"

# Run Flask REST API and MySQL database integration tests (33 tests):
.venv\Scripts\python.exe -m unittest discover -s backend/tests -p "test_*.py"
```

You can also run individual test modules directly:
```bash
# Custom ML components:
.venv\Scripts\python.exe -m unittest backend/ml/test_logistic_regression.py
.venv\Scripts\python.exe -m unittest backend/ml/test_svm.py
.venv\Scripts\python.exe -m unittest backend/ml/test_random_forest.py
.venv\Scripts\python.exe -m unittest backend/ml/test_metrics.py
.venv\Scripts\python.exe -m unittest backend/ml/test_model_persistence.py

# Backend API & Database:
.venv\Scripts\python.exe -m unittest backend/tests/test_api.py
.venv\Scripts\python.exe -m unittest backend/tests/test_database.py
```

---

### 3. Starting the Flask RESTful Backend Server

```bash
# Start the development server (loads model bundle and initializes MySQL automatically):
.venv\Scripts\python.exe backend/run.py

# Or run via Flask CLI:
.venv\Scripts\python.exe -m flask --app backend.run:app run --port 5000
```

The server initializes on `http://localhost:5000`. On boot, it automatically:
1. Loads the finalized JSON model bundle (`load_final_model_bundle()`) as a persistent in-memory singleton.
2. Connects to MySQL, creates `purity_db` and `prediction_history` if missing, and establishes the connection pool.

#### (Optional) Standalone Database Initializer:
```bash
.venv\Scripts\python.exe backend/database/init_db.py
```

#### Example API Requests:

```bash
# 1. Health check (verifies service, model service, and database connection):
curl http://localhost:5000/api/health

# 2. Model metadata and schema inspection:
curl http://localhost:5000/api/models

# 3. Multimodel prediction with automatic database persistence:
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "ph": 7.25,
      "Hardness": 185.0,
      "Solids": 19500.0,
      "Chloramines": 6.95,
      "Sulfate": 315.0,
      "Conductivity": 425.0,
      "Organic_carbon": 12.8,
      "Trihalomethanes": 63.0,
      "Turbidity": 3.4
    }
  }'

# 4. Retrieve paginated assessment history:
curl "http://localhost:5000/api/history?limit=10&offset=0"
```

---

### 4. Running Machine Learning Pipeline Scripts

```bash
# 1. Run Exploratory Data Analysis (generates figures in reports/eda/):
.venv\Scripts\python.exe -m backend.ml.eda

# 2. Run Hyperparameter Tuning & Validation Baseline (evaluates grids on inner validation split):
.venv\Scripts\python.exe -m backend.ml.tune_models

# 3. Run Final Model Training & Independent Test Evaluation (evaluates on reserved 656-sample test partition):
.venv\Scripts\python.exe -m backend.ml.final_evaluation

# 4. Rebuild and Persist Final Model Artifacts to models/final/ (zero leakage, outer training only):
.venv\Scripts\python.exe -c "from backend.ml.serialization import build_and_persist_final_models; build_and_persist_final_models()"
```

---

### 5. Running the Frontend Development Server

```bash
# From project root:
npm run dev

# Or directly from the frontend directory:
cd frontend
npm install
npm run dev
```

Open the displayed local URL in your browser (typically `http://localhost:5173`).

---

## Development Roadmap

The project follows a 12-phase development sequence. Status indicators reflect the verified state of the workspace:

- [x] **Phase 1: Environment and Project Setup** *(Completed)*  
  - [x] Project scope, academic guidelines, and custom ML architecture defined.
  - [x] Clean Python 3.13.9 virtual environment created with approved packages (no Scikit-learn).
  - [x] Approved dataset (`data/water_potability.csv` – 3,276 records) added and verified.
  - [x] React + Vite frontend environment configured.
- [x] **Phase 2: Dataset Exploration and Preprocessing Pipeline** *(Completed)*  
  - [x] Comprehensive Exploratory Data Analysis implemented ([`eda.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/ml/eda.py)) with 6 visual reports in `reports/eda/`.
  - [x] Deterministic reproducible stratified train-test splitting ([`data_split.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/ml/data_split.py)).
  - [x] Custom zero-leakage `MeanImputer` and `MedianImputer` ([`imputation.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/ml/imputation.py)).
  - [x] Custom `StandardScaler` and `MinMaxScaler` ([`scaling.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/ml/scaling.py)).
  - [x] Unit test suites with 100% pass rate.
- [x] **Phase 3: Custom Logistic Regression Implementation** *(Completed)*  
  - [x] Sigmoid activation, binary cross-entropy loss with log-sum-exp stabilization.
  - [x] Vectorized batch gradient descent, probability estimation, and thresholding ([`logistic_regression.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/ml/logistic_regression.py)).
  - [x] 33 passing unit tests ([`test_logistic_regression.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/ml/test_logistic_regression.py)).
- [x] **Phase 4: Custom Support Vector Machine (SVM) Implementation** *(Completed)*  
  - [x] Vectorized Sequential Minimal Optimization (SMO) algorithm ([`svm.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/ml/svm.py)).
  - [x] Linear and Gaussian/RBF kernel implementations.
  - [x] KKT constraint verification, support vector extraction, and decision margins.
  - [x] 37 passing unit tests ([`test_svm.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/ml/test_svm.py)).
- [x] **Phase 5: Custom Random Forest Implementation** *(Completed)*  
  - [x] Custom binary decision tree with Gini impurity reduction and recursive splitting.
  - [x] Bootstrap sampling with replacement and random feature subsampling ($\sqrt{p}=3$).
  - [x] Majority voting aggregation, vote-proportion probability scores, and Gini feature importances ([`random_forest.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/ml/random_forest.py)).
  - [x] 39 passing unit tests ([`test_random_forest.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/ml/test_random_forest.py)).
  - [x] Unified algorithm compatibility verification ([`test_algorithm_compatibility.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/ml/test_algorithm_compatibility.py)).
- [x] **Phase 6: Model Evaluation, Hyperparameter Tuning & Final Test Benchmarking** *(Completed)*  
  - [x] Complete custom metrics suite from scratch ([`metrics.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/ml/metrics.py): Accuracy, Precision, Recall, F1, Balanced Accuracy, continuous ROC-AUC via Wilcoxon-Mann-Whitney).
  - [x] Baseline validation on nested 80:20 split ($2,096$ train / $524$ val).
  - [x] Hyperparameter tuning across grids for LR, SVM, and RF ([`tune_models.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/ml/tune_models.py)).
  - [x] Final retraining on 2,620 training records and independent evaluation on isolated 656-sample test partition ([`final_evaluation.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/ml/final_evaluation.py)).
  - [x] Analytical markdown reports, JSON metric records, and 11 evaluation charts generated in `reports/model_evaluation/`.
- [x] **Phase 7: Model Persistence and Transparent JSON Serialization** *(Completed)*  
  - [x] Zero-dependency JSON serialization engine ([`serialization.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/ml/serialization.py)) replacing unsafe `pickle`/`joblib`.
  - [x] Preprocessing and models fitted strictly on 2,620 outer training records with quarantined test partition.
  - [x] Serialized artifacts generated in [`models/final/`](file:///d:/8TH%20SEM/project%20III/purity/models/final) (`manifest.json`, `preprocessing.json`, `logistic_regression.json`, `svm.json`, `random_forest.json`).
  - [x] Exact mathematical prediction equivalence verified on 50 independent samples ($\Delta \le 1.0 \times 10^{-12}$, 100% class match).
  - [x] 11 dedicated persistence tests ([`test_model_persistence.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/ml/test_model_persistence.py)) passing (100%).
  - [x] Comprehensive documentation in [`reports/model_evaluation/phase5_model_persistence.md`](file:///d:/8TH%20SEM/project%20III/purity/reports/model_evaluation/phase5_model_persistence.md).
- [x] **Phase 8: MySQL Database Design and Schema Integration** *(Completed)*  
  - [x] Relational schema designed for assessment tracking (`prediction_history` table with 18 columns, exact decimal metrics, and timestamp index).
  - [x] Zero-manual-setup automatic database (`purity_db`) and table creation implemented in [`initializer.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/app/database/initializer.py).
  - [x] Idempotent and non-destructive initialization preserving existing data without drops.
  - [x] Thread-safe MySQL connection pool manager implemented with `mysql-connector-python` ([`connection.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/app/database/connection.py)).
  - [x] Decoupled offline resilience: model inference operates seamlessly with `history_saved: false` if MySQL is unavailable.
  - [x] 12 comprehensive unit and integration tests passing ([`test_database.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/tests/test_database.py)).
  - [x] Comprehensive documentation in [`docs/Purity-Docs/phase6_2_database_integration.md`](file:///d:/8TH%20SEM/project%20III/purity/docs/Purity-Docs/phase6_2_database_integration.md).
- [x] **Phase 9: Flask Backend and RESTful API Development** *(Completed)*  
  - [x] Modular Application Factory pattern implemented in [`backend/app/__init__.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/app/__init__.py) with environment configs.
  - [x] Thread-safe singleton `ModelService` preloading `models/final/` once at startup for fast in-memory inference.
  - [x] Canonical 9-parameter validation engine ([`validation.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/app/utils/validation.py)) with strict typing, boolean/inf rejection, and frozen training mean imputation for null values.
  - [x] RESTful API endpoints implemented: `GET /api/health`, `GET /api/models`, `POST /api/predict`, `GET /api/history`, `GET /api/history/<id>`.
  - [x] Standardized JSON error response contract (`code`, `message`, `details`).
  - [x] Development server entrypoint ([`run.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/run.py)) and configuration template ([`.env.example`](file:///d:/8TH%20SEM/project%20III/purity/backend/.env.example)).
  - [x] 21 comprehensive API unit and integration tests passing ([`test_api.py`](file:///d:/8TH%20SEM/project%20III/purity/backend/tests/test_api.py)).
  - [x] Comprehensive documentation in [`docs/Purity-Docs/phase6_1_backend_api.md`](file:///d:/8TH%20SEM/project%20III/purity/docs/Purity-Docs/phase6_1_backend_api.md).
- [ ] **Phase 10: React Frontend Planning, Design, and Development** *(In Progress / Next Phase)*  
  - [ ] Plan and approve UI design, screen flow, navigation, and role-based views.
  - [ ] Build User/Assessor portal: sample submission form, validation feedback, prediction results, and assessment history.
  - [ ] Build Admin dashboard: user management, sample logs, and model performance charts.
- [ ] **Phase 11: End-to-End Prediction Service, Standards Assessment, and Reports** *(Planned)*  
  - [ ] Connect React frontend to Flask prediction endpoints for Individual and Comparative modes.
  - [ ] Implement automated parameter-level comparison against verified NDWQS 2079 and WHO standards.
  - [ ] Interactive visualizations for water quality parameters and model comparisons.
  - [ ] Formatted, viewable, and printable assessment reports.
- [ ] **Phase 12: System Integration Testing, Security Verification, and Final Refinement** *(Planned)*  
  - [ ] End-to-end integration tests between React frontend, Flask backend, and MySQL database.
  - [ ] API security audit, authentication checks, and database transaction verification.
  - [ ] Final academic report preparation and presentation alignment.

---

## Optional Future Enhancements

The following features are outside the mandatory Project III scope, but may be explored after all core requirements are completed:

- Local model explainability visualizations (e.g., custom Shapley-inspired or perturbation-based feature contribution bars).
- Regional water quality presets for educational comparisons against Nepal water profiles (kept strictly separate from ML training).
- Exportable PDF report generation for assessed water samples.
- Progressive Web App (PWA) offline assessment caching.

---

## References

1. **Kadiwal, A.** *Water Potability Dataset (`water_potability.csv`).* Kaggle. https://www.kaggle.com/datasets/adityakadiwal/water-potability
2. **Government of Nepal (2079 BS / 2022).** *National Drinking Water Quality Standards (NDWQS), 2079 and Implementation Directives.* Ministry of Water Supply / Department of Water Supply and Sewerage Management.
3. **World Health Organization (2022).** *Guidelines for Drinking-water Quality: Fourth Edition Incorporating the First and Second Addenda.* Geneva: World Health Organization.
4. **Katwal, K., Thapa, A., Pokharel, B., Ghimire, N., & Dhungana, U. (2025).** *Ground Water Quality Data of Kathmandu Valley for Various Source Utilized by Kathmandu Upatyaka Khanepani Limited (KUKL).* PANGAEA. https://doi.pangaea.de/10.1594/PANGAEA.983648
5. **Warner, N. R., Levy, J., Harpp, K., & Farruggia, F. (2008).** *Drinking water quality in Nepal's Kathmandu Valley: a survey and assessment of selected controlling site characteristics.* Water International, 33(3), 321–334.
6. **Adhikari, S., et al. (2025).** *Microbial and Chemical Water Quality Assessments Across the Rural and Urban Areas of Nepal: A Scoping Review.* International Journal of Environmental Research and Public Health, 22(10), 1526.
