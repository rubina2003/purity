# Phase 4.3 – Final Model Training and Independent Test Evaluation Report

**Project:** Purity – Water Quality Classification and Potability Prediction System  
**Academic Context:** Tribhuvan University, BCA 8th Semester, Project III  
**Evaluation Scope:** Complete Independent Evaluation on Reserved Outer Test Partition ($N=656$)  
**Status:** Completed and Audited  
**Date:** November 2026  

---

## Executive Summary

Phase 4.3 accomplishes the independent evaluation of the three custom classification algorithms developed from scratch for the Purity system:
1. **Manual Logistic Regression (`LR-2`)**
2. **Manual Support Vector Machine with RBF Kernel (`SVM-3`)**
3. **Manual Random Forest Classifier (`RF-Base`)**

Each model was retrained on the complete outer training pool of **2,620 records** using **Mean Imputation and Manual Standard Scaling** fitted strictly on training data. Once trained and finalized, the models were evaluated on the reserved outer test partition of **656 records** ($400$ non-potable, $256$ potable), which remained strictly isolated throughout Phase 2, Phase 3, Phase 4.1, and Phase 4.2.

### Summary of Observed Empirical Results:
- **Support Vector Machine (`SVM-3`):** Satisfied the Karush-Kuhn-Tucker (KKT) dual optimality conditions within the configured tolerance ($\text{tol}=0.05$) across the 2,620 training records (`converged_ = True` at pass 394). On this specific 656-record test partition, it achieved the highest overall accuracy ($68.14\%$), highest continuous ROC-AUC ($0.6802$), and highest potable-class precision ($70.80\%$). It produced 33 false-positive potability errors and 176 false-negative errors.
- **Random Forest (`RF-Base`):** On the same test partition, it achieved the highest balanced accuracy ($0.6213$), highest macro F1-score ($0.6196$), and highest potable-class recall ($37.50\%$). It correctly identified 96 potable water instances (compared to 80 by SVM), while producing 53 false-positive errors and 160 false-negative errors.
- **Logistic Regression (`LR-2`):** Completed its fixed 1,000-epoch gradient descent schedule, reaching a final binary cross-entropy loss of $0.66674$. Under the standard decision threshold ($\tau = 0.50$), all test samples produced predicted potable probabilities strictly below 0.50, resulting in all 656 test records being predicted as Class 0 (non-potable). On this test partition, it demonstrated weak discriminative performance with accuracy $0.6098$ (matching the majority-class proportion), balanced accuracy $0.5000$, potable recall $0.0000$, and test ROC-AUC $0.4934$.
- **Academic Model Comparison:** The experimental results show an observed trade-off between SVM and Random Forest on this test set. The choice between them depends on which evaluation metric is prioritized: SVM achieved higher potable precision with fewer false positives, whereas Random Forest achieved higher potable recall and balanced accuracy. No single model universally dominated across all evaluation criteria, and neither should be interpreted as an operational drinking-water certification tool.

---

## 1. Introduction and Objectives

In strict compliance with Tribhuvan University BCA Project III guidelines, the Purity system implements custom classification architectures without third-party machine learning frameworks (no Scikit-learn, SciPy, Seaborn, imbalanced-learn, TensorFlow, or PyTorch). 

The primary objectives of Phase 4.3 are:
1. **Outer Split Verification:** Verify the structural integrity and zero-leakage isolation of the established 80:20 stratified outer partition ($2,620$ train vs. $656$ test).
2. **Leakage-Safe Preprocessing:** Fit the Mean Imputer and Manual Standard Scaler solely on the outer training pool, extracting frozen statistical parameters and transforming the reserved test set without reference to test statistics.
3. **Full Training Execution:** Retrain the three approved hyperparameter configurations from Phase 4.2 on the unified 2,620 training records and record execution metrics (convergence status, stopping criteria, training duration, support vector distribution, and tree depths).
4. **Independent Evaluation:** Evaluate each final model on the 656 reserved test records, computing comprehensive classification metrics and continuous ROC-AUC using Wilcoxon-Mann-Whitney ranking statistics.
5. **Academic Comparison:** Objectively analyze observed trade-offs between precision, recall, false positives, and false negatives in water potability classification.

---

## 2. Dataset and Outer Partition Architecture

The system utilizes the approved Kaggle Water Potability Dataset consisting of 3,276 records characterized by 9 physicochemical parameters and a binary target label (`Potability`):

### 2.1 Canonical Feature Ordering
Every preprocessing transformation and algorithm enforces the canonical feature schema:
1. `ph`: Acidity/Alkalinity measure (pH units)
2. `Hardness`: Capacity to precipitate soap (mg/L)
3. `Solids`: Total dissolved solids – TDS (ppm)
4. `Chloramines`: Chemical disinfectant concentration (ppm)
5. `Sulfate`: Dissolved sulfate mineral concentration (mg/L)
6. `Conductivity`: Electrical conductivity ($\mu\text{S/cm}$)
7. `Organic_carbon`: Total organic carbon – TOC (ppm)
8. `Trihalomethanes`: Disinfection byproduct concentration ($\mu\text{g/L}$)
9. `Turbidity`: Measure of light emitting properties / clarity (NTU)

### 2.2 Partition Stratification
The outer partition was recreated using the custom deterministic stratified splitting algorithm (`backend.ml.data_split.load_and_split_data`) with `test_size=0.20` and `random_state=42`.

| Partition | Total Records | Class 0 (Non-Potable) | Class 1 (Potable) | Ratio (0:1) |
|:---|---:|---:|---:|:---:|
| **Full Approved Dataset** | **3,276** | 1,998 (60.99%) | 1,278 (39.01%) | 1.563 : 1 |
| **Outer Training Pool** | **2,620** | 1,598 (60.99%) | 1,022 (39.01%) | 1.564 : 1 |
| **Reserved Outer Test Partition** | **656** | 400 (60.98%) | 256 (39.02%) | 1.563 : 1 |

```
Index Disjointness Check: 0 overlapping indices (Strict Leakage Prevention Verified)
Union Coverage Check: 3,276 / 3,276 records (100% complete coverage)
```

---

## 3. Approved Final Model Configurations

The hyperparameter configurations selected in Phase 4.2 were strictly maintained:

### 3.1 Logistic Regression (`LR-2`)
- **Algorithm Class:** `ManualLogisticRegression`
- **Learning Rate ($\alpha$):** $0.05$
- **Optimization Epochs:** $1,000$ (Full batch gradient descent)
- **Decision Threshold ($\tau$):** $0.50$ (Standard classification threshold; exploratory validation thresholds such as $0.40$ were not applied)
- **Loss Formulation:** Numerically stable binary cross-entropy with log-sum-exp stabilization.

### 3.2 Support Vector Machine (`SVM-3`)
- **Algorithm Class:** `ManualSVM`
- **Kernel Function:** Radial Basis Function (RBF / Gaussian Kernel)
- **Soft-Margin Penalty ($C$):** $1.0$
- **KKT Tolerance ($\text{tol}$):** $0.05$
- **Kernel Coefficient ($\gamma$):** `'scale'` ($\gamma = \frac{1}{n_{\text{features}} \cdot \text{Var}(X)} = \frac{1}{9 \cdot 1.0} = 0.11111$)
- **Max Consecutive Passes ($max\_passes$):** $3$
- **Max Total Passes ($max\_iter$):** $500$
- **Boundary Epsilon ($\alpha\_eps$):** $1\times 10^{-5}$

### 3.3 Random Forest (`RF-Base`)
- **Algorithm Class:** `ManualRandomForest`
- **Number of Estimators ($B$):** $100$ individual binary decision trees
- **Maximum Depth:** `None` (Trees expanded until pure or leaf constraints met)
- **Minimum Samples to Split:** $2$
- **Minimum Samples per Leaf:** $1$
- **Feature Subspace Size:** `'sqrt'` ($\lfloor\sqrt{9}\rfloor = 3$ candidate features randomly evaluated per split node)
- **Bootstrap Sampling:** $N=2,620$ samples drawn with replacement per tree
- **Random State:** $42$ (Deterministic NumPy random generator)
- **Decision Aggregation:** Unweighted majority voting

---

## 4. Preprocessing Methodology and Training-Derived Statistics

Following the provisional Phase 4.2 pipeline decision, **Mean Imputation with Manual Standard Scaling** was applied. In accordance with leakage-prevention standards, all statistical parameters were calculated exclusively on the 2,620 training records:

$$\hat{\mu}_j = \frac{1}{m_{\text{obs}, j}} \sum_{i \in \text{Obs}_j} x_{i, j}$$

$$\hat{\sigma}_j = \sqrt{\frac{1}{m} \sum_{i=1}^m (x_{i, j}^{\text{imp}} - \bar{x}_j^{\text{imp}})^2}$$

Because missing values in training feature $j$ are imputed with the training sample mean $\hat{\mu}_j$, the overall arithmetic mean of the imputed training feature $\bar{x}_j^{\text{imp}}$ is mathematically identical to the imputation mean $\hat{\mu}_j$:

$$\bar{x}_j^{\text{imp}} = \frac{1}{m} \left( \sum_{i \in \text{Obs}_j} x_{i, j} + m_{\text{miss}, j} \cdot \hat{\mu}_j \right) = \frac{1}{m} (m_{\text{obs}, j} \hat{\mu}_j + m_{\text{miss}, j} \hat{\mu}_j) = \hat{\mu}_j$$

Both values are reported side-by-side in Table 1 for clarity.

### Table 1: Training-Derived Preprocessing Parameters (Frozen for Inference)

| Feature (in Canonical Order) | Missing in Train | Training Imputation Mean ($\hat{\mu}_j$) | Training Scaling Mean ($\bar{x}_j^{\text{imp}}$) | Training Scaling Std ($\hat{\sigma}_j$) | Zero-Variance Flag |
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

The reserved outer test partition was imputed using $\hat{\mu}_j$ and scaled using $z = \frac{x - \bar{x}_j^{\text{imp}}}{\hat{\sigma}_j}$. No test-partition distributions influenced these parameters.

---

## 5. Final Model Training Execution

All three classifiers were fitted independently on the preprocessed 2,620-record training pool ($X_{\text{train\_proc}} \in \mathbb{R}^{2620 \times 9}, y_{\text{train}} \in \{0, 1\}^{2620}$).

### Table 2: Training Execution and Convergence Metrics

| Model Candidate | Algorithm | Training Duration | Completion / Convergence Status | Stopping Iteration / Passes | Updates Executed | Model Architecture Details |
|:---|:---|---:|:---:|:---:|---:|:---|
| **`LR-2`** | Logistic Regression | 0.1688 s | Completed fixed 1,000-epoch schedule | 1,000 epochs | 1,000 updates | Loss decreased smoothly to final value 0.66674, Bias: -0.44885, Weights $L_2$ Norm: 0.12675 |
| **`SVM-3`** | Support Vector Machine | 12.4778 s | **True (KKT satisfied at tol=0.05)** | Pass 394 (3 clean passes) | 15,588 updates | 1,964 Support Vectors (74.96%), Bias: -0.02029 |
| **`RF-Base`** | Random Forest | 23.4834 s | Completed (all trees built) | 100 trees | 90,690 total nodes | Mean Depth: 27.05, Max Depth: 35, Mean Nodes/Tree: 906.9 |

### 5.1 Algorithmic Status Details

- **Logistic Regression Convergence Note:** The `ManualLogisticRegression` implementation does not employ an early stopping criterion or tolerance-based termination condition. It executes a fixed number of epochs (`epochs=1000`). During training, cross-entropy loss decreased monotonically from its initial zero-weight loss ($\ln(2) \approx 0.69315$) to $0.66674$ with diminishing gradient magnitudes. It is therefore described as having completed its configured 1,000-epoch training schedule, rather than having achieved formal convergence via an early-stopping rule.
- **SVM KKT Convergence Details:** In `ManualSVM`, `self.converged_` evaluates to `True` if and only if two conditions are met upon termination: (1) consecutive passes without alpha updates reaches `max_passes=3`, and (2) all 2,620 training instances satisfy the dual Karush-Kuhn-Tucker (KKT) optimality conditions within the configured tolerance $\text{tol}=0.05$. On the full outer training pool, the optimizer satisfied all conditions at pass 394 (out of `max_iter=500`). The model retained 1,964 support vectors ($74.96\%$), reflecting the substantial degree of overlap between class distributions in the feature space.

---

## 6. Independent Test Evaluation Results

The frozen models were evaluated on the reserved outer test partition ($N=656$: $400$ Class 0, $256$ Class 1).

### 6.1 Confusion Matrices

The test confusion matrices are defined with rows representing ground-truth labels and columns representing predicted labels:
- **True Negative (TN):** Non-potable water correctly classified as non-potable.
- **False Positive (FP):** Non-potable water incorrectly classified as potable.
- **False Negative (FN):** Potable water incorrectly classified as non-potable.
- **True Positive (TP):** Potable water correctly classified as potable.

#### Table 3: Test Confusion Matrices ($N=656$)

| Model Candidate | TN | FP | FN | TP | Total Non-Potable ($N_0$) | Total Potable ($N_1$) | Total Predictions |
|:---|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression (`LR-2`)** | 400 | 0 | 256 | 0 | 400 | 256 | 656 |
| **Support Vector Machine (`SVM-3`)** | 367 | 33 | 176 | 80 | 400 | 256 | 656 |
| **Random Forest (`RF-Base`)** | 347 | 53 | 160 | 96 | 400 | 256 | 656 |

---

### 6.2 Complete Classification Metrics

In binary classification with unweighted macro averaging across both classes, **Macro Recall and Balanced Accuracy are mathematically equivalent**:

$$\text{Balanced Accuracy} = \frac{\text{Recall}_0 + \text{Recall}_1}{2} = \text{Macro Recall}$$

Both labels are retained in the table below for clarity with standard reporting conventions, but they represent the same underlying measurement.

$$\text{Class 0 Precision} = \frac{TN}{TN + FN}, \quad \text{Class 0 Recall} = \frac{TN}{TN + FP}, \quad \text{Class 0 F1} = \frac{2 \cdot P_0 \cdot R_0}{P_0 + R_0}$$

$$\text{Class 1 Precision} = \frac{TP}{TP + FP}, \quad \text{Class 1 Recall} = \frac{TP}{TP + FN}, \quad \text{Class 1 F1} = \frac{2 \cdot P_1 \cdot R_1}{P_1 + R_1}$$

$$\text{Macro Precision} = \frac{P_0 + P_1}{2}, \quad \text{Macro F1} = \frac{\text{F1}_0 + \text{F1}_1}{2}$$

#### Table 4: Final Independent Test Performance Metrics ($N=656$)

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
| **Macro-Averaged Recall** *(equiv. to Bal. Acc.)* | 0.5000 | 0.6150 | **0.6213** | **`RF-Base`** |
| **Macro-Averaged F1-Score** | 0.3788 | 0.6060 | **0.6196** | **`RF-Base`** |
| **Continuous ROC-AUC** | 0.4934 | **0.6802** | 0.6678 | **`SVM-3`** |
| **Training Duration** | **0.1688 s** | 12.4778 s | 23.4834 s | `LR-2` (fastest) |
| **Continuous Score Output Type** | Model-estimated Sigmoid Probability | Uncalibrated Raw Decision Margin | Uncalibrated Tree-Vote Proportions | Distinct mathematical representations |

---

## 7. Comparative Analysis and Academic Discussion

### 7.1 Cross-Phase Validation Consistency
Comparing the Phase 4.2 validation results ($N=524$) with the Phase 4.3 independent test results ($N=656$) provides evidence of consistency across the available partitions:

#### Table 5: Validation (Phase 4.2) vs. Independent Test (Phase 4.3) Performance

| Algorithm & Model | Metric | Validation ($N=524$) | Independent Test ($N=656$) | Delta ($\Delta = \text{Test} - \text{Val}$) | Consistency Assessment |
|:---|:---|:---:|:---:|:---:|:---|
| **Logistic Regression (`LR-2`)** | Accuracy | 0.6164 | 0.6098 | -0.0066 | Consistent all-negative classification |
| | Balanced Accuracy | 0.5074 | 0.5000 | -0.0074 | Near 0.50 threshold baseline |
| | ROC-AUC | 0.4808 | 0.4934 | +0.0126 | Weak ranking performance confirmed |
| **SVM (`SVM-3`)** | Accuracy | 0.6756 | 0.6814 | +0.0058 | Broadly consistent on both partitions |
| | Balanced Accuracy | 0.6073 | 0.6150 | +0.0077 | Broadly consistent on both partitions |
| | Class 1 Precision | 0.6932 | 0.7080 | +0.0148 | Consistent potable precision (~70%) |
| | ROC-AUC | 0.6993 | 0.6802 | -0.0191 | Modest change across partitions |
| **Random Forest (`RF-Base`)** | Accuracy | 0.6927 | 0.6753 | -0.0174 | Slight drop; approximately consistent |
| | Balanced Accuracy | 0.6365 | 0.6213 | -0.0152 | Retains top balanced accuracy on test set |
| | Class 1 Recall | 0.3824 | 0.3750 | -0.0074 | Consistent potable recall (~37.5%) |
| | ROC-AUC | 0.6887 | 0.6678 | -0.0209 | Modest change across partitions |

**Scope of Generalization:** Performance metrics showed approximate consistency between the validation and final test evaluations, with performance deltas ranging from $-0.0209$ (for Random Forest ROC-AUC) to $+0.0148$ (for SVM potable precision). While these modest differences provide encouraging empirical evidence of broad consistency across the two partitions used in this study, they do not establish statistical significance or universal generalization across independent real-world water distribution networks, geographical regions, seasonal shifts, or unobserved water sources.

---

### 7.2 Interpretation of Accuracy in an Imbalanced Setting
In this dataset, non-potable water constitutes $60.98\%$ ($400/656$) of the test partition. A naive baseline model that always predicts Class 0 achieves:
- Accuracy: **$60.98\%$**
- Balanced Accuracy: **$50.00\%$**
- Potable Recall: **$0.00\%$**
- Potable Precision: **$0.00\%$**

Under its selected threshold of $\tau = 0.50$, `ManualLogisticRegression` matched this behavior, predicting all 656 test records as non-potable. It achieved $60.98\%$ accuracy while identifying zero potable samples ($TP=0$). This illustrates why overall accuracy alone is insufficient for evaluating binary classification models on imbalanced data. Balanced accuracy, class-specific precision/recall, and macro F1 provide necessary complementary context.

---

### 7.3 Observed Trade-Offs Between Precision and Recall
The test results illustrate the practical trade-off between the two best-performing models on this test partition:

1. **Potable Precision and False Positives:**
   - In drinking-water evaluation, a False Positive occurs when contaminated (non-potable) water is classified as potable.
   - On this test set, **`SVM-3` achieved a potable precision of $70.80\%$**, producing **33 false positives** (out of 400 actual non-potable samples). This means that among the 113 samples SVM predicted as potable, 80 were potable and 33 were non-potable.
   - This precision score is an observed empirical result on this specific test set, not an absolute guarantee or a calibrated confidence probability.
   - **`RF-Base` achieved a potable precision of $64.43\%$**, producing **53 false positives** (out of 400 actual non-potable samples).

2. **Potable Recall and False Negatives:**
   - A False Negative occurs when clean, potable water is classified as non-potable.
   - On this test set, **`RF-Base` achieved a potable recall of $37.50\%$**, identifying **96 true positives** and producing **160 false negatives** (out of 256 actual potable samples).
   - **`SVM-3` achieved a potable recall of $31.25\%$**, identifying **80 true positives** and producing **176 false negatives** (out of 256 actual potable samples).

Rather than designating one model as universally superior, the empirical evidence demonstrates that SVM produced fewer false-positive errors on this test partition, while Random Forest achieved higher potable detection and balanced accuracy.

---

### 7.4 Discriminative Performance of Logistic Regression
On both the validation partition and the final test partition, the tested configuration of `ManualLogisticRegression` ($\alpha=0.05, \text{epochs}=1000, \tau=0.50$) demonstrated weak discriminative performance:
- Under the configured decision threshold ($\tau = 0.50$), all 656 test records produced predicted potable probabilities strictly below 0.50, resulting in zero positive predictions ($TP=0, FP=0$) and 100% non-potable classifications ($TN=400, FN=256$).
- The structured test artifact (`phase4_3_final_results.json`) records the discrete confusion matrix and continuous ROC-AUC ($0.4934$), but does not store the raw continuous probability vector or explicit minimum/maximum probability bounds for the test partition; specific numeric probability range assertions on the test set are unsupported by the saved artifacts and are omitted.
- Its test ROC-AUC was $0.4934$, which is near the $0.50$ random-classifier baseline.

This indicates that this particular linear model configuration, operating directly on the standardized physicochemical features without interaction terms or non-linear basis expansions, did not achieve useful class separation. This finding characterizes the performance of this tested configuration; it does not constitute a mathematical proof that the feature space is fundamentally inseparable or that all possible linear formulations would perform similarly.

---

### 7.5 Random Forest Impurity-Based Feature Importances
The `ManualRandomForest` implementation calculates feature importances based on the total weighted reduction in Gini impurity accumulated across all splits in the 100 fitted decision trees:

$$\Delta I_G = I_G(\text{parent}) - \left(\frac{N_L}{N} I_G(\text{left}) + \frac{N_R}{N} I_G(\text{right})\right)$$

The normalized values from the model fitted on the outer training pool are:
1. `ph`: **$0.15014$** ($15.01\%$)
2. `Hardness`: **$0.12989$** ($12.99\%$)
3. `Sulfate`: **$0.12817$** ($12.82\%$)
4. `Chloramines`: **$0.12233$** ($12.23\%$)
5. `Solids`: **$0.12190$** ($12.19\%$)
6. `Conductivity`: **$0.09544$** ($9.54\%$)
7. `Organic_carbon`: **$0.08990$** ($8.99\%$)
8. `Trihalomethanes`: **$0.08257$** ($8.26\%$)
9. `Turbidity`: **$0.07965$** ($7.97\%$)

**Methodological Interpretation:** These importance values reflect how the fitted ensemble utilized the available features to reduce impurity during recursive partitioning on the training data. They describe internal split behavior of this specific forest; they do not establish causal relationships with water potability, do not prove that all nine features are strictly necessary, and do not demonstrate that potability is intrinsically multivariate.

---

## 8. Visualizations Summary

Four academic visualizations were generated using Matplotlib and saved directly in `reports/model_evaluation/`:

1. **`phase4_3_confusion_matrices.png`**  
   Side-by-side $2 \times 2$ heatmaps displaying absolute counts and overall percentages for all three models:
   - Logistic Regression showing all-negative predictions ($TN=400, FP=0, FN=256, TP=0$).
   - SVM displaying observed test classification counts ($TN=367, FP=33, FN=176, TP=80$).
   - Random Forest displaying observed test classification counts ($TN=347, FP=53, FN=160, TP=96$).

2. **`phase4_3_metrics_comparison.png`**  
   Grouped bar chart comparing Accuracy, Balanced Accuracy, Macro F1, and ROC-AUC across the three models against the 0.50 reference line.

3. **`phase4_3_class_performance.png`**  
   Dual-panel comparison of Class 0 (Non-potable) and Class 1 (Potable) Precision, Recall, and F1-Scores.

4. **`phase4_3_roc_curves.png`**  
   Empirical Receiver Operating Characteristic curves plotted across all unique score thresholds:
   - `SVM-3`: $\text{AUC} = 0.6802$ (calculated from raw decision margins).
   - `RF-Base`: $\text{AUC} = 0.6678$ (calculated from uncalibrated vote proportions).
   - `LR-2`: $\text{AUC} = 0.4934$ (calculated from model-estimated sigmoid probabilities).

---

## 9. Data Leakage and Integrity Audit

A post-evaluation audit verified the integrity of the experimental execution:

1. **Raw Dataset Immutability:** `data/water_potability.csv` remains strictly identical to the original file. No records were added, deleted, or altered.
2. **Deterministic Partitioning:** The outer split was generated using seed 42 with verified index disjointness ($0$ overlapping indices).
3. **Training-Only Preprocessing:** Imputer means and Scaler means/variances were calculated exclusively from `X_outer_train` ($N=2,620$). The imputer and scaler were then applied to `X_outer_test` in transform-only mode.
4. **Single-Pass Test Evaluation and Subsequent Audit Isolation:** The reserved outer test partition was accessed strictly once during the initial Phase 4.3 final evaluation. During this subsequent reporting and audit check:
   - No additional test predictions or re-evaluations were performed.
   - The test set was not used for retraining, tuning, threshold selection, or model selection.
   - The original final test results were preserved without alteration.
5. **No Prohibited Libraries:** Verification confirmed zero imports of `sklearn`, `scipy`, `seaborn`, `tensorflow`, or `torch`.
6. **Unified Test Set:** All three models were evaluated against the exact same 656 records.

---

## 10. Practical and Academic Limitations

To ensure an academically defensible presentation for Tribhuvan University BCA Project III, the following limitations are explicitly documented:

1. **Support Vector Density in SMO:**  
   `SVM-3` retained $1,964$ support vectors out of $2,620$ training samples ($74.96\%$). This high support vector density reflects substantial feature overlap between classes. While the model achieves satisfactory test metrics within its parameter configuration, inference requires computing $1,964$ RBF kernel evaluations per sample ($O(N_{\text{sv}} \cdot d)$), which is computationally more demanding than tree traversal.
2. **Observed Potable Recall Range:**  
   Across the three evaluated models under standard decision rules without synthetic oversampling, the observed potable recall ranged from $0.00\%$ (`LR-2`) to $31.25\%$ (`SVM-3`) and $37.50\%$ (`RF-Base`). This indicates that substantial portions of actual potable instances were classified as non-potable by the trained models on this test partition.
3. **Prototype Decision-Support Scope (No Safety Certification):**  
   This software system is an academic machine learning prototype developed as part of a bachelor-level project. It is intended solely as an analytical study in custom algorithm implementation and classification modeling. **It does not guarantee drinking water safety and does not replace official laboratory testing** (such as spectrophotometry, chromatography, or microbiological culture testing).
4. **Dataset Representation Boundaries:**  
   The Kaggle dataset contains physicochemical parameters that do not capture all relevant aspects of water quality. Specifically, it lacks microbiological indicators (such as *Escherichia coli* and total coliform bacteria) and regional contaminants (such as arsenic, iron, or seasonal monsoon turbidity surges) mandated by the Nepal National Drinking Water Quality Standards (NDWQS).

---

## 11. Conclusion

Phase 4.3 concludes the final training and independent test evaluation of the custom classification algorithms for the Purity project.

- **Model Comparison Summary:**
  - **Support Vector Machine (`SVM-3`)** achieved the highest overall accuracy ($68.14\%$), continuous ROC-AUC ($0.6802$), and potable precision ($70.80\%$), with 33 false positives on the test set.
  - **Random Forest (`RF-Base`)** achieved the highest balanced accuracy ($0.6213$), macro F1-score ($0.6196$), and potable recall ($37.50\%$), detecting 96 potable instances with 53 false positives on the test set.
  - **Logistic Regression (`LR-2`)** exhibited weak discriminative performance at threshold 0.50, predicting all test records as Class 0.
- **Academic Recommendation:** Rather than selecting a single universal winner, both SVM and Random Forest should be presented as models offering distinct, measurable trade-offs depending on whether higher potable precision (SVM) or higher potable sensitivity (Random Forest) is emphasized.
- **Project Status:** All Phase 4.3 evaluation and reporting tasks are complete. Model serialization, Flask backend API endpoint integration, and frontend connectivity remain strictly deferred pending user review and formal Phase 4.3 approval.
