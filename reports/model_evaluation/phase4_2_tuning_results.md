# Phase 4.2 – Hyperparameter Tuning and Model Selection Report

**Project:** Purity – Water Quality Classification and Potability Prediction System  
**Academic Context:** Tribhuvan University, BCA 8th Semester, Project III  
**Module:** Model Training, Validation, Evaluation and Comparison  
**Phase:** 4.2 – Hyperparameter Tuning & Model Selection (Audit & Finalization)  
**Status:** Completed, Audited & Verified  

---

## 1. Executive Summary and Scope Boundaries

The primary objective of **Phase 4.2** is to conduct controlled hyperparameter tuning, model selection, and empirical investigation for the three custom binary classifiers developed in Phase 3 (`ManualLogisticRegression`, `ManualSVM`, and `ManualRandomForest`) using the approved Kaggle Water Potability Dataset.

This phase builds upon the baseline benchmarks established in Phase 4.1 to:
1. Systematically investigate the optimization, training convergence, and decision boundary properties of each classifier.
2. Formally investigate and resolve the Support Vector Machine (SVM) Karush-Kuhn-Tucker (KKT) convergence condition identified in Phase 4.1, distinguishing verified converged configurations from non-converged experimental candidates.
3. Rigorously evaluate Random Forest candidates against the primary balanced classification metrics (Macro F1 and Balanced Accuracy), identifying specialized trade-offs between overall balance, continuous ROC-AUC ranking, and potable precision.
4. Provide a scientifically cautious interpretation of Logistic Regression performance and conduct an explicitly documented validation threshold sensitivity study.
5. Empirically compare preprocessing Pipeline A (Mean Imputation) versus Pipeline B (Median Imputation) across tuned candidate architectures, acknowledging where each strategy demonstrates specific modest advantages.

### Strict Scope Boundaries
- **No Scikit-learn or External ML Frameworks:** Strictly $0$ imports of Scikit-learn (`sklearn`), SciPy, Seaborn, imbalanced-learn, TensorFlow, or PyTorch. All training, optimization, tuning, and metric calculations were executed using our custom manual implementations.
- **Outer Test Partition Isolation:** The 656-record outer test partition established in Phase 2 was **strictly isolated and untouched**. No hyperparameter selection, preprocessing, prediction, or metric calculation was conducted on the reserved test set.
- **No Synthetic Oversampling:** No SMOTE or synthetic data generation was used.
- **No Final Model Retraining or Persistence:** Models have not yet been retrained on the full 2,620-record outer training set, and no model artifacts have been serialized to disk.

---

## 2. Dataset Partitions and Strict Data Protection

All tuning experiments were executed deterministically using the nested stratified partitioning protocol established in Phase 4.1:

| Partition | Record Count | Non-Potable (Class 0) | Potable (Class 1) | Class 0 Ratio | Class 1 Ratio | Operational Role |
|---|---|---|---|---|---|---|
| **Original Kaggle Dataset** | 3,276 | 1,998 | 1,278 | 60.99% | 39.01% | Full approved ground truth |
| **Outer Training Pool** | 2,620 | 1,598 | 1,022 | 60.99% | 39.01% | Phase 2 Split (`random_state=42`) |
| **Outer Test Partition** | **656** | **400** | **256** | **60.98%** | **39.02%** | **RESERVED & UNTOUCHED** |
| **Inner Training Partition** | **2,096** | **1,278** | **818** | **60.97%** | **39.03%** | **Hyperparameter Fitting** |
| **Validation Partition** | **524** | **320** | **204** | **61.07%** | **38.93%** | **Validation & Model Selection** |

### Data Protection Verification:
- $\text{Index}(X_{\text{inner\_train}}) \cap \text{Index}(X_{\text{val}}) = \emptyset$.
- $\text{Index}(X_{\text{inner\_train}} \cup X_{\text{val}}) \cap \text{Index}(X_{\text{outer\_test}}) = \emptyset$.
- Preprocessing estimators (`ManualImputer`, `ManualStandardScaler`) were fitted **exclusively on the 2,096 records of `X_inner_train`**. The validation set was transformed using only training-derived parameters.

---

## 3. Preliminary Code and Architectural Inspection

Before executing tuning, the underlying Phase 3 algorithm implementations were thoroughly inspected:

1. **`ManualLogisticRegression` (`backend/ml/logistic_regression.py`):**
   - Configurable parameters: `learning_rate` ($\alpha > 0$), `epochs` ($> 0$), `threshold` ($\tau \in [0.0, 1.0]$).
   - Regularization ($L_1 / L_2$ penalty) is **not** implemented in the base class. Loss optimization is standard unregularized binary cross-entropy via batch gradient descent.
   - Numerically stable piecewise sigmoid preventing exponential overflow.

2. **`ManualSVM` (`backend/ml/svm.py`):**
   - Configurable parameters: `C` ($> 0$), `kernel` (`'linear'` or `'rbf'`), `gamma` (`'scale'` or float $> 0$), `tol` ($> 0$), `max_passes` ($> 0$), `max_iter` ($> 0$), `alpha_eps` ($> 0$).
   - Dual quadratic programming solved via custom Sequential Minimal Optimization (SMO).
   - Strict KKT convergence verification: `converged_` is only set to `True` if `passes >= max_passes` and all training samples satisfy KKT bounds within tolerance `tol`.

3. **`ManualRandomForest` (`backend/ml/random_forest.py`):**
   - Configurable parameters: `n_estimators` ($> 0$), `max_depth` (positive int or `None`), `min_samples_split` ($\ge 2$), `min_samples_leaf` ($\ge 1$), `max_features` (`'sqrt'`, `'log2'`, or positive int), `random_state`.
   - Feature importances represent **impurity-based feature importance calculated from weighted Gini impurity reductions**, not split frequency.

---

## 4. Naive Majority-Class Reference Baseline

To provide essential context for evaluating classifier performance on this moderately imbalanced dataset ($61.07\%$ non-potable vs. $38.93\%$ potable on validation data), a naive majority-class reference model (always predicting Class 0) was evaluated:

| Metric | Majority Reference Value | Interpretation |
|---|---|---|
| **Confusion Matrix** | $\begin{bmatrix} 320 & 0 \\ 204 & 0 \end{bmatrix}$ | Predicts Class 0 for all 524 validation records |
| **Accuracy** | 0.6107 (61.07%) | Deceptive baseline accuracy matching Class 0 prevalence |
| **Balanced Accuracy** | 0.5000 (50.00%) | True chance performance level |
| **Class 0 Precision / Recall / F1** | Prec: 0.6107, Rec: 1.0000, F1: 0.7583 | Perfect non-potable recall, zero potable awareness |
| **Class 1 Precision / Recall / F1** | Prec: 0.0000, Rec: 0.0000, F1: 0.0000 | Zero potable samples detected |
| **Macro Precision / Recall / F1** | Prec: 0.3053, Rec: 0.5000, F1: 0.3791 | Unweighted macro balance |
| **ROC-AUC** | 0.5000 | Pure random guess discrimination |

---

## 5. Logistic Regression Tuning and Boundary Investigation

### A. Hyperparameter Candidates and Validation Results (Standard Threshold $\tau=0.50$)

| Candidate | Learning Rate $\alpha$ | Epochs | TN | FP | FN | TP | Accuracy | Class 0 Prec | Class 0 Rec | Class 0 F1 | Class 1 Prec | Class 1 Rec | Class 1 F1 | Macro Prec | Macro Rec | Macro F1 | Balanced Acc | ROC-AUC | Final Loss | Fit Time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **LR-Base (Ref)**| 0.01 | 1,000 | 320 | 0 | 201 | 3 | 0.6164 | 0.6142 | 1.0000 | 0.7610 | **1.0000** | 0.0147 | 0.0290 | 0.8071 | 0.5074 | 0.3950 | 0.5074 | 0.4817 | 0.66612 | 0.114s |
| **LR-1** | 0.005 | 2,000 | 320 | 0 | 201 | 3 | 0.6164 | 0.6142 | 1.0000 | 0.7610 | **1.0000** | 0.0147 | 0.0290 | 0.8071 | 0.5074 | 0.3950 | 0.5074 | 0.4817 | 0.66612 | 0.253s |
| **LR-2 (Selected)**| **0.05** | **1,000** | **320** | **0** | **201** | **3** | **0.6164** | **0.6142** | **1.0000** | **0.7610** | **1.0000** | **0.0147** | **0.0290** | **0.8071** | **0.5074** | **0.3950** | **0.5074** | **0.4808** | **0.66590** | **0.135s** |
| **LR-3** | 0.10 | 1,000 | 320 | 0 | 201 | 3 | 0.6164 | 0.6142 | 1.0000 | 0.7610 | **1.0000** | 0.0147 | 0.0290 | 0.8071 | 0.5074 | 0.3950 | 0.5074 | 0.4808 | 0.66590 | 0.104s |
| **LR-4** | 0.05 | 2,000 | 320 | 0 | 201 | 3 | 0.6164 | 0.6142 | 1.0000 | 0.7610 | **1.0000** | 0.0147 | 0.0290 | 0.8071 | 0.5074 | 0.3950 | 0.5074 | 0.4808 | 0.66590 | 0.264s |

### B. Scientific Interpretation of Logistic Regression Performance
1. **Optimization Convergence:** Batch gradient descent converges reliably and smoothly across all tested learning rates ($\alpha \in [0.005, 0.10]$). At $\alpha=0.05$ (`LR-2`), the cross-entropy loss reaches its global minimum plateau ($0.66590$) within 1,000 epochs. The learned weight vector remains bounded ($\|w\|_2 = 0.1553$).
2. **Empirical Discriminative Performance:** The tested Logistic Regression configurations demonstrated weak discriminative performance on the validation partition. The ROC-AUC remained below 0.50 ($0.4808$ to $0.4817$), indicating that the model did not achieve useful ranking performance in these experiments.
3. **Probability Compression:** The learned intercept $b \approx -0.4489$ aligns closely with the empirical training log-prior $\ln(818 / 1278) \approx -0.4463$. Because the individual linear features have minimal correlation with potability ($|r| < 0.03$), the predicted probabilities $\hat{p} = \sigma(w^T x + b)$ compress into $[0.2811, 0.5172]$ with a median of $0.3897$. Consequently, under the default decision threshold $\tau=0.50$, $99.4\%$ of samples are predicted as non-potable (320 TNs, 201 FNs, only 3 TPs).

### C. Dedicated Validation Decision-Threshold Sensitivity Analysis
Threshold variation was investigated as a separate, explicitly documented validation experiment on the optimized `LR-2` model:

| Threshold $\tau$ | TN | FP | FN | TP | Accuracy | Class 0 Prec | Class 0 Rec | Class 0 F1 | Class 1 Prec | Class 1 Rec | Class 1 F1 | Macro Prec | Macro Rec | Macro F1 | Balanced Acc |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **0.35** | 48 | 272 | 29 | 175 | 0.4256 | 0.6234 | 0.1500 | 0.2418 | 0.3915 | **0.8578** | **0.5376** | 0.5074 | 0.5039 | 0.3897 | 0.5039 |
| **0.38** | 115 | 205 | 81 | 123 | 0.4542 | 0.5867 | 0.3594 | 0.4457 | 0.3750 | 0.6029 | 0.4624 | 0.4809 | 0.4812 | 0.4541 | 0.4812 |
| **0.40** | 195 | 125 | 132 | 72 | 0.5095 | 0.5963 | 0.6094 | 0.6028 | 0.3655 | 0.3529 | 0.3591 | 0.4809 | 0.4812 | **0.4809** | 0.4812 |
| **0.42** | 253 | 67 | 162 | 42 | 0.5630 | 0.6096 | 0.7906 | 0.6884 | 0.3853 | 0.2059 | 0.2684 | 0.4975 | 0.4983 | 0.4784 | 0.4983 |
| **0.45** | 301 | 19 | 193 | 11 | 0.5954 | 0.6093 | 0.9406 | 0.7396 | 0.3667 | 0.0539 | 0.0940 | 0.4880 | 0.4973 | 0.4168 | 0.4973 |
| **0.50 (Standard)**| 320 | 0 | 201 | 3 | **0.6164** | **0.6142** | **1.0000** | **0.7610** | **1.0000** | 0.0147 | 0.0290 | **0.8071** | **0.5074** | 0.3950 | **0.5074** |

> [!NOTE]
> **Threshold Sensitivity Trade-off:** Lowering the threshold to $\tau=0.40$ increases potable recall to $35.29\%$ and raises Macro F1 from $0.3950$ to $0.4809$, but lowers Class 1 precision to $36.55\%$ (causing 125 false potable errors). Because the continuous ROC-AUC is $0.4808$, threshold shifting merely trades off false positives and false negatives along an uncalibrated curve rather than demonstrating genuine linear boundary separation. The standard threshold $\tau=0.50$ remains the formal baseline comparison configuration.

---

## 6. SVM Tuning and Convergence Investigation

### A. Hyperparameter Candidates and Optimization Dynamics

| Candidate | $C$ | Tolerance $\text{tol}$ | $\gamma$ | Passes / Limit | `converged_` | Updates | Support Vectors | TN | FP | FN | TP | Acc. | C0 Prec | C0 Rec | C0 F1 | C1 Prec | C1 Rec | C1 F1 | Mac Prec | Mac Rec | Mac F1 | Bal. Acc. | ROC-AUC | Fit Time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **SVM-Base (Ref)**| 1.0 | 0.001 | 'scale' | 1000 / 1000 | **False** | 173,859 | 1,589 (75.8%) | 293 | 27 | 143 | 61 | 0.6756 | 0.6720 | 0.9156 | 0.7751 | 0.6932 | 0.2990 | 0.4178 | 0.6826 | 0.6073 | 0.5965 | 0.6073 | 0.7001 | 89.208s |
| **SVM-1** | 0.1 | 0.050 | 'scale' | **23 / 500** | **True** | 3,268 | 1,680 (80.2%) | 320 | 0 | 203 | 1 | 0.6126 | 0.6119 | 1.0000 | 0.7592 | 1.0000 | 0.0049 | 0.0098 | 0.8059 | 0.5025 | 0.3845 | 0.5025 | 0.6822 | 1.732s |
| **SVM-2** | 0.1 | 0.010 | 'scale' | **89 / 500** | **True** | 5,609 | 1,691 (80.7%) | 320 | 0 | 203 | 1 | 0.6126 | 0.6119 | 1.0000 | 0.7592 | 1.0000 | 0.0049 | 0.0098 | 0.8059 | 0.5025 | 0.3845 | 0.5025 | 0.6856 | 2.818s |
| **SVM-3 (Best Conv)**| **1.0** | **0.050** | **'scale'** | **493 / 500** | **True** | **14,441** | **1,592 (76.0%)** | **293** | **27** | **143** | **61** | **0.6756** | **0.6720** | **0.9156** | **0.7751** | **0.6932** | **0.2990** | **0.4178** | **0.6826** | **0.6073** | **0.5965** | **0.6073** | **0.6993** | **7.911s** |
| **SVM-4** | 1.0 | 0.010 | 'scale' | 500 / 500 | **False** | 43,906 | 1,587 (75.7%) | 293 | 27 | 144 | 60 | 0.6737 | 0.6705 | 0.9156 | 0.7741 | 0.6897 | 0.2941 | 0.4124 | 0.6801 | 0.6049 | 0.5932 | 0.6049 | 0.6967 | 24.511s |
| **SVM-5 (Exp. Cand)**| **10.0**| **0.010** | **'scale'** | **300 / 300** | **False** | **183,417**| **1,480 (70.6%)** | **281** | **39** | **123** | **81** | **0.6908** | **0.6955** | **0.8781** | **0.7762** | **0.6750** | **0.3971** | **0.5000** | **0.6853** | **0.6376** | **0.6381** | **0.6376** | **0.7011** | **93.239s** |
| **SVM-6** | 1.0 | 0.010 | 0.050 | 500 / 500 | **False** | 23,241 | 1,586 (75.7%) | 305 | 15 | 157 | 47 | 0.6718 | 0.6602 | 0.9531 | 0.7801 | 0.7581 | 0.2304 | 0.3534 | 0.7091 | 0.5918 | 0.5667 | 0.5918 | 0.6987 | 13.064s |

*(Note on Execution Runtimes: In Table 6.A, `Fit Time` denotes the duration of the single sequential candidate fitting sweep during exploratory tuning. In Section 8, the longer runtimes recorded for `SVM-5` ($216.398\text{s}$ and $225.678\text{s}$) represent complete end-to-end retraining runs executed during the pipeline comparison stage under full kernel recomputation).*

### B. Formal Audit of SVM Candidates and Convergence Distinction
The empirical results necessitate an explicit distinction between mathematical KKT convergence and experimental classification performance:

1. **`SVM-3`: Best Verified Converged SVM Candidate**
   - **Configuration:** $C = 1.0, \text{tol} = 0.050, \gamma = \text{'scale'}, \text{max\_iter} = 500, \text{max\_passes} = 3$.
   - **Convergence Status:** **`converged_ = True`** (successfully satisfied all KKT conditions at pass 493).
   - **Optimization Efficiency:** Completed in **7.911 seconds** with 14,441 dual updates.
   - **Validation Metrics:** Accuracy $67.56\%$, Balanced Accuracy $60.73\%$, Potable Precision $69.32\%$, Potable Recall $29.90\%$, Non-potable Recall $91.56\%$, ROC-AUC $0.6993$.
   - **Evaluation Assessment:** `SVM-3` is the **best verified converged candidate among the reported configurations**. It is not claimed to be universally optimal across all possible hyperparameter spaces, but within the reported grid, it conclusively satisfies all KKT stopping criteria while matching the classification accuracy of the baseline.

2. **`SVM-5`: Higher-Performing Non-Converged Experimental Candidate**
   - **Configuration:** $C = 10.0, \text{tol} = 0.010, \gamma = \text{'scale'}, \text{max\_iter} = 300, \text{max\_passes} = 3$.
   - **Convergence Status:** **`converged_ = False`** (exhausted the 300-pass budget without satisfying KKT conditions).
   - **Optimization Characteristics:** Executed 183,417 alpha updates in $93.239\text{s}$, driving support vectors down to $70.6\%$ (1,480 samples).
   - **Validation Metrics:** Accuracy $69.08\%$, Balanced Accuracy $63.76\%$, Potable Precision $67.50\%$, Potable Recall $39.71\%$, Non-potable Recall $87.81\%$, ROC-AUC $0.7011$.
   - **Explicit Limitation:** `SVM-5` must **strictly not be treated as a fully converged final model**. Its superior balanced accuracy ($63.76\%$) and potable recall ($39.71\%$) are preliminary metrics produced by an optimizer halted prematurely by the pass limit rather than true numerical optimality.

---

## 7. Random Forest Tuning and Ensemble Selection

### A. Hyperparameter Candidates and Validation Results

| Candidate | Trees | Max Depth | Min Split | Min Leaf | Max Features | TN | FP | FN | TP | Acc. | C0 Prec | C0 Rec | C0 F1 | C1 Prec | C1 Rec | C1 F1 | Mac Prec | Mac Rec | Mac F1 | Bal. Acc. | ROC-AUC | Fit Time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **RF-Base (Best Bal)**| **100** | **None** | **2** | **1** | **'sqrt' (3)**| **285** | **35** | **126** | **78** | **0.6927** | **0.6934** | **0.8906** | **0.7798** | **0.6903** | **0.3824** | **0.4921** | **0.6918** | **0.6365** | **0.6359** | **0.6365** | **0.6887** | **15.844s** |
| **RF-1** | 100 | 12 | 2 | 1 | 'sqrt' (3) | 297 | 23 | 157 | 47 | 0.6565 | 0.6542 | 0.9281 | 0.7674 | 0.6714 | 0.2304 | 0.3431 | 0.6628 | 0.5793 | 0.5553 | 0.5793 | 0.6676 | 11.241s |
| **RF-2** | 100 | 15 | 2 | 1 | 'sqrt' (3) | 289 | 31 | 141 | 63 | 0.6718 | 0.6721 | 0.9031 | 0.7707 | 0.6702 | 0.3088 | 0.4228 | 0.6712 | 0.6060 | 0.5967 | 0.6060 | 0.6720 | 13.598s |
| **RF-3** | 100 | None | 5 | 2 | 'sqrt' (3) | 297 | 23 | 148 | 56 | 0.6737 | 0.6674 | 0.9281 | 0.7765 | 0.7089 | 0.2745 | 0.3958 | 0.6881 | 0.6013 | 0.5861 | 0.6013 | 0.6796 | 15.393s |
| **RF-4 (High Prec)** | **100** | **None** | **2** | **4** | **'sqrt' (3)**| **300** | **20** | **145** | **59** | **0.6851** | **0.6742** | **0.9375** | **0.7843** | **0.7468** | **0.2892** | **0.4170** | **0.7105** | **0.6134** | **0.6006** | **0.6134** | **0.6891** | **12.592s** |
| **RF-5 (High AUC)** | **100** | **None** | **2** | **1** | **4** | **281** | **39** | **127** | **77** | **0.6832** | **0.6887** | **0.8781** | **0.7720** | **0.6638** | **0.3775** | **0.4813** | **0.6763** | **0.6278** | **0.6266** | **0.6278** | **0.7091** | **20.494s** |
| **RF-6** | 150 | None | 2 | 1 | 'sqrt' (3) | 284 | 36 | 127 | 77 | 0.6889 | 0.6910 | 0.8875 | 0.7770 | 0.6814 | 0.3775 | 0.4858 | 0.6862 | 0.6325 | 0.6314 | 0.6325 | 0.6968 | 59.174s |

### B. Corrected Random Forest Model-Selection Analysis
The comparative evaluation mandates a nuanced selection based on specific operational objectives:

1. **`RF-Base`: Strongest Overall Balanced Random Forest Model**
   - **Evaluation Criteria:** Under the stated primary evaluation criteria (**Macro F1** and **Balanced Accuracy**), the baseline configuration **outperforms all tuned candidates**:
     - **Accuracy:** **$0.6927$** (vs. $0.6832$ for RF-5)
     - **Balanced Accuracy:** **$0.6365$** (vs. $0.6278$ for RF-5)
     - **Macro F1:** **$0.6359$** (vs. $0.6266$ for RF-5)
     - **Potable Recall:** **$0.3824$** (vs. $0.3775$ for RF-5)
   - **Model Selection Verdict:** `RF-Base` is retained as the **primary recommended Random Forest configuration**. Tuned candidate `RF-5` does not improve overall balanced classification, and the baseline must not be discarded merely because an alternative candidate excels on a single metric.

2. **`RF-5`: Higher-ROC-AUC Specialized Alternative**
   - **Role:** By expanding node feature subspace candidates from 3 to 4, `RF-5` achieves the highest continuous ranking score (**ROC-AUC $0.7091$** vs. $0.6887$ for baseline). It is retained as a specialized alternative for workflows requiring continuous probability/vote ranking rather than fixed hard thresholding.

3. **`RF-4`: Higher-Potable-Precision Specialized Alternative**
   - **Role:** Enforcing `min_samples_leaf=4` regularizes terminal leaves against noisy splits, achieving **$74.68\%$ potable precision** and screening out **$93.75\%$ of non-potable water samples** (only 20 false potable errors). However, its potable recall drops to **$28.92\%$** (59 TPs vs. 78 for baseline). It is retained as a safety-critical alternative where false potable alerts carry extreme costs.

---

## 8. Imputation Strategy Comparison

The primary candidate configurations were evaluated across both preprocessing pipelines to assess sensitivity to missing-value imputation:

| Model Architecture | Preprocessing Pipeline | TN | FP | FN | TP | Acc. | C0 Prec | C0 Rec | C0 F1 | C1 Prec | C1 Rec | C1 F1 | Mac Prec | Mac Rec | Mac F1 | Bal. Acc. | ROC-AUC | Fit Time | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Logistic Regression (`LR-2`)** | Pipeline A (Mean) | 320 | 0 | 201 | 3 | 0.6164 | 0.6142 | 1.0000 | 0.7610 | 1.0000 | 0.0147 | 0.0290 | 0.8071 | 0.5074 | 0.3950 | 0.5074 | 0.4808 | 0.463s | Converged |
| **Logistic Regression (`LR-2`)** | Pipeline B (Median) | 320 | 0 | 201 | 3 | 0.6164 | 0.6142 | 1.0000 | 0.7610 | 1.0000 | 0.0147 | 0.0290 | 0.8071 | 0.5074 | 0.3950 | 0.5074 | 0.4807 | 0.410s | Converged |
| **SVM (`SVM-5`, Exp. Cand)** | Pipeline A (Mean) | 281 | 39 | 123 | 81 | 0.6908 | 0.6955 | 0.8781 | 0.7762 | 0.6750 | 0.3971 | 0.5000 | 0.6853 | 0.6376 | 0.6381 | 0.6376 | 0.7011 | 216.398s| Unconverged |
| **SVM (`SVM-5`, Exp. Cand)** | Pipeline B (Median) | 282 | 38 | 124 | 80 | 0.6908 | 0.6946 | 0.8812 | 0.7769 | 0.6780 | 0.3922 | 0.4969 | 0.6863 | 0.6367 | 0.6369 | 0.6367 | **0.7012** | 225.678s| Unconverged |
| **Random Forest (`RF-5`, Alt)** | Pipeline A (Mean) | 281 | 39 | 127 | 77 | **0.6832** | 0.6887 | 0.8781 | 0.7720 | 0.6638 | **0.3775** | **0.4813** | 0.6763 | **0.6278** | **0.6266** | **0.6278** | **0.7091** | 51.244s | Complete |
| **Random Forest (`RF-5`, Alt)** | Pipeline B (Median) | 282 | 38 | 131 | 73 | 0.6775 | 0.6828 | 0.8812 | 0.7694 | 0.6577 | 0.3578 | 0.4635 | 0.6702 | 0.6195 | 0.6165 | 0.6195 | 0.7064 | 48.411s | Complete |

### Scientific Imputation Strategy Assessment:
- **Modest Nature of Advantage:** Mean imputation demonstrates a **modest performance advantage specific to these validation experiments**. It is not claimed to be universally superior.
- **Algorithm Sensitivity:**
  - For **Logistic Regression**, metrics are virtually identical across pipelines.
  - For **Random Forest**, Mean Imputation yields slightly higher accuracy ($0.6832$ vs. $0.6775$), balanced accuracy ($0.6278$ vs. $0.6195$), and ROC-AUC ($0.7091$ vs. $0.7064$).
  - For **SVM (`SVM-5`)**, Median Imputation achieved a marginally higher continuous ROC-AUC ($0.7012$ vs. $0.7011$) and identical accuracy ($0.6908$).
- **Selection:** **Pipeline A (Mean Imputation + StandardScaler)** remains the provisional primary preprocessing strategy for subsequent phases, with Median Imputation preserved as a valid comparative baseline.

---

## 9. Baseline vs. Selected Candidates Master Summary

The table below compiles all baseline configurations alongside their audited Phase 4.2 candidate selections:

| Classifier Identity | Category / Selection Role | Hyperparameters | TN | FP | FN | TP | Acc. | C0 Prec | C0 Rec | C0 F1 | C1 Prec | C1 Rec | C1 F1 | Mac Prec | Mac Rec | Mac F1 | Bal. Acc. | ROC-AUC | Fit Time | Convergence Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Logistic Regression** | Baseline Reference | $\alpha=0.01, \text{ep}=1000, \tau=0.5$ | 320 | 0 | 201 | 3 | 0.6164 | 0.6142 | 1.0000 | 0.7610 | 1.0000 | 0.0147 | 0.0290 | 0.8071 | 0.5074 | 0.3950 | 0.5074 | 0.4817 | 0.114s | Converged |
| **Logistic Regression** | **Best Optimization (`LR-2`)**| $\alpha=0.05, \text{ep}=1000, \tau=0.5$ | 320 | 0 | 201 | 3 | 0.6164 | 0.6142 | 1.0000 | 0.7610 | 1.0000 | 0.0147 | 0.0290 | 0.8071 | 0.5074 | 0.3950 | 0.5074 | 0.4808 | 0.135s | Converged |
| **SVM (RBF)** | Baseline Reference | $C=1.0, \text{tol}=0.001, \text{it}=1000$ | 293 | 27 | 143 | 61 | 0.6756 | 0.6720 | 0.9156 | 0.7751 | 0.6932 | 0.2990 | 0.4178 | 0.6826 | 0.6073 | 0.5965 | 0.6073 | 0.7001 | 89.208s | Unconverged |
| **SVM (RBF)** | **Best Verified Conv (`SVM-3`)**| $C=1.0, \text{tol}=0.050, \text{it}=500$ | **293** | **27** | **143** | **61** | **0.6756** | **0.6720** | **0.9156** | **0.7751** | **0.6932** | **0.2990** | **0.4178** | **0.6826** | **0.6073** | **0.5965** | **0.6073** | **0.6993** | **7.911s** | **CONVERGED (p=493)** |
| **SVM (RBF)** | **Exp. Non-Conv Cand (`SVM-5`)**| $C=10.0, \text{tol}=0.010, \text{it}=300$ | 281 | 39 | 123 | 81 | 0.6908 | 0.6955 | 0.8781 | 0.7762 | 0.6750 | 0.3971 | 0.5000 | 0.6853 | 0.6376 | 0.6381 | 0.6376 | 0.7011 | 93.239s | Unconverged |
| **Random Forest** | **Best Balanced (`RF-Base`)**| $B=100, \text{depth}=\text{None}, \text{feat}=3$ | **285** | **35** | **126** | **78** | **0.6927** | **0.6934** | **0.8906** | **0.7798** | **0.6903** | **0.3824** | **0.4921** | **0.6918** | **0.6365** | **0.6359** | **0.6365** | **0.6887** | **15.844s** | Complete |
| **Random Forest** | **High-ROC-AUC Alt (`RF-5`)** | $B=100, \text{depth}=\text{None}, \text{feat}=4$ | 281 | 39 | 127 | 77 | 0.6832 | 0.6887 | 0.8781 | 0.7720 | 0.6638 | 0.3775 | 0.4813 | 0.6763 | 0.6278 | 0.6266 | 0.6278 | **0.7091** | 20.494s | Complete |
| **Random Forest** | **High-Precision Alt (`RF-4`)**| $B=100, \text{depth}=\text{None}, \text{leaf}=4$ | 300 | 20 | 145 | 59 | 0.6851 | 0.6742 | 0.9375 | 0.7843 | **0.7468** | 0.2892 | 0.4170 | 0.7105 | 0.6134 | 0.6006 | 0.6134 | 0.6891 | 12.592s | Complete |

---

## 10. Final Candidate Summaries and Justifications

### 1. Logistic Regression: `LR-2`
- **Role:** Best reported optimization configuration for linear binary cross-entropy.
- **Parameters:** $\alpha = 0.05, \text{epochs} = 1000, \tau = 0.50$.
- **Validation Evaluation:** Converges rapidly to minimal loss ($0.66590$) with small stable weights ($\|w\|_2 = 0.1553$). However, validation discrimination remains weak (ROC-AUC $0.4808$, Balanced Accuracy $50.74\%$). It is retained strictly as a linear comparative benchmark.

### 2. Support Vector Machine: `SVM-3` (Converged) & `SVM-5` (Experimental)
- **Best Verified Converged Candidate (`SVM-3`):** $C=1.0, \text{tol}=0.050, \gamma=\text{'scale'}$. Fully satisfies all KKT conditions (`converged_ = True`) in 493 passes ($7.9\text{s}$), achieving Balanced Accuracy $60.73\%$, Potable Precision $69.32\%$, and ROC-AUC $0.6993$. It is the primary verified converged SVM configuration.
- **Higher-Performing Non-Converged Experimental Candidate (`SVM-5`):** $C=10.0, \text{tol}=0.010, \gamma=\text{'scale'}$. Achieves superior balanced accuracy ($63.76\%$) and potable recall ($39.71\%$), but did not converge within its 300-pass budget (`converged_ = False`). It is retained with its non-converged limitations explicitly stated.

### 3. Random Forest: `RF-Base` (Balanced), `RF-5` (Ranking), `RF-4` (Precision)
- **Primary Balanced Selection (`RF-Base`):** $100$ trees, `max_depth = None`, `min_samples_split = 2`, `min_samples_leaf = 1`, `max_features = 'sqrt'`. Achieves the highest Balanced Accuracy ($63.65\%$), Macro F1 ($0.6359$), overall Accuracy ($69.27\%$), and Potable Recall ($38.24\%$). It remains the primary recommended Random Forest model.
- **High-ROC-AUC Alternative (`RF-5`):** $100$ trees, `max_features = 4`. Achieves the highest continuous ROC-AUC ($0.7091$), providing superior ranking capability at a slight cost in hard balanced accuracy ($62.78\%$).
- **High-Precision Alternative (`RF-4`):** $100$ trees, `min_samples_leaf = 4`. Delivers the highest potable precision ($74.68\%$) and non-potable screening recall ($93.75\%$), but lowers potable recall to $28.92\%$.

---

## 11. Unit Testing and Verification

Executed via `.venv\Scripts\python.exe -m unittest discover -s backend/ml -v`:

| Test Suite | Test Count | Status | Description |
|---|---|---|---|
| `backend.ml.test_tuning` | **4** | **Passed** | Preprocessed data partition integrity, outer test isolation, majority baseline reference, threshold monotonicity |
| `backend.ml.test_metrics` | **27** | **Passed** | Custom confusion matrix, accuracy, precision/recall/F1, macro metrics, balanced accuracy, ROC-AUC ranking |
| `backend.ml.test_data_split` | **12** | **Passed** | Stratified splitting sizes, class proportion preservation, index disjointness |
| `backend.ml.test_imputation` | **19** | **Passed** | Mean and median imputation, training-only fitting, non-leakage |
| `backend.ml.test_scaling` | **19** | **Passed** | Z-score standardization, zero-variance handling, canonical feature order |
| `backend.ml.test_logistic_regression` | **30** | **Passed** | Sigmoid stability, cross-entropy loss, gradient descent, parameter validation |
| `backend.ml.test_svm` | **36** | **Passed** | Dual optimization, SMO updates, KKT verification, margin consistency |
| `backend.ml.test_random_forest` | **56** | **Passed** | Gini splitting, bootstrap sampling, subspace feature selection, majority voting |
| `backend.ml.test_algorithm_compatibility` | **17** | **Passed** | Unified API compliance, feature consistency, probability/decision score shapes |
| **Total Test Suite** | **220** | **All Passed** | **Zero failures, zero errors (Execution time: 0.87s)** |

---

## 12. Audit Assertions and Final Recommendations

1. **Outer Test Set Preservation:** Confirmed that the 656-record outer test partition remains **100% untouched, un-evaluated, and un-transformed**.
2. **No Model Retraining Performed:** All values in this report were audited and verified directly from the existing experimental records in `phase4_2_results.json`.
3. **No Outer Test Claims:** These findings represent validation partition benchmarks only and make no unwarranted claims regarding expected performance on the reserved outer test set.
4. **Transition to Phase 4.3:** Model selection decisions are established with clear, justified trade-offs, positioning the project for final retraining and test evaluation.
