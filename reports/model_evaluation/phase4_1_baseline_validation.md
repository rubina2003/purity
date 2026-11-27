# Phase 4.1 – Baseline Model Training and Validation Evaluation Report

**Project:** Purity – Water Quality Classification and Potability Prediction System  
**Academic Context:** Tribhuvan University, BCA 8th Semester, Project III  
**Module:** Model Training, Validation, Evaluation and Comparison  
**Phase:** 4.1 – Baseline Model Training & Validation (Leakage-Safe Benchmarking)  
**Status:** Completed & Validated  

---

## 1. Executive Summary and Scope Boundaries

The primary objective of **Phase 4.1** is to establish a rigorous, leakage-safe baseline evaluation of the three custom classification algorithms developed in Phase 3 (`ManualLogisticRegression`, `ManualSVM`, and `ManualRandomForest`) on the approved Kaggle Water Potability Dataset. 

This phase focuses exclusively on baseline validation. It **does NOT** perform hyperparameter tuning, cross-validation, final model selection, or final testing on the reserved test set.

### Key Operational Milestones Achieved:
1. **Zero External Machine Learning Frameworks**: Complete compliance with the architectural restriction prohibiting Scikit-learn (`sklearn`), SciPy, Seaborn, TensorFlow, or PyTorch. All evaluation metrics, confusion matrix calculations, and ranking-based ROC-AUC calculations were developed from scratch using pure NumPy and Python arithmetic in `backend/ml/metrics.py`.
2. **Leakage-Safe Nested Partitioning**: The 2,620-record training pool established in Phase 2 was partitioned via a nested stratified split (`test_size=0.20`, `random_state=2026`) into an **inner training partition (2,096 records)** and a **validation partition (524 records)**.
3. **Strict Isolation of the Reserved Test Set**: The 656-record outer testing set was **strictly preserved and completely untouched**. No preprocessing transformations, fitting, inference, or metric calculations were executed on this partition.
4. **Independent Preprocessing Pipelines**: Evaluated both **Pipeline A (Mean Imputation + StandardScaler)** and **Pipeline B (Median Imputation + StandardScaler)**, ensuring all imputer and scaler parameters ($\mu, \sigma, \text{median}$) were fitted exclusively on `X_inner_train` before transforming `X_val`.
5. **Six Baseline Experiments Executed**: Evaluated combinations A1, A2, A3, B1, B2, and B3 using their default constructor configurations to establish objective baseline performance benchmarks.
6. **Water-Quality Practical Risk Analysis**: Analyzed the asymmetric clinical and public health consequences of False Potable predictions ($\text{Actual}=0, \text{Predicted}=1$) versus False Non-Potable predictions ($\text{Actual}=1, \text{Predicted}=0$).

---

## 2. Dataset Partitions and Stratification Integrity

To guarantee unbiased model evaluation, the dataset partitioning follows a two-tier nested hierarchy:
- **Outer Split (Phase 2):** Divides the 3,276 records into an 80% training pool (2,620 records) and a 20% reserved final test pool (656 records) using `random_state=42`.
- **Inner Split (Phase 4.1):** Divides the 2,620-record training pool into an 80% inner training partition (2,096 records) and a 20% validation partition (524 records) using `random_state=2026`.

### Partition Record Counts and Stratified Class Distributions

| Partition | Total Records | Class 0 (Non-Potable) | Class 1 (Potable) | Class 0 Ratio | Class 1 Ratio | Partition Role |
|---|---|---|---|---|---|---|
| **Full Kaggle Dataset** | 3,276 | 1,998 | 1,278 | 60.99% | 39.01% | Approved ground truth dataset |
| **Outer Training Pool** | 2,620 | 1,598 | 1,022 | 60.99% | 39.01% | Outer training subset |
| **Outer Test Partition** | **656** | **400** | **256** | **60.98%** | **39.02%** | **RESERVED & UNTOUCHED** |
| **Inner Training Partition** | **2,096** | **1,278** | **818** | **60.97%** | **39.03%** | **Model & Preprocessor Fitting** |
| **Validation Partition** | **524** | **320** | **204** | **61.07%** | **38.93%** | **Baseline Model Evaluation** |

### Stratification Verification
- In both splits, class ratios match the parent population to within $\pm 0.08\%$.
- $1,278 + 320 = 1,598$ (Class 0 fully preserved).
- $818 + 204 = 1,022$ (Class 1 fully preserved).
- The index sets of `X_inner_train` and `X_val` are strictly disjoint: $\text{Index}(X_{\text{inner\_train}}) \cap \text{Index}(X_{\text{val}}) = \emptyset$.
- The index sets of outer train and outer test are strictly disjoint: $\text{Index}(X_{\text{train}}) \cap \text{Index}(X_{\text{test}}) = \emptyset$.

---

## 3. Leakage-Safe Preprocessing Benchmarking

All preprocessing estimators were fitted exclusively on the 2,096 records of `X_inner_train`. The validation partition (`X_val`) was transformed using only the fitted training statistics.

### Preprocessing Pipeline Parameters Fitted on `X_inner_train`

| Feature Column | Pipeline A (Mean Imp.) $\mu_{\text{train}}$ | Pipeline B (Median Imp.) $\tilde{x}_{\text{train}}$ | Scaler Mean (Pipeline A) | Scaler Std $\sigma$ (Pipeline A) | Scaler Mean (Pipeline B) | Scaler Std $\sigma$ (Pipeline B) |
|---|---|---|---|---|---|---|
| **ph** | 7.122936 | 7.107720 | 7.122936 | 1.429835 | 7.120671 | 1.429845 |
| **Hardness** | 196.100350 | 196.897154 | 196.100350 | 32.422116 | 196.100350 | 32.422116 |
| **Solids** | 22000.771782 | 20966.659459 | 22000.771782 | 8872.860215 | 22000.771782 | 8872.860215 |
| **Chloramines** | 7.095702 | 7.101170 | 7.095702 | 1.598324 | 7.095702 | 1.598324 |
| **Sulfate** | 334.081427 | 333.073455 | 334.081427 | 36.113346 | 333.846746 | 36.115858 |
| **Conductivity** | 426.407264 | 422.033283 | 426.407264 | 79.254359 | 426.407264 | 79.254359 |
| **Organic_carbon** | 14.259105 | 14.214808 | 14.259105 | 3.270699 | 14.259105 | 3.270699 |
| **Trihalomethanes** | 66.595102 | 66.820124 | 66.595102 | 15.558471 | 66.606375 | 15.558549 |
| **Turbidity** | 3.969359 | 3.947064 | 3.969359 | 0.776675 | 3.969359 | 0.776675 |

### Preprocessing Integrity Checks Passed:
- **Zero Missingness**: $0$ NaN values across both transformed partitions.
- **Finite Space**: All values satisfy $-\infty < x_{ij} < +\infty$.
- **Standardized Space**: On `X_inner_train`, feature means are $0.0 \pm 10^{-6}$ and standard deviations are $1.0 \pm 10^{-6}$.
- **Canonical Ordering**: All nine features strictly adhere to `CANONICAL_FEATURES` order.

---

## 4. Manual Evaluation Metrics Formulation

To strictly adhere to project constraints, all evaluation metrics were implemented from scratch in `backend/ml/metrics.py`:

### Mathematical Definitions

1. **Confusion Matrix ($C$):**
   Class order $[0, 1]$ where Row represents Actual class and Column represents Predicted class:
   $$C = \begin{bmatrix} TN & FP \\ FN & TP \end{bmatrix}$$
   - $TN$: Non-potable correctly screened as non-potable ($\text{Actual}=0, \text{Pred}=0$).
   - $FP$: Non-potable falsely classified as potable ($\text{Actual}=0, \text{Pred}=1$). **Critical public health hazard.**
   - $FN$: Potable water incorrectly screened as non-potable ($\text{Actual}=1, \text{Pred}=0$). Safe false alarm / economic rejection.
   - $TP$: Potable water correctly identified ($\text{Actual}=1, \text{Pred}=1$).

2. **Overall Accuracy:**
   $$\text{Accuracy} = \frac{TP + TN}{TP + TN + FP + FN}$$

3. **Class-Specific Precision ($P$) and Recall ($R$):**
   - **Class 1 (Potable):**
     $$P_1 = \frac{TP}{TP + FP}, \quad R_1 = \frac{TP}{TP + FN}, \quad F1_1 = 2 \cdot \frac{P_1 \cdot R_1}{P_1 + R_1}$$
   - **Class 0 (Non-Potable):**
     $$P_0 = \frac{TN}{TN + FN}, \quad R_0 = \frac{TN}{TN + FP}, \quad F1_0 = 2 \cdot \frac{P_0 \cdot R_0}{P_0 + R_0}$$

4. **Macro Metrics & Balanced Accuracy:**
   $$\text{Macro Precision} = \frac{P_0 + P_1}{2}, \quad \text{Macro Recall} = \frac{R_0 + R_1}{2}, \quad \text{Macro } F1 = \frac{F1_0 + F1_1}{2}$$
   $$\text{Balanced Accuracy} = \frac{R_0 + R_1}{2}$$

5. **Binary ROC-AUC via Wilcoxon-Mann-Whitney Statistic:**
   Calculated directly on continuous decision scores ($s$) using exact fractional ranks ($R_i$) with tie adjustments:
   $$\text{ROC-AUC} = \frac{\sum_{i: y_i=1} R_i - \frac{n_1(n_1 + 1)}{2}}{n_0 \cdot n_1} \equiv P(s_{\text{pos}} > s_{\text{neg}}) + \frac{1}{2} P(s_{\text{pos}} = s_{\text{neg}})$$
   - Logistic Regression: $s = \hat{P}(y=1 \mid x) = \sigma(w^T x + b)$
   - SVM: $s = f(x) = \sum_{i \in SV} \alpha_i y_i K(x_i, x) + b$ (uncalibrated signed margin)
   - Random Forest: $s = \frac{1}{B} \sum_{b=1}^B I(T_b(x) = 1)$ (ensemble tree-vote fraction)

---

## 5. Baseline Experiment Configurations

All models were initialized with their default constructor parameters:

| Exp ID | Preprocessing Pipeline | Algorithm | Constructor Hyperparameters | Optimization / Structure Details |
|---|---|---|---|---|
| **A1** | Pipeline A (Mean + Scale) | `ManualLogisticRegression` | $\alpha=0.01$, $\text{epochs}=1000$, $\tau=0.5$ | Vectorized Batch Gradient Descent, zero-initialization |
| **A2** | Pipeline A (Mean + Scale) | `ManualSVM` | $C=1.0$, kernel='rbf', $\gamma=\text{'scale'}\ (\frac{1}{9})$, $\text{tol}=10^{-3}$, $\text{max\_iter}=1000$ | Deterministic SMO, analytic clipping, dual QP |
| **A3** | Pipeline A (Mean + Scale) | `ManualRandomForest` | $B=100$, $\text{max\_depth}=\text{None}$, $\text{min\_split}=2$, $\text{max\_feat}=\sqrt{9}=3$, $\text{seed}=42$ | Gini impurity, midpoint splits, bootstrap sampling |
| **B1** | Pipeline B (Median + Scale) | `ManualLogisticRegression` | $\alpha=0.01$, $\text{epochs}=1000$, $\tau=0.5$ | Vectorized Batch Gradient Descent, zero-initialization |
| **B2** | Pipeline B (Median + Scale) | `ManualSVM` | $C=1.0$, kernel='rbf', $\gamma=\text{'scale'}\ (\frac{1}{9})$, $\text{tol}=10^{-3}$, $\text{max\_iter}=1000$ | Deterministic SMO, analytic clipping, dual QP |
| **B3** | Pipeline B (Median + Scale) | `ManualRandomForest` | $B=100$, $\text{max\_depth}=\text{None}$, $\text{min\_split}=2$, $\text{max\_feat}=\sqrt{9}=3$, $\text{seed}=42$ | Gini impurity, midpoint splits, bootstrap sampling |

---

## 6. Comprehensive Validation Results

The 524 validation records contain **320 actual non-potable samples** and **204 actual potable samples**.

### Full Metric Comparison Matrix

| Exp | Imputation | Classifier | TN | FP | FN | TP | Accuracy | Class 0 Prec | Class 0 Rec | Class 0 F1 | Class 1 Prec | Class 1 Rec | Class 1 F1 | Macro Prec | Macro Rec | Macro F1 | Balanced Acc | ROC-AUC | Fit Time |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **A1** | Mean | Logistic Reg. | 320 | 0 | 201 | 3 | 0.6164 | 0.6142 | 1.0000 | 0.7610 | **1.0000** | 0.0147 | 0.0290 | 0.8071 | 0.5074 | 0.3950 | 0.5074 | 0.4817 | 0.15s |
| **A2** | Mean | SVM (RBF) | 293 | 27 | 143 | 61 | 0.6756 | 0.6720 | 0.9156 | 0.7751 | 0.6932 | 0.2990 | 0.4178 | 0.6826 | 0.6073 | 0.5965 | 0.6073 | 0.7001 | 195.44s |
| **A3** | Mean | Random Forest | 285 | 35 | 126 | 78 | **0.6927** | **0.6934** | 0.8906 | **0.7798** | 0.6903 | **0.3824** | **0.4921** | 0.6918 | **0.6365** | **0.6359** | **0.6365** | 0.6887 | 30.40s |
| **B1** | Median | Logistic Reg. | 320 | 0 | 201 | 3 | 0.6164 | 0.6142 | 1.0000 | 0.7610 | **1.0000** | 0.0147 | 0.0290 | 0.8071 | 0.5074 | 0.3950 | 0.5074 | 0.4813 | 0.35s |
| **B2** | Median | SVM (RBF) | 293 | 27 | 143 | 61 | 0.6756 | 0.6720 | 0.9156 | 0.7751 | 0.6932 | 0.2990 | 0.4178 | 0.6826 | 0.6073 | 0.5965 | 0.6073 | 0.6994 | 163.56s |
| **B3** | Median | Random Forest | 282 | 38 | 129 | 75 | 0.6813 | 0.6861 | 0.8812 | 0.7715 | 0.6637 | 0.3676 | 0.4732 | 0.6749 | 0.6244 | 0.6224 | 0.6244 | **0.7052** | 31.88s |

---

## 7. Model-Specific Optimization and Training Analysis

### A. Manual Logistic Regression (Experiments A1 & B1)
- **Training Epochs:** 1,000 / 1,000 gradient descent iterations completed.
- **Final Cross-Entropy Loss:** $0.666124$ (Mean) vs. $0.666126$ (Median).
- **Learned Intercept ($b$):** $-0.407708$ (Mean) vs. $-0.407707$ (Median).
- **Learned Weights Vector:**
  - $w_{\text{ph}} = -0.0262$, $w_{\text{Hardness}} = -0.0526$, $w_{\text{Solids}} = +0.0558$, $w_{\text{Chloramines}} = +0.0921$
  - $w_{\text{Sulfate}} = -0.0465$, $w_{\text{Conductivity}} = -0.0342$, $w_{\text{Organic\_carbon}} = -0.0311$, $w_{\text{Trihalomethanes}} = -0.0041$, $w_{\text{Turbidity}} = -0.0134$
- **Convergence Behavior:** Loss decreased steadily from initial $\ln(2) \approx 0.69315$ to $0.66612$, but plateaued due to the lack of strong linear separability among water features.
- **Pathology Observed:** The model collapses into a near-majority-class predictor under default threshold $\tau=0.5$. Because $b \approx -0.408$ and weights are small, $\sigma(z) < 0.5$ for $99.4\%$ of samples. Consequently, it predicted Class 0 for $521$ of $524$ validation records, identifying only $3$ true potable samples ($R_1 = 1.47\%$).

### B. Manual Support Vector Machine (Experiments A2 & B2)
- **Kernel & Hyperparameters:** RBF kernel ($K(x, x') = \exp(-\gamma \|x - x'\|^2)$) with $C=1.0$ and resolved $\gamma = \frac{1}{9} \approx 0.111111$.
- **Optimization Statistics:**
  - Mean Pipeline (A2): $1,000$ optimization passes, $173,859$ successful alpha pair updates, $n_{\text{support}} = 1,589$ active support vectors ($75.81\%$ of training records), bias $b = -0.02905$.
  - Median Pipeline (B2): $1,000$ optimization passes, $163,386$ successful alpha pair updates, $n_{\text{support}} = 1,587$ active support vectors ($75.72\%$ of training records), bias $b = -0.03006$.
- **Convergence Status:** `converged_ = False`. The SMO solver executed the maximum allowable budget of $1,000$ full passes without reaching $5$ consecutive passes free of updates.
  > [!WARNING]
  > **Explicit Clarification of SVM Non-Convergence:**
  > - **KKT Optimality Conditions Unmet:** The baseline optimizer did not satisfy all configured Karush-Kuhn-Tucker (KKT) convergence conditions within `max_iter=1000` passes (`tol=1e-3`, `max_passes=5`).
  > - **Preliminary Baseline Results:** The reported validation metrics ($67.56\%$ accuracy, $0.7001$ ROC-AUC) represent preliminary results from the current optimization run.
  > - **Not a Final Model:** The result should not be treated as a fully converged final SVM model.
  > - **Deferred Investigation:** SVM optimization parameters ($C$, $\text{tol}$, `max_passes`, `max_iter`, and $\gamma$) will be systematically investigated during Phase 4.2 using validation data only.

### C. Manual Random Forest (Experiments A3 & B3)
- **Ensemble Topology:** 100 fully grown decision trees ($B=100$) trained on independent bootstrap partitions ($N=2,096$ per tree) with $\text{max\_features} = \lfloor\sqrt{9}\rfloor = 3$.
- **Feature Importances Across the Ensemble:**
  Impurity-based feature importance calculated from weighted Gini impurity reductions across all constituent decision tree splits:
  
| Feature | Importance (A3 - Mean) | Importance (B3 - Median) | Relative Role |
|---|---|---|---|
| **ph** | **0.1488 (14.88%)** | **0.1479 (14.79%)** | Highest weighted Gini impurity reduction |
| **Hardness** | **0.1319 (13.19%)** | **0.1305 (13.05%)** | Substantial weighted Gini impurity reduction |
| **Sulfate** | **0.1274 (12.74%)** | **0.1274 (12.74%)** | Consistent top-3 weighted Gini factor |
| **Solids** | **0.1221 (12.21%)** | **0.1217 (12.17%)** | Dissolved mineral concentration importance |
| **Chloramines** | **0.1206 (12.06%)** | **0.1202 (12.02%)** | Disinfection byproduct impurity reduction |
| **Conductivity** | 0.0964 (9.64%) | 0.0969 (9.69%) | Moderate weighted Gini impurity reduction |
| **Organic_carbon**| 0.0877 (8.77%) | 0.0882 (8.82%) | Organic contaminant impurity reduction |
| **Trihalomethanes**| 0.0854 (8.54%) | 0.0866 (8.66%) | Secondary chemical impurity reduction |
| **Turbidity** | 0.0797 (7.97%) | 0.0805 (8.05%) | Fine particle clarity impurity reduction |

- **Depth & Ensemble Behavior:** Because trees were grown without artificial depth truncation (`max_depth=None`), individual trees formed nuanced non-linear partitions capable of isolating complex multi-feature boundaries.

---

## 8. Comparative Evaluation and Water Quality Analysis

### A. Mean vs. Median Imputation Comparison
Across all three algorithms, the validation metrics between Pipeline A (Mean) and Pipeline B (Median) are remarkably close:
1. **Logistic Regression:** Accuracy ($61.64\%$), confusion matrix ($[320, 0, 201, 3]$), and balanced accuracy ($50.74\%$) are identical between mean and median imputation. ROC-AUC differs by only $0.0004$ ($0.4817$ vs. $0.4813$).
2. **SVM (RBF):** The discrete confusion matrix ($[293, 27, 143, 61]$), accuracy ($67.56\%$), and balanced accuracy ($60.73\%$) are identical. ROC-AUC is nearly identical ($0.7001$ for mean vs. $0.6994$ for median).
3. **Random Forest:** Mean imputation achieved slightly higher accuracy ($69.27\%$ vs. $68.13\%$) and balanced accuracy ($63.65\%$ vs. $62.44\%$), whereas median imputation yielded a slightly higher ROC-AUC ($0.7052$ vs. $0.6887$).
4. **Assessment:** The lack of sensitivity to imputation strategy indicates that missingness in the Kaggle dataset ($\sim 14.3\%$ in `ph`, $\sim 23.8\%$ in `Sulfate`, $\sim 4.9\%$ in `Trihalomethanes`) does not exhibit extreme skewness that would favor median over mean. However, neither strategy should be permanently locked until Phase 4.2 hyperparameter tuning is conducted.

### B. Algorithm Performance Hierarchy
1. **Manual Random Forest (A3/B3):** Top overall baseline classifier. Achieved the highest accuracy ($69.27\%$), highest balanced accuracy ($63.65\%$), highest macro F1 ($0.6359$), and highest ROC-AUC ($0.7052$ in B3).
2. **Manual SVM (A2/B2):** Strong non-linear discriminator. Produced the highest Class 0 Recall ($91.56\%$) among non-trivial models, the lowest False Potable count ($27$), and a competitive ROC-AUC ($0.7001$).
3. **Manual Logistic Regression (A1/B1):** Inadequate as a standalone linear classifier under default thresholding. Shows virtually zero recall on the potable class ($1.47\%$) and an ROC-AUC below random guess ($0.4817$).

```mermaid
graph TD
    A["Baseline Evaluation (524 Validation Records)"] --> B["Manual Random Forest"]
    A --> C["Manual SVM (RBF)"]
    A --> D["Manual Logistic Regression"]
    
    B --> B1["Accuracy: 69.27%"]
    B --> B2["Balanced Acc: 63.65%"]
    B --> B3["ROC-AUC: 0.7052"]
    B --> B4["Potable Recall: 38.24%"]
    
    C --> C1["Accuracy: 67.56%"]
    C --> C2["Balanced Acc: 60.73%"]
    C --> C3["ROC-AUC: 0.7001"]
    C --> C4["Non-Potable Recall: 91.56%"]
    
    D --> D1["Accuracy: 61.64% (Deceptive)"]
    D --> D2["Balanced Acc: 50.74%"]
    D --> D3["ROC-AUC: 0.4817"]
    D --> D4["Potable Recall: 1.47% (Collapsed)"]
```

---

## 9. Water-Quality Screening Domain Interpretation

In drinking water purification and quality monitoring, the costs of classification errors are asymmetric:

> [!CAUTION]
> ### The Critical Asymmetry of Water Classification Errors
> 1. **False Potable Error ($\text{Actual}=0, \text{Pred}=1$, False Positive):**
>    - **Physical Meaning:** Highly contaminated or toxic water is mistakenly certified as potable.
>    - **Practical Consequence:** Immediate risk of waterborne illnesses (e.g., cholera, dysentery, chemical toxicity from excessive trihalomethanes or sulfates). In municipal or domestic screening, this is a **critical failure mode**.
> 2. **False Non-Potable Error ($\text{Actual}=1, \text{Pred}=0$, False Negative):**
>    - **Physical Meaning:** Clean, potable water is flagged as suspect or non-potable.
>    - **Practical Consequence:** Water is diverted for secondary laboratory testing, additional chlorination, or filtration. This incurs economic and operational costs, but preserves consumer safety.

### Quantitative Safety Analysis Across Baseline Models:
- **Logistic Regression (A1/B1):** Although it has zero False Potables ($FP=0$), it achieved this trivially by classifying nearly the entire dataset as non-potable ($FN=201$). It fails entirely as a dual-class screening system.
- **SVM (A2/B2):** Produced **$27$ False Potables** out of 320 non-potable samples ($FP\text{ rate} = 8.44\%$), yielding a **Class 0 Recall of $91.56\%$**. This indicates that SVM is relatively conservative, successfully screening out $>91\%$ of non-potable samples.
- **Random Forest (A3/B3):** Produced **$35$ (Mean) to $38$ (Median) False Potables** ($FP\text{ rate} = 10.94\% - 11.88\%$), yielding a **Class 0 Recall of $88.12\% - 89.06\%$**. However, Random Forest detected substantially more potable water samples ($TP=78$ vs. $61$ for SVM), achieving a higher Potable Recall ($38.24\%$ vs. $29.90\%$).

### Public Health Disclaimer:
Baseline statistical models provide predictive screening based on mathematical approximations of physical attributes. **A positive potable prediction ($\hat{y}=1$) does NOT constitute a certified microbiological or clinical guarantee of water safety.** Real-world potability requires compliance with statutory multi-barrier testing protocols (e.g., WHO / Nepal National Drinking Water Quality Standards).

---

## 10. Visualizations and Graphical Artifacts

The following visual artifacts were generated using Matplotlib (Agg backend) and are preserved in `reports/model_evaluation/`:

1. **Baseline Metrics Comparison (`baseline_metrics_comparison.png`):**
   Displays comparative grouped bar charts across all six experiments for Accuracy, Balanced Accuracy, Macro F1, and ROC-AUC. Highlights the divergence between deceptive raw accuracy in Logistic Regression and balanced performance in SVM and Random Forest.
   
2. **Class Recall and Precision Comparison (`class_recall_comparison.png`):**
   Visualizes the safety trade-off between Class 0 Recall (screening contaminated water), Class 1 Recall (identifying drinkable water), and Class 1 Precision (trustworthiness of a potable alert).

3. **Validation ROC Curves (`roc_curves_baseline.png`):**
   Plots the empirical True Positive Rate against False Positive Rate across continuous thresholds for all six experiments. Demonstrates that SVM (AUC $0.7001$) and Random Forest (AUC $0.7052$) exhibit strong discrimination, whereas Logistic Regression traces near the diagonal chance line (AUC $0.4817$).

---

## 11. Unit Testing and Regression Verification

A dedicated test suite was implemented in `backend/ml/test_metrics.py` covering all metric formulas, edge cases, input validation, and pipeline leakage protection.

### Test Execution Summary

| Test Module / Target | Test Count | Status | Description |
|---|---|---|---|
| `backend.ml.test_metrics` | **27** | **Passed** | Confusion matrix orientation, accuracy, class-specific precision/recall/F1, macro metrics, balanced accuracy, perfect/reversed/tied ROC-AUC, zero division, invalid input rejection, nested split sizes, leakage verification |
| `backend.ml.test_data_split` | **12** | **Passed** | Stratified split sizes, class ratios, index preservation, disjointness |
| `backend.ml.test_imputation` | **19** | **Passed** | Mean/median imputation, training-only fitting, non-leakage |
| `backend.ml.test_scaling` | **19** | **Passed** | Z-score standardization, zero-variance handling, canonical feature order |
| `backend.ml.test_logistic_regression` | **30** | **Passed** | Sigmoid stability, binary cross-entropy, gradient descent, deterministic behavior |
| `backend.ml.test_svm` | **36** | **Passed** | SMO solver, dual optimization, kernel functions, KKT condition checking |
| `backend.ml.test_random_forest` | **56** | **Passed** | Gini splitting, bootstrap sampling, feature subspace selection, majority voting |
| `backend.ml.test_algorithm_compatibility` | **17** | **Passed** | Unified API compliance, feature consistency, probability/decision score shapes |
| **Total Test Suite** | **216** | **All Passed** | **Zero failures, zero errors (Execution time: 1.04s)** |

### Strict Compliance Verification
- **Scikit-learn Check:** Verified $0$ imports of `sklearn` across the entire codebase.
- **Prohibited Frameworks:** Verified $0$ imports of `scipy`, `seaborn`, `tensorflow`, `torch`, `keras`, `xgboost`, or `lightgbm`.
- **Untouched Final Test Set:** Verified that `X_outer_test` and `y_outer_test` ($656$ records) were **never accessed or fitted** by any pipeline, model, or metric evaluation.

---

## 12. Recommendations for Phase 4.2 (Hyperparameter Tuning)

Based on baseline validation findings, the following directions are recommended for Phase 4.2:
1. **Logistic Regression Threshold Tuning:** The linear model's collapse on Class 1 is heavily driven by the default threshold $\tau=0.5$. In Phase 4.2, testing decision thresholds in the range $[0.35, 0.45]$ may recover meaningful potable recall.
2. **SVM Soft-Margin ($C$) and Kernel Bandwidth ($\gamma$):** Exploring $C \in [0.1, 10.0]$ and fine-tuning $\gamma$ could reduce the number of active support vectors and accelerate SMO convergence while improving margin separation.
3. **Random Forest Tree Depth and Node Splitting:** Tuning `min_samples_leaf` ($[2, 5, 10]$) and `max_depth` ($[10, 15, 20]$) can regularize the individual trees against overfitting and improve generalization on the non-potable class.
4. **Class Imbalance Mitigation:** The $61:39$ class ratio significantly affects linear decision boundaries. Exploring loss-weighting or decision threshold adjustment will be critical before final model selection.
