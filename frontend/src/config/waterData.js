/**
 * Verified canonical parameter definitions, model benchmark data, and
 * regulatory standards references for Purity.
 *
 * Every key in CANONICAL_PARAMETERS matches backend/ml/eda.py and
 * backend/app/utils/validation.py exactly (case-sensitive).
 */

export const CANONICAL_PARAMETERS = [
  {
    key: 'ph',
    label: 'pH',
    unit: 'pH units',
    placeholder: '7.08',
    datasetRange: '0.00 – 14.00',
    trainingMean: 7.09502,
    description: 'Acid–base balance of the water sample.',
    sampleValue: '7.25',
  },
  {
    key: 'Hardness',
    label: 'Hardness',
    unit: 'mg/L',
    placeholder: '196.4',
    datasetRange: '47.43 – 323.12',
    trainingMean: 196.6984,
    description: 'Dissolved calcium and magnesium mineral concentration.',
    sampleValue: '185.0',
  },
  {
    key: 'Solids',
    label: 'Solids',
    unit: 'ppm (dataset)',
    placeholder: '22014',
    datasetRange: '320.94 – 61,227.20',
    trainingMean: 22006.04459,
    description: 'Dissolved solids value as recorded on the Kaggle dataset scale.',
    sampleValue: '19500.0',
  },
  {
    key: 'Chloramines',
    label: 'Chloramines',
    unit: 'ppm',
    placeholder: '7.12',
    datasetRange: '0.35 – 13.13',
    trainingMean: 7.10602,
    description: 'Residual chloramine disinfectant concentration.',
    sampleValue: '6.95',
  },
  {
    key: 'Sulfate',
    label: 'Sulfate',
    unit: 'mg/L',
    placeholder: '333.8',
    datasetRange: '129.00 – 481.03',
    trainingMean: 333.81904,
    description: 'Dissolved sulfate mineral concentration.',
    sampleValue: '315.0',
  },
  {
    key: 'Conductivity',
    label: 'Conductivity',
    unit: 'µS/cm',
    placeholder: '426.2',
    datasetRange: '181.48 – 753.34',
    trainingMean: 426.13632,
    description: 'Electrical conductivity indicating ionic content.',
    sampleValue: '425.0',
  },
  {
    key: 'Organic_carbon',
    label: 'Organic carbon',
    unit: 'ppm',
    placeholder: '14.29',
    datasetRange: '2.20 – 28.30',
    trainingMean: 14.2713,
    description: 'Total organic carbon concentration in the sample.',
    sampleValue: '12.8',
  },
  {
    key: 'Trihalomethanes',
    label: 'Trihalomethanes',
    unit: 'µg/L',
    placeholder: '66.4',
    datasetRange: '0.74 – 124.00',
    trainingMean: 66.6689,
    description: 'Disinfection by-product concentration.',
    sampleValue: '63.0',
  },
  {
    key: 'Turbidity',
    label: 'Turbidity',
    unit: 'NTU',
    placeholder: '3.97',
    datasetRange: '1.45 – 6.74',
    trainingMean: 3.96744,
    description: 'Optical clarity and suspended particulate matter.',
    sampleValue: '3.4',
  },
];

/**
 * Verified Phase 4.3 independent held-out test metrics (N = 656: 400 Class 0, 256 Class 1)
 * from reports/model_evaluation/phase4_3_final_test_evaluation.md.
 */
export const VERIFIED_MODEL_BENCHMARKS = [
  {
    id: 'svm',
    candidateId: 'SVM-3',
    name: 'Support Vector Machine',
    role: 'Highest Held-Out Accuracy & Potable Precision',
    implementation:
      'Implemented manually via vectorized Sequential Minimal Optimization (SMO) with a Radial Basis Function (RBF) kernel (C = 1.0, γ = scale, tol = 0.05; 1,964 active support vectors).',
    outputDescription:
      'Raw signed decision margin f(x). Predicts Potable (1) when f(x) ≥ 0 and Non-potable (0) when f(x) < 0. Not a probability or geometric distance.',
    metrics: {
      accuracy: '68.14%',
      balancedAccuracy: '61.50%',
      macroF1: '0.6060',
      potablePrecision: '70.80%',
      potableRecall: '31.25%',
      rocAuc: '0.6802',
      confusion: 'TN 367 · FP 33 · FN 176 · TP 80',
    },
  },
  {
    id: 'random_forest',
    candidateId: 'RF-Base',
    name: 'Random Forest',
    role: 'Highest Balanced Accuracy & Macro F1',
    implementation:
      'Implemented manually as an ensemble of 100 unpruned binary decision trees built with Gini impurity reduction, bootstrap sampling, and √p = 3 random candidate features per split.',
    outputDescription:
      'Uncalibrated positive tree-vote proportion (fraction of 100 trees voting Class 1). Predicts Potable (1) at ≥ 0.50. Not a post-hoc calibrated probability.',
    metrics: {
      accuracy: '67.53%',
      balancedAccuracy: '62.13%',
      macroF1: '0.6196',
      potablePrecision: '64.43%',
      potableRecall: '37.50%',
      rocAuc: '0.6678',
      confusion: 'TN 347 · FP 53 · FN 160 · TP 96',
    },
  },
  {
    id: 'logistic_regression',
    candidateId: 'LR-2',
    name: 'Logistic Regression',
    role: 'Linear Baseline Model',
    implementation:
      'Implemented manually via vectorized batch gradient descent minimizing log-sum-exp stabilized binary cross-entropy loss (learning rate = 0.05, 1,000 epochs, threshold τ = 0.50).',
    outputDescription:
      'Estimated sigmoid probability σ(wᵀx + b) ∈ (0, 1). Demonstrates the limitation of a single linear hyperplane on non-linearly overlapping water chemistry.',
    metrics: {
      accuracy: '60.98%',
      balancedAccuracy: '50.00%',
      macroF1: '0.3788',
      potablePrecision: '0.00%',
      potableRecall: '0.00%',
      rocAuc: '0.4934',
      confusion: 'TN 400 · FP 0 · FN 256 · TP 0',
    },
  },
];

/**
 * Verified regulatory reference values from Nepal National Drinking Water Quality
 * Standards (NDWQS) 2079 and WHO Guidelines for Drinking-water Quality (4th Ed.).
 * Static reference only — distinct from ML classification.
 */
export const VERIFIED_STANDARDS_TABLE = [
  {
    parameter: 'pH',
    ndwqs: '6.5 – 8.5',
    who: '6.5 – 8.5 (operational)',
    unit: 'pH units',
    datasetRelation: 'Direct parameter match (`ph`).',
  },
  {
    parameter: 'Turbidity',
    ndwqs: '5',
    who: '5 (acceptability)',
    unit: 'NTU',
    datasetRelation: 'Direct parameter match (`Turbidity`).',
  },
  {
    parameter: 'Total Hardness (as CaCO₃)',
    ndwqs: '500',
    who: '300 (taste/scale threshold)',
    unit: 'mg/L',
    datasetRelation: 'Direct parameter match (`Hardness`).',
  },
  {
    parameter: 'Sulfate (SO₄²⁻)',
    ndwqs: '250',
    who: '250 (acceptability)',
    unit: 'mg/L',
    datasetRelation: 'Direct parameter match (`Sulfate`).',
  },
  {
    parameter: 'Electrical Conductivity',
    ndwqs: '1500',
    who: '— (not directly set)',
    unit: 'µS/cm',
    datasetRelation: 'Direct parameter match (`Conductivity`).',
  },
  {
    parameter: 'Chloramines (Monochloramine)',
    ndwqs: '— (Free residual Cl₂: 0.10 – 0.50)',
    who: '3 (monochloramine guideline)',
    unit: 'mg/L (ppm)',
    datasetRelation: 'Dataset records total `Chloramines` in ppm.',
  },
  {
    parameter: 'Trihalomethanes (THMs)',
    ndwqs: '—',
    who: 'Compound-specific limits (e.g., chloroform 300 µg/L)',
    unit: 'µg/L',
    datasetRelation: 'Dataset records aggregate `Trihalomethanes` in µg/L.',
  },
  {
    parameter: 'Total Organic Carbon (TOC)',
    ndwqs: '—',
    who: 'No fixed numeric health limit (treatment indicator)',
    unit: 'ppm (mg/L)',
    datasetRelation: 'Dataset records `Organic_carbon` in ppm.',
  },
  {
    parameter: 'Total Dissolved Solids (TDS) vs. Solids',
    ndwqs: '1000',
    who: '600 – 1000 (palatability)',
    unit: 'mg/L',
    datasetRelation:
      'Not assumed equivalent to dataset `Solids` (mean ≈ 22,014 ppm) without verified analytical unit/method equivalence.',
  },
  {
    parameter: 'E. coli & Total Coliforms',
    ndwqs: '0 per 100 mL',
    who: '0 per 100 mL',
    unit: 'CFU / 100 mL',
    datasetRelation:
      'Absent from physicochemical dataset — requires certified microbiological laboratory testing.',
  },
];
