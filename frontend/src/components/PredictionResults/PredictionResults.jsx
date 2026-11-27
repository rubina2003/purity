import React from 'react';
import { Link } from 'react-router-dom';
import './PredictionResults.css';

function formatNumber(val, digits = 5) {
  if (typeof val !== 'number' || !Number.isFinite(val)) {
    return null;
  }
  return val.toFixed(digits);
}

function resolveClassification(modelData) {
  if (!modelData || typeof modelData !== 'object') {
    return { valid: false, label: 'Result unavailable', isPotable: false };
  }
  const cls = modelData.predicted_class;
  const rawLabel = modelData.predicted_label;

  if (cls === 1 || rawLabel === 'Potable') {
    return { valid: true, label: 'Potable', isPotable: true };
  }
  if (cls === 0 || rawLabel === 'Non-potable') {
    return { valid: true, label: 'Non-potable', isPotable: false };
  }
  return { valid: false, label: 'Uninterpretable output', isPotable: false };
}

export default function PredictionResults({ predictionResponse, isSubmitting }) {
  if (!predictionResponse && !isSubmitting) {
    return (
      <aside className="results-panel" aria-label="Model prediction results">
        <div className="results-panel-header">
          <h3 className="results-panel-title">Model Verdicts</h3>
          <span className="mono-label" style={{ color: 'var(--text-on-light-subtle)' }}>
            Awaiting Sample
          </span>
        </div>

        <div className="results-empty-state">
          <p className="results-empty-title">No live sample evaluated yet</p>
          <p className="results-empty-copy">
            Submit physicochemical measurements on the left to query Support
            Vector Machine, Random Forest, and Logistic Regression simultaneously
            via the Flask API.
          </p>
        </div>

        <div className="results-comparability-note">
          <p>
            <strong>Model-based estimate:</strong> Predictions reflect statistical
            patterns in the Kaggle benchmark dataset and do not certify
            drinking-water safety.
          </p>
        </div>
      </aside>
    );
  }

  if (isSubmitting && !predictionResponse) {
    return (
      <aside className="results-panel" aria-busy="true" aria-label="Running model inference">
        <div className="results-panel-header">
          <h3 className="results-panel-title">Model Verdicts</h3>
          <span className="mono-label" style={{ color: 'var(--accent-blue)' }}>
            Computing…
          </span>
        </div>
        <div className="results-empty-state">
          <p className="results-empty-title">Evaluating across 3 custom classifiers</p>
          <p className="results-empty-copy">
            Applying training-derived imputation and standardization, then scoring
            SVM-3, RF-Base, and LR-2…
          </p>
        </div>
      </aside>
    );
  }

  const results = predictionResponse?.results || {};
  const historySaved = Boolean(predictionResponse?.history_saved);
  const historyId = predictionResponse?.history_id;

  const svm = results.svm;
  const rf = results.random_forest;
  const lr = results.logistic_regression;

  const svmClass = resolveClassification(svm);
  const rfClass = resolveClassification(rf);
  const lrClass = resolveClassification(lr);

  const svmScore = formatNumber(svm?.decision_score, 5);
  const rfVote = formatNumber(rf?.class_1_vote_proportion, 4);
  const lrProb = formatNumber(lr?.estimated_probability_class_1, 5);

  return (
    <aside className="results-panel" aria-live="polite" aria-label="Live model prediction results">
      <div className="results-panel-header">
        <h3 className="results-panel-title">Live Model Verdicts</h3>
        <span className="mono-label" style={{ color: 'var(--accent-blue)' }}>
          {isSubmitting ? 'Updating…' : '3 Independent Classifiers'}
        </span>
      </div>

      {/* Persistence feedback strictly driven by history_saved */}
      {historySaved ? (
        <div className="results-persistence-banner results-persistence-banner--saved">
          <span>
            Saved to prediction history
            {historyId !== undefined && historyId !== null ? ` · Record #${historyId}` : ''}
          </span>
          <Link to="/history" className="results-history-jump">
            View archive →
          </Link>
        </div>
      ) : (
        <div className="results-persistence-banner results-persistence-banner--unsaved">
          <span>
            Prediction succeeded, but this record could not be saved to history
            (database service unavailable).
          </span>
        </div>
      )}

      <div className="results-models-stack">
        {/* 1. Support Vector Machine */}
        <article className="model-result-card">
          <div className="model-result-top">
            <div>
              <span className="model-result-name">
                {svm?.model_name || 'Support Vector Machine'}
              </span>
              <span className="model-result-role">Candidate SVM-3 · RBF Kernel</span>
            </div>
            <span
              className={`verdict-badge ${
                !svmClass.valid
                  ? 'verdict-badge--missing'
                  : svmClass.isPotable
                  ? 'verdict-badge--potable'
                  : 'verdict-badge--nonpotable'
              }`}
            >
              {svmClass.label}
            </span>
          </div>

          <div className="model-score-row">
            <span className="model-score-label">Raw decision score (margin)</span>
            <span className="model-score-value">
              {svmScore !== null ? (Number(svmScore) >= 0 ? `+${svmScore}` : svmScore) : '—'}
            </span>
          </div>
          <p className="model-score-note">
            Signed kernel margin <em>f(x)</em>: values ≥ 0 classify as Potable; values &lt; 0
            classify as Non-potable. Not a probability or Euclidean distance.
          </p>
        </article>

        {/* 2. Random Forest */}
        <article className="model-result-card">
          <div className="model-result-top">
            <div>
              <span className="model-result-name">
                {rf?.model_name || 'Random Forest'}
              </span>
              <span className="model-result-role">Candidate RF-Base · 100 Gini Trees</span>
            </div>
            <span
              className={`verdict-badge ${
                !rfClass.valid
                  ? 'verdict-badge--missing'
                  : rfClass.isPotable
                  ? 'verdict-badge--potable'
                  : 'verdict-badge--nonpotable'
              }`}
            >
              {rfClass.label}
            </span>
          </div>

          <div className="model-score-row">
            <span className="model-score-label">Tree-vote proportion (Class 1)</span>
            <span className="model-score-value">
              {rfVote !== null
                ? `${rfVote} (${Math.round(rf.class_1_vote_proportion * 100)} / 100 trees)`
                : '—'}
            </span>
          </div>

          {rfVote !== null && (
            <div className="model-score-bar-track" aria-hidden="true">
              <div
                className="model-score-bar-fill"
                style={{ width: `${Math.max(0, Math.min(100, rf.class_1_vote_proportion * 100))}%` }}
              />
            </div>
          )}

          <p className="model-score-note">
            Uncalibrated fraction of decision trees voting Potable (majority threshold
            0.50). Not a post-hoc calibrated probability.
          </p>
        </article>

        {/* 3. Logistic Regression */}
        <article className="model-result-card">
          <div className="model-result-top">
            <div>
              <span className="model-result-name">
                {lr?.model_name || 'Logistic Regression'}
              </span>
              <span className="model-result-role">Candidate LR-2 · Linear Baseline</span>
            </div>
            <span
              className={`verdict-badge ${
                !lrClass.valid
                  ? 'verdict-badge--missing'
                  : lrClass.isPotable
                  ? 'verdict-badge--potable'
                  : 'verdict-badge--nonpotable'
              }`}
            >
              {lrClass.label}
            </span>
          </div>

          <div className="model-score-row">
            <span className="model-score-label">Estimated sigmoid probability</span>
            <span className="model-score-value">{lrProb !== null ? lrProb : '—'}</span>
          </div>

          {lrProb !== null && (
            <div className="model-score-bar-track" aria-hidden="true">
              <div
                className="model-score-bar-fill"
                style={{ width: `${Math.max(0, Math.min(100, lr.estimated_probability_class_1 * 100))}%` }}
              />
            </div>
          )}

          <p className="model-score-note">
            Parametric sigmoid output σ(wᵀx + b) evaluated at threshold τ = 0.50
            (linear baseline reference).
          </p>
        </article>
      </div>

      <div className="results-comparability-note">
        <p>
          <strong>Score interpretation:</strong> Sigmoid probabilities, raw SVM
          margins, and Random Forest vote proportions are distinct mathematical
          quantities and are not directly comparable on a single scale.
        </p>
        <p>
          <strong>Safety notice:</strong> These outputs are computational
          model-based estimates and do not certify drinking-water safety or
          replace accredited laboratory testing.
        </p>
      </div>
    </aside>
  );
}
