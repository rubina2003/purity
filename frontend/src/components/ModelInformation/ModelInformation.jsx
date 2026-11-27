import React from 'react';
import { VERIFIED_MODEL_BENCHMARKS } from '../../config/waterData';
import './ModelInformation.css';

export default function ModelInformation({ liveModelInfo, embeddedInPage = false }) {
  const manifestVersion = liveModelInfo?.manifest_version || '1.0.0';
  const pipelineLabel =
    liveModelInfo?.preprocessing?.pipeline || 'Mean Imputation + Standard Scaling';
  const trainCount = liveModelInfo?.preprocessing?.training_records_used || 2620;

  return (
    <section
      id="models"
      className={embeddedInPage ? '' : 'models-section'}
      aria-label="Model architecture and held-out metrics"
    >
      <div className="container">
        {!embeddedInPage && (
          <div className="models-header-grid">
            <div>
              <span className="mono-label models-kicker">05 — Model Architecture</span>
              <h2 id="models-heading" className="models-title">
                Three independent algorithms,{' '}
                <span className="serif-italic">built from scratch.</span>
              </h2>
            </div>

            <p className="models-intro">
              All classifiers were trained strictly on the 2,620-record outer training
              partition and evaluated once on the strictly isolated 656-record held-out
              test partition. Logistic Regression serves as the linear baseline; no
              meta-ensemble or unverified model combination is used.
            </p>
          </div>
        )}

        <div className="models-dataset-strip" role="list" aria-label="Dataset and pipeline metadata">
          <div className="models-dataset-cell" role="listitem">
            <span className="mono-label" style={{ color: 'var(--text-on-light-subtle)' }}>
              Training Dataset
            </span>
            <span className="models-dataset-val">Kaggle Water Potability</span>
            <span className="models-dataset-sub">
              3,276 samples · 9 numerical features
            </span>
          </div>

          <div className="models-dataset-cell" role="listitem">
            <span className="mono-label" style={{ color: 'var(--text-on-light-subtle)' }}>
              Binary Target Balance
            </span>
            <span className="models-dataset-val">60.99% vs. 39.01%</span>
            <span className="models-dataset-sub">
              1,998 Non-potable (0) · 1,278 Potable (1)
            </span>
          </div>

          <div className="models-dataset-cell" role="listitem">
            <span className="mono-label" style={{ color: 'var(--text-on-light-subtle)' }}>
              Preprocessing Pipeline
            </span>
            <span className="models-dataset-val">{pipelineLabel}</span>
            <span className="models-dataset-sub">
              Fitted on {trainCount.toLocaleString()} outer training rows only
            </span>
          </div>

          <div className="models-dataset-cell" role="listitem">
            <span className="mono-label" style={{ color: 'var(--text-on-light-subtle)' }}>
              Artifact Registry
            </span>
            <span className="models-dataset-val">JSON Schema v{manifestVersion}</span>
            <span className="models-dataset-sub">
              {liveModelInfo
                ? 'Live metadata verified via GET /api/models'
                : 'Verified Phase 5 artifact specification'}
            </span>
          </div>
        </div>

        <div className="models-cards-grid">
          {VERIFIED_MODEL_BENCHMARKS.map((m) => (
            <article key={m.id} className="model-spec-card">
              <div>
                <div className="mono-label model-spec-eyebrow">
                  <span>{m.candidateId}</span>
                  <span>Held-Out N = 656</span>
                </div>
                <h3 className="model-spec-name">{m.name}</h3>
                <p className="model-spec-role">{m.role}</p>
                <p className="model-spec-desc">{m.implementation}</p>
                <div className="model-spec-output-box">
                  <strong>Output quantity: </strong>
                  {m.outputDescription}
                </div>
              </div>

              <div className="model-metrics-table">
                <div className="model-metric-line">
                  <span className="model-metric-key">Overall Accuracy</span>
                  <span className="model-metric-val">{m.metrics.accuracy}</span>
                </div>
                <div className="model-metric-line">
                  <span className="model-metric-key">Balanced Accuracy</span>
                  <span className="model-metric-val">{m.metrics.balancedAccuracy}</span>
                </div>
                <div className="model-metric-line">
                  <span className="model-metric-key">Macro F1-Score</span>
                  <span className="model-metric-val">{m.metrics.macroF1}</span>
                </div>
                <div className="model-metric-line">
                  <span className="model-metric-key">Potable Precision / Recall</span>
                  <span className="model-metric-val">
                    {m.metrics.potablePrecision} / {m.metrics.potableRecall}
                  </span>
                </div>
                <div className="model-metric-line">
                  <span className="model-metric-key">Continuous ROC-AUC</span>
                  <span className="model-metric-val">{m.metrics.rocAuc}</span>
                </div>
                <div className="model-confusion-line">{m.metrics.confusion}</div>
              </div>
            </article>
          ))}
        </div>

        <p className="models-independence-note">
          <strong>Evaluation note:</strong> SVM-3 achieves the highest held-out accuracy
          (68.14%) and potable precision (70.80%, 33 false positives), whereas RF-Base
          achieves the highest balanced accuracy (62.13%) and macro F1 (0.6196, identifying
          96 true potable samples). Logistic Regression (LR-2) documents the linear baseline
          behavior where standardized features are not linearly separable at threshold τ = 0.50.
        </p>
      </div>
    </section>
  );
}
