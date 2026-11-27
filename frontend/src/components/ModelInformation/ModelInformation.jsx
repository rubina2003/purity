import React from 'react';
import { VERIFIED_MODEL_BENCHMARKS } from '../../config/waterData';
import Skeleton from '../Skeleton/Skeleton';
import './ModelInformation.css';

function ModelInformationSkeleton() {
  return (
    <div aria-busy="true" aria-label="Loading model specifications">
      <div className="models-dataset-strip">
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className="models-dataset-cell">
            <Skeleton width="46%" height="11px" />
            <Skeleton width="78%" height="20px" style={{ marginTop: '4px' }} />
            <Skeleton width="90%" height="13px" style={{ marginTop: '2px' }} />
          </div>
        ))}
      </div>

      <div className="models-cards-grid">
        {[0, 1, 2].map((i) => (
          <div key={i} className="model-spec-card">
            <div>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '12px' }}>
                <Skeleton width="64px" height="12px" />
                <Skeleton width="92px" height="12px" />
              </div>
              <Skeleton width="72%" height="24px" style={{ marginBottom: '8px' }} />
              <Skeleton width="58%" height="14px" style={{ marginBottom: '16px' }} />
              <Skeleton width="100%" height="13px" style={{ marginBottom: '7px' }} />
              <Skeleton width="94%" height="13px" style={{ marginBottom: '7px' }} />
              <Skeleton width="82%" height="13px" style={{ marginBottom: '16px' }} />
              <Skeleton width="100%" height="64px" radius="10px" />
            </div>

            <div className="model-metrics-table">
              {[0, 1, 2, 3, 4].map((r) => (
                <div key={r} className="model-metric-line">
                  <Skeleton width="44%" height="13px" />
                  <Skeleton width="24%" height="13px" />
                </div>
              ))}
              <Skeleton width="88%" height="11px" style={{ marginTop: '8px' }} />
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

export default function ModelInformation({
  liveModelInfo,
  modelsError = '',
  isLoadingModels = false,
  embeddedInPage = false,
}) {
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
              <span className="mono-label models-kicker">Model Architecture</span>
              <h2 id="models-heading" className="models-title">
                Three independent classifiers,{' '}
                <span className="serif-italic">built from scratch.</span>
              </h2>
            </div>

            <p className="models-intro">
              Each model was trained on 2,620 water samples and evaluated once on
              656 held-out test records. Logistic Regression serves as the linear
              baseline; all three models operate independently without an ensemble.
            </p>
          </div>
        )}

        {isLoadingModels ? (
          <ModelInformationSkeleton />
        ) : (
          <>
            {modelsError && (
              <div className="models-fallback-notice" role="status">
                <strong>Live metadata unavailable:</strong> {modelsError} Showing verified
                held-out model specifications below.
              </div>
            )}

            <div
              className="models-dataset-strip"
              role="list"
              aria-label="Dataset and pipeline metadata"
            >
              <div className="models-dataset-cell" role="listitem">
                <span className="mono-label" style={{ color: 'var(--text-on-light-subtle)' }}>
                  Reference Dataset
                </span>
                <span className="models-dataset-val">Kaggle Water Potability</span>
                <span className="models-dataset-sub">
                  3,276 samples · 9 numerical features
                </span>
              </div>

              <div className="models-dataset-cell" role="listitem">
                <span className="mono-label" style={{ color: 'var(--text-on-light-subtle)' }}>
                  Target Distribution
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
                  Fitted on {trainCount.toLocaleString()} training rows only
                </span>
              </div>

              <div className="models-dataset-cell" role="listitem">
                <span className="mono-label" style={{ color: 'var(--text-on-light-subtle)' }}>
                  Model Bundle
                </span>
                <span className="models-dataset-val">JSON Registry v{manifestVersion}</span>
                <span className="models-dataset-sub">
                  {liveModelInfo
                    ? 'Verified live via GET /api/models'
                    : 'Saved model registry specification'}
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
              <strong>Performance summary:</strong> SVM-3 delivers the highest held-out
              accuracy (68.14%) and potable precision (70.80%, 33 false positives),
              while RF-Base delivers the highest balanced accuracy (62.13%) and macro
              F1 (0.6196, 96 true positives). Logistic Regression (LR-2) establishes the
              linear baseline at threshold τ = 0.50.
            </p>
          </>
        )}
      </div>
    </section>
  );
}
