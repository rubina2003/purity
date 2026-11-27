import React, { useEffect } from 'react';
import { CANONICAL_PARAMETERS } from '../../config/waterData';

function formatTimestamp(isoString) {
  if (!isoString) return 'Timestamp unavailable';
  const d = new Date(isoString);
  if (Number.isNaN(d.getTime())) return isoString;
  return d.toLocaleString(undefined, {
    year: 'numeric',
    month: 'short',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

function renderVerdictBadge(pred) {
  const isPotable = pred?.predicted_class === 1 || pred?.predicted_label === 'Potable';
  return (
    <span className={`history-pill ${isPotable ? 'history-pill--potable' : 'history-pill--nonpotable'}`}>
      {isPotable ? 'Potable' : 'Non-potable'}
    </span>
  );
}

export default function HistoryDetailModal({
  isOpen,
  isLoading,
  error,
  record,
  onClose,
}) {
  useEffect(() => {
    if (!isOpen) return undefined;
    const onKeyDown = (e) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  const features = record?.features || {};
  const preds = record?.predictions || {};

  return (
    <div
      className="history-modal-backdrop"
      role="presentation"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className="history-modal-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="history-detail-title"
      >
        <div className="history-modal-header">
          <div>
            <h3 id="history-detail-title" className="history-modal-title">
              {record ? `Assessment Record #${record.id}` : 'Assessment Record Detail'}
            </h3>
            {record && (
              <p className="history-modal-sub">
                Recorded {formatTimestamp(record.created_at)} · Model bundle v
                {record.model_version || '1.0.0'}
              </p>
            )}
          </div>

          <button
            type="button"
            className="history-modal-close"
            onClick={onClose}
            aria-label="Close record detail"
          >
            <svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden="true">
              <path
                d="M3.5 3.5L12.5 12.5M12.5 3.5L3.5 12.5"
                stroke="currentColor"
                strokeWidth="1.5"
                strokeLinecap="round"
              />
            </svg>
          </button>
        </div>

        {isLoading && (
          <div className="history-state-box">
            <p className="history-state-title">Loading record details…</p>
            <p className="history-state-copy">Querying GET /api/history/&lt;id&gt; from MySQL.</p>
          </div>
        )}

        {!isLoading && error && (
          <div className="assessment-form-alert" role="alert">
            <strong>Unable to load record: </strong>
            <span>{error}</span>
          </div>
        )}

        {!isLoading && !error && record && (
          <>
            <span className="mono-label history-detail-section-title">
              Recorded Physicochemical Inputs (9 Parameters)
            </span>
            <div className="history-detail-features-grid">
              {CANONICAL_PARAMETERS.map((param) => {
                const rawVal = features[param.key];
                const isNull = rawVal === null || rawVal === undefined;
                return (
                  <div key={param.key} className="history-detail-feature-box">
                    <span className="history-detail-feature-name">
                      {param.label} ({param.unit})
                    </span>
                    {isNull ? (
                      <span className="history-detail-feature-val--null">
                        Unmeasured (null — imputed)
                      </span>
                    ) : (
                      <span className="history-detail-feature-val">
                        {Number(rawVal).toFixed(param.key === 'Solids' ? 1 : 3)}
                      </span>
                    )}
                  </div>
                );
              })}
            </div>

            <span className="mono-label history-detail-section-title">
              Stored Model Outputs
            </span>
            <div className="history-detail-models">
              <div className="history-detail-model-row">
                <div>
                  <strong>Support Vector Machine (SVM-3)</strong>
                  <div className="history-detail-score">
                    Raw decision score (margin):{' '}
                    {typeof preds.svm?.decision_score === 'number'
                      ? preds.svm.decision_score.toFixed(5)
                      : '—'}
                  </div>
                </div>
                {renderVerdictBadge(preds.svm)}
              </div>

              <div className="history-detail-model-row">
                <div>
                  <strong>Random Forest (RF-Base)</strong>
                  <div className="history-detail-score">
                    Uncalibrated tree-vote proportion:{' '}
                    {typeof preds.random_forest?.class_1_vote_proportion === 'number'
                      ? preds.random_forest.class_1_vote_proportion.toFixed(4)
                      : '—'}
                  </div>
                </div>
                {renderVerdictBadge(preds.random_forest)}
              </div>

              <div className="history-detail-model-row">
                <div>
                  <strong>Logistic Regression (LR-2 Baseline)</strong>
                  <div className="history-detail-score">
                    Estimated sigmoid probability:{' '}
                    {typeof preds.logistic_regression?.estimated_probability_class_1 === 'number'
                      ? preds.logistic_regression.estimated_probability_class_1.toFixed(5)
                      : '—'}
                  </div>
                </div>
                {renderVerdictBadge(preds.logistic_regression)}
              </div>
            </div>

            <p className="model-score-note">
              Stored values reflect model-based estimates computed at the recorded
              timestamp and do not constitute certified laboratory verification.
            </p>
          </>
        )}
      </div>
    </div>
  );
}
