import React, { useEffect, useRef } from 'react';
import { CANONICAL_PARAMETERS } from '../../config/waterData';
import Skeleton from '../Skeleton/Skeleton';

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
  if (!pred || typeof pred !== 'object') {
    return <span className="history-pill">Unavailable</span>;
  }
  const isPotable = pred.predicted_class === 1 || pred.predicted_label === 'Potable';
  const isNonPotable = pred.predicted_class === 0 || pred.predicted_label === 'Non-potable';
  if (!isPotable && !isNonPotable) {
    return <span className="history-pill">Unavailable</span>;
  }
  return (
    <span className={`history-pill ${isPotable ? 'history-pill--potable' : 'history-pill--nonpotable'}`}>
      {isPotable ? 'Potable' : 'Non-potable'}
    </span>
  );
}

function DetailModalSkeleton() {
  return (
    <div aria-busy="true" aria-label="Loading record details">
      <Skeleton width="210px" height="12px" style={{ marginBottom: '12px' }} />
      <div className="history-detail-features-grid">
        {Array.from({ length: 9 }).map((_, idx) => (
          <div key={idx} className="history-detail-feature-box">
            <Skeleton width="72%" height="11px" style={{ marginBottom: '4px' }} />
            <Skeleton width="48%" height="16px" />
          </div>
        ))}
      </div>

      <Skeleton width="150px" height="12px" style={{ marginBottom: '12px' }} />
      <div className="history-detail-models">
        {[0, 1, 2].map((idx) => (
          <div key={idx} className="history-detail-model-row">
            <div style={{ flex: 1 }}>
              <Skeleton width="46%" height="15px" style={{ marginBottom: '6px' }} />
              <Skeleton width="62%" height="12px" />
            </div>
            <Skeleton width="84px" height="26px" pill />
          </div>
        ))}
      </div>
    </div>
  );
}

export default function HistoryDetailModal({
  isOpen,
  isLoading,
  error,
  record,
  onClose,
}) {
  const dialogRef = useRef(null);
  const closeBtnRef = useRef(null);
  const previousFocusRef = useRef(null);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  useEffect(() => {
    if (!isOpen) {
      const prevEl = previousFocusRef.current;
      previousFocusRef.current = null;
      if (prevEl && typeof prevEl.focus === 'function') {
        prevEl.focus();
        window.requestAnimationFrame(() => {
          if (document.activeElement !== prevEl && document.contains(prevEl)) {
            prevEl.focus();
          }
        });
      }
      return undefined;
    }

    previousFocusRef.current = document.activeElement;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';

    const focusClose = () => {
      closeBtnRef.current?.focus({ preventScroll: true });
    };
    focusClose();
    const focusRaf = window.requestAnimationFrame(() => {
      if (!dialogRef.current?.contains(document.activeElement)) {
        focusClose();
      }
    });

    const onKeyDown = (e) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onCloseRef.current();
        return;
      }
      if (e.key === 'Tab') {
        const dialog = dialogRef.current;
        if (!dialog) return;
        const focusables = Array.from(
          dialog.querySelectorAll(
            'a[href], button:not([disabled]), input:not([disabled]), [tabindex]:not([tabindex="-1"])'
          )
        );
        if (focusables.length === 0) return;
        const first = focusables[0];
        const last = focusables[focusables.length - 1];
        const active = document.activeElement;
        if (e.shiftKey) {
          if (!dialog.contains(active) || active === first) {
            e.preventDefault();
            last.focus();
          }
        } else if (!dialog.contains(active) || active === last) {
          e.preventDefault();
          first.focus();
        }
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.cancelAnimationFrame(focusRaf);
      document.body.style.overflow = prevOverflow;
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [isOpen]);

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
        ref={dialogRef}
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
            {isLoading ? (
              <Skeleton width="240px" height="12px" style={{ marginTop: '8px' }} />
            ) : (
              record && (
                <p className="history-modal-sub">
                  Recorded {formatTimestamp(record.created_at)} · Model bundle v
                  {record.model_version || '1.0.0'}
                </p>
              )
            )}
          </div>

          <button
            ref={closeBtnRef}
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

        {isLoading && <DetailModalSkeleton />}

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
              timestamp and do not constitute laboratory certification.
            </p>
          </>
        )}
      </div>
    </div>
  );
}
