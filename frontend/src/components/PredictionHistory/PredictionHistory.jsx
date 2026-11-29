import React, { useCallback, useEffect, useState } from 'react';
import { fetchHistoryDetail, fetchPredictionHistory } from '../../services/api';
import { triggerWaterRipple } from '../../utils/waterRipple';
import Skeleton from '../Skeleton/Skeleton';
import HistoryDetailModal from './HistoryDetailModal';
import './PredictionHistory.css';

const PAGE_SIZE = 8;

function formatShortDate(iso) {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, {
    month: 'short',
    day: '2-digit',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

function summarizeReadings(features = {}) {
  const parts = [];
  if (features.ph !== null && features.ph !== undefined) {
    parts.push(`pH ${Number(features.ph).toFixed(2)}`);
  }
  if (features.Turbidity !== null && features.Turbidity !== undefined) {
    parts.push(`Turb ${Number(features.Turbidity).toFixed(2)}`);
  }
  if (features.Hardness !== null && features.Hardness !== undefined) {
    parts.push(`Hard ${Math.round(Number(features.Hardness))}`);
  }
  return parts.length > 0 ? parts.join(' · ') : 'Partial / imputed readings';
}

function VerdictPill({ prediction }) {
  if (!prediction || typeof prediction !== 'object') return <span>—</span>;
  const isPotable =
    prediction.predicted_class === 1 || prediction.predicted_label === 'Potable';
  const isNonPotable =
    prediction.predicted_class === 0 || prediction.predicted_label === 'Non-potable';
  if (!isPotable && !isNonPotable) {
    return <span>Unavailable</span>;
  }
  return (
    <span
      className={`history-pill ${
        isPotable ? 'history-pill--potable' : 'history-pill--nonpotable'
      }`}
    >
      {isPotable ? 'Potable' : 'Non-potable'}
    </span>
  );
}

function HistoryLoadingSkeleton() {
  return (
    <div aria-busy="true" aria-label="Loading prediction history">
      {/* Desktop Table Skeleton */}
      <div className="history-table-wrap">
        <table className="history-table">
          <thead>
            <tr>
              <th scope="col">ID</th>
              <th scope="col">Date &amp; Time</th>
              <th scope="col">Key Readings</th>
              <th scope="col">SVM</th>
              <th scope="col">Random Forest</th>
              <th scope="col">Logistic Reg.</th>
              <th scope="col">Detail</th>
            </tr>
          </thead>
          <tbody>
            {Array.from({ length: PAGE_SIZE }).map((_, idx) => (
              <tr key={idx}>
                <td><Skeleton width="34px" height="14px" /></td>
                <td><Skeleton width="136px" height="14px" /></td>
                <td><Skeleton width="184px" height="14px" /></td>
                <td><Skeleton width="82px" height="24px" pill /></td>
                <td><Skeleton width="82px" height="24px" pill /></td>
                <td><Skeleton width="82px" height="24px" pill /></td>
                <td><Skeleton width="84px" height="30px" pill /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Dedicated Mobile Cards Skeleton */}
      <div className="history-mobile-cards" aria-hidden="true">
        {Array.from({ length: 4 }).map((_, idx) => (
          <div key={idx} className="history-mobile-card">
            <div className="history-mobile-card-top">
              <Skeleton width="78px" height="15px" />
              <Skeleton width="118px" height="13px" />
            </div>
            <Skeleton width="74%" height="13px" />
            <div className="history-mobile-verdicts">
              {[0, 1, 2].map((m) => (
                <div key={m} className="history-mobile-verdict-cell">
                  <Skeleton width="28px" height="10px" />
                  <Skeleton width="68px" height="22px" pill />
                </div>
              ))}
            </div>
            <Skeleton width="100%" height="44px" pill />
          </div>
        ))}
      </div>

      {/* Pagination Skeleton */}
      <div className="history-pagination">
        <Skeleton width="220px" height="14px" />
        <div className="history-page-controls">
          <Skeleton width="96px" height="38px" pill />
          <Skeleton width="84px" height="38px" pill />
        </div>
      </div>
    </div>
  );
}

export default function PredictionHistory({ refreshKey = 0 }) {
  const [records, setRecords] = useState([]);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const [detailOpen, setDetailOpen] = useState(false);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState('');
  const [selectedRecord, setSelectedRecord] = useState(null);

  const loadHistory = useCallback(async (targetOffset) => {
    setLoading(true);
    setError('');
    try {
      const data = await fetchPredictionHistory({
        limit: PAGE_SIZE,
        offset: targetOffset,
      });
      setRecords(Array.isArray(data?.history) ? data.history : []);
      setTotal(typeof data?.total === 'number' ? data.total : 0);
    } catch (err) {
      setError(
        err?.message || 'Unable to load prediction history from the API.'
      );
      setRecords([]);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (refreshKey > 0) {
      setOffset(0);
      loadHistory(0);
    }
  }, [refreshKey, loadHistory]);

  useEffect(() => {
    loadHistory(offset);
  }, [offset, loadHistory]);

  const handleInspect = async (recordId, event) => {
    if (event) {
      if (event.currentTarget && typeof event.currentTarget.focus === 'function') {
        event.currentTarget.focus({ preventScroll: true });
      }
      triggerWaterRipple(event);
    }
    setDetailOpen(true);
    setDetailLoading(true);
    setDetailError('');
    setSelectedRecord(null);

    try {
      const fullRecord = await fetchHistoryDetail(recordId);
      setSelectedRecord(fullRecord);
    } catch (err) {
      setDetailError(err?.message || 'Failed to retrieve assessment details.');
    } finally {
      setDetailLoading(false);
    }
  };

  const handleCloseDetail = useCallback(() => {
    setDetailOpen(false);
  }, []);

  const hasPrev = offset > 0;
  const hasNext = offset + PAGE_SIZE < total;
  const rangeStart = total === 0 ? 0 : offset + 1;
  const rangeEnd = Math.min(offset + records.length, total);

  return (
    <div>
      <div className="history-header" style={{ marginBottom: '24px' }}>
        <div className="history-meta-bar">
          <span className="history-count-tag">
            {loading ? (
              <Skeleton width="92px" height="12px" inline />
            ) : (
              `${total} stored record${total === 1 ? '' : 's'}`
            )}
          </span>
          <button
            type="button"
            className="btn-editorial-secondary"
            onClick={(e) => {
              triggerWaterRipple(e);
              loadHistory(offset);
            }}
            disabled={loading}
          >
            Refresh archive
          </button>
        </div>
      </div>

      <div className="history-surface">
        {loading ? (
          <HistoryLoadingSkeleton />
        ) : error ? (
          <div className="history-state-box" role="alert">
            <p className="history-state-title">History archive unavailable</p>
            <p className="history-state-copy">{error}</p>
            <button
              type="button"
              className="btn-editorial-secondary"
              onClick={() => loadHistory(offset)}
            >
              Retry connection
            </button>
          </div>
        ) : records.length === 0 ? (
          <div className="history-state-box">
            <p className="history-state-title">No assessments recorded yet</p>
            <p className="history-state-copy">
              No saved water assessments exist yet. Submit a sample on the
              Assessment page to store your first multi-model evaluation.
            </p>
          </div>
        ) : (
          <>
            {/* Desktop Table Presentation */}
            <div className="history-table-wrap">
              <table className="history-table">
                <thead>
                  <tr>
                    <th scope="col">ID</th>
                    <th scope="col">Date &amp; Time</th>
                    <th scope="col">Key Readings</th>
                    <th scope="col">SVM</th>
                    <th scope="col">Random Forest</th>
                    <th scope="col">Logistic Reg.</th>
                    <th scope="col">Detail</th>
                  </tr>
                </thead>
                <tbody>
                  {records.map((rec) => (
                    <tr key={rec.id}>
                      <td className="history-id-cell">#{rec.id}</td>
                      <td className="history-time-cell">
                        {formatShortDate(rec.created_at)}
                      </td>
                      <td className="history-readings-cell">
                        {summarizeReadings(rec.features)}
                      </td>
                      <td>
                        <VerdictPill prediction={rec.predictions?.svm} />
                      </td>
                      <td>
                        <VerdictPill prediction={rec.predictions?.random_forest} />
                      </td>
                      <td>
                        <VerdictPill
                          prediction={rec.predictions?.logistic_regression}
                        />
                      </td>
                      <td>
                        <button
                          type="button"
                          className="history-inspect-btn"
                          onClick={(e) => handleInspect(rec.id, e)}
                        >
                          Inspect →
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Dedicated Mobile Touch-Friendly Card Presentation */}
            <div className="history-mobile-cards" aria-label="Prediction history records">
              {records.map((rec) => (
                <article key={rec.id} className="history-mobile-card">
                  <div className="history-mobile-card-top">
                    <span className="history-id-cell">Record #{rec.id}</span>
                    <span className="history-time-cell">
                      {formatShortDate(rec.created_at)}
                    </span>
                  </div>

                  <p className="history-mobile-readings">
                    {summarizeReadings(rec.features)}
                  </p>

                  <div className="history-mobile-verdicts">
                    <div className="history-mobile-verdict-cell">
                      <span className="history-mobile-model-tag">SVM</span>
                      <VerdictPill prediction={rec.predictions?.svm} />
                    </div>
                    <div className="history-mobile-verdict-cell">
                      <span className="history-mobile-model-tag">RF</span>
                      <VerdictPill prediction={rec.predictions?.random_forest} />
                    </div>
                    <div className="history-mobile-verdict-cell">
                      <span className="history-mobile-model-tag">LR</span>
                      <VerdictPill
                        prediction={rec.predictions?.logistic_regression}
                      />
                    </div>
                  </div>

                  <button
                    type="button"
                    className="history-inspect-btn"
                    onClick={(e) => handleInspect(rec.id, e)}
                  >
                    Inspect details →
                  </button>
                </article>
              ))}
            </div>

            <div className="history-pagination">
              <span className="history-page-info">
                Showing {rangeStart}–{rangeEnd} of {total} records (limit={PAGE_SIZE},
                offset={offset})
              </span>

              <div className="history-page-controls">
                <button
                  type="button"
                  className="btn-editorial-secondary"
                  disabled={!hasPrev || loading}
                  onClick={() => setOffset(Math.max(0, offset - PAGE_SIZE))}
                >
                  ← Previous
                </button>
                <button
                  type="button"
                  className="btn-editorial-secondary"
                  disabled={!hasNext || loading}
                  onClick={() => setOffset(offset + PAGE_SIZE)}
                >
                  Next →
                </button>
              </div>
            </div>
          </>
        )}
      </div>

      <HistoryDetailModal
        isOpen={detailOpen}
        isLoading={detailLoading}
        error={detailError}
        record={selectedRecord}
        onClose={handleCloseDetail}
      />
    </div>
  );
}
