import React, { useCallback, useEffect, useState } from 'react';
import { fetchHistoryDetail, fetchPredictionHistory } from '../../services/api';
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
  if (!prediction) return <span>—</span>;
  const isPotable =
    prediction.predicted_class === 1 || prediction.predicted_label === 'Potable';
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
      setRecords(Array.isArray(data.history) ? data.history : []);
      setTotal(typeof data.total === 'number' ? data.total : 0);
    } catch (err) {
      setError(
        err?.message || 'Unable to load prediction history from the Flask API.'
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

  const handleInspect = async (recordId) => {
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

  const hasPrev = offset > 0;
  const hasNext = offset + PAGE_SIZE < total;
  const rangeStart = total === 0 ? 0 : offset + 1;
  const rangeEnd = Math.min(offset + records.length, total);

  return (
    <div>
      <div className="history-header" style={{ marginBottom: '24px' }}>
        <div className="history-meta-bar">
          <span className="history-count-tag">
            {loading ? 'Loading records…' : `${total} stored record${total === 1 ? '' : 's'}`}
          </span>
          <button
            type="button"
            className="btn-editorial-secondary"
            onClick={() => loadHistory(offset)}
            disabled={loading}
          >
            Refresh archive
          </button>
        </div>
      </div>

      <div className="history-surface">
        {loading && records.length === 0 ? (
          <div className="history-state-box" aria-busy="true">
            <p className="history-state-title">Loading assessment records…</p>
            <p className="history-state-copy">
              Querying paginated history via GET /api/history from MySQL.
            </p>
          </div>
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
              The MySQL <code>prediction_history</code> table is currently empty.
              Submit a water sample on the Assessment page to persist your first
              multi-model evaluation.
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
                          onClick={() => handleInspect(rec.id)}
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
                    onClick={() => handleInspect(rec.id)}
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
        onClose={() => setDetailOpen(false)}
      />
    </div>
  );
}
