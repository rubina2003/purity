import React from 'react';
import { Link } from 'react-router-dom';
import PredictionHistory from '../components/PredictionHistory/PredictionHistory';
import './PageLayout.css';

export default function HistoryPage({ refreshKey }) {
  return (
    <div className="page-shell">
      <div className="container">
        <header className="page-hero-band" style={{ marginBottom: '36px' }}>
          <span className="mono-label page-eyebrow">Prediction Archive</span>
          <h1 className="page-title">
            Recorded sample{' '}
            <span className="serif-italic" style={{ color: 'var(--accent-blue)' }}>
              history.
            </span>
          </h1>
          <p className="page-lead">
            Browse real assessment records persisted to MySQL via{' '}
            <code>GET /api/history</code> and inspect individual nine-parameter
            submissions alongside their stored three-model outputs.
          </p>
          <div className="editorial-action-row" style={{ marginTop: '22px' }}>
            <Link to="/assessment" className="btn-editorial-primary">
              <span>Evaluate a new sample</span>
              <span aria-hidden="true">→</span>
            </Link>
          </div>
        </header>

        <PredictionHistory refreshKey={refreshKey} />
      </div>
    </div>
  );
}
