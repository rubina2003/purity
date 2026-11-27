import React from 'react';
import { Link } from 'react-router-dom';
import './PageLayout.css';

export default function NotFoundPage() {
  return (
    <div className="page-shell">
      <div className="container">
        <header className="page-hero-band" style={{ borderBottom: 'none' }}>
          <span className="mono-label page-eyebrow">404 — Route Not Found</span>
          <h1 className="page-title">
            This page does not{' '}
            <span className="serif-italic" style={{ color: 'var(--accent-blue)' }}>
              exist.
            </span>
          </h1>
          <p className="page-lead">
            The URL you requested is not part of the Purity application. Return to
            the landing page or open the live water-quality assessment tool.
          </p>
          <div className="editorial-action-row">
            <Link to="/" className="btn-editorial-primary">
              <span>Return home</span>
              <span aria-hidden="true">→</span>
            </Link>
            <Link to="/assessment" className="btn-editorial-secondary">
              <span>Test a sample</span>
            </Link>
          </div>
        </header>
      </div>
    </div>
  );
}
