import React from 'react';
import { Link } from 'react-router-dom';
import { API_BASE_URL } from '../../services/api';
import './Footer.css';

export default function Footer({ healthStatus, healthError }) {
  const apiOnline = Boolean(healthStatus) && !healthError;
  const modelsLoaded = Boolean(healthStatus?.model_service?.initialized);
  const dbConnected = Boolean(healthStatus?.database?.connected);

  return (
    <footer className="footer-shell dark-surface" aria-label="Site footer">
      <div className="container">
        <div className="footer-top-grid">
          <div>
            <span className="mono-label footer-kicker">Purity · Project III</span>
            <h2 className="footer-about-title">
              Transparent water-quality screening for{' '}
              <span className="serif-italic">academic research.</span>
            </h2>
            <p className="footer-about-copy">
              Developed for Tribhuvan University, BCA 8th Semester (Project III),
              combining custom Python implementations of Logistic Regression,
              Support Vector Machine, and Random Forest with a Flask REST API and
              MySQL prediction history.
            </p>
          </div>

          <div className="footer-health-card" aria-label="Live backend service status">
            <span className="mono-label" style={{ color: 'var(--sky)' }}>
              Service Status · GET /api/health
            </span>

            <div className="footer-health-row">
              <span className="footer-health-key">Flask API ({API_BASE_URL})</span>
              <span className="footer-health-status">
                <span
                  className={`status-dot ${apiOnline ? 'status-dot--ok' : 'status-dot--down'}`}
                  aria-hidden="true"
                />
                <span>{apiOnline ? 'Operational' : 'Unreachable'}</span>
              </span>
            </div>

            <div className="footer-health-row">
              <span className="footer-health-key">ML Model Bundle (LR · SVM · RF)</span>
              <span className="footer-health-status">
                <span
                  className={`status-dot ${
                    modelsLoaded
                      ? 'status-dot--ok'
                      : apiOnline
                      ? 'status-dot--down'
                      : 'status-dot--warn'
                  }`}
                  aria-hidden="true"
                />
                <span>
                  {modelsLoaded ? 'Loaded (3/3)' : apiOnline ? 'Unavailable' : 'Unknown'}
                </span>
              </span>
            </div>

            <div className="footer-health-row">
              <span className="footer-health-key">MySQL History Persistence</span>
              <span className="footer-health-status">
                <span
                  className={`status-dot ${
                    dbConnected
                      ? 'status-dot--ok'
                      : apiOnline
                      ? 'status-dot--warn'
                      : 'status-dot--down'
                  }`}
                  aria-hidden="true"
                />
                <span>
                  {dbConnected
                    ? `Connected (${healthStatus?.database?.database || 'purity_db'})`
                    : apiOnline
                    ? 'Offline (inference active)'
                    : 'Unavailable'}
                </span>
              </span>
            </div>
          </div>

          <nav aria-label="Footer navigation">
            <span className="mono-label footer-nav-heading">Pages</span>
            <ul className="footer-nav-list">
              <li>
                <Link to="/" className="footer-nav-link">
                  Home
                </Link>
              </li>
              <li>
                <Link to="/method" className="footer-nav-link">
                  Method
                </Link>
              </li>
              <li>
                <Link to="/models" className="footer-nav-link">
                  Models
                </Link>
              </li>
              <li>
                <Link to="/standards" className="footer-nav-link">
                  Standards
                </Link>
              </li>
              <li>
                <Link to="/assessment" className="footer-nav-link">
                  Test a sample
                </Link>
              </li>
              <li>
                <Link to="/history" className="footer-nav-link">
                  Prediction history
                </Link>
              </li>
              <li>
                <Link to="/about" className="footer-nav-link">
                  About
                </Link>
              </li>
            </ul>
          </nav>
        </div>

        <div className="footer-disclaimer-band">
          <p className="footer-disclaimer-text">
            Purity is a decision-support prototype developed for academic purposes. Its
            predictions do not replace certified laboratory testing or guarantee
            drinking-water safety.
          </p>
          <div className="footer-academic-meta">
            <div>Tribhuvan University · BCA 8th Semester</div>
            <div>Project III · Water Potability Classification</div>
          </div>
        </div>
      </div>

      <div className="footer-wordmark-wrap" aria-hidden="true">
        <span className="footer-wordmark">Purity</span>
      </div>
    </footer>
  );
}
