import React from 'react';
import { Link } from 'react-router-dom';
import { API_BASE_URL } from '../../services/api';
import Skeleton from '../Skeleton/Skeleton';
import './Footer.css';

export default function Footer({
  healthStatus,
  healthError,
  isCheckingHealth = false,
}) {
  const apiOnline = Boolean(healthStatus) && !healthError;
  const modelsLoaded = Boolean(healthStatus?.model_service?.initialized);
  const dbConnected = Boolean(healthStatus?.database?.connected);

  return (
    <footer className="footer-shell dark-surface" aria-label="Site footer">
      <div className="container">
        <div className="footer-top-grid">
          <div>
            <span className="mono-label footer-kicker">Purity</span>
            <h2 className="footer-about-title">
              Transparent water-quality screening built for{' '}
              <span className="serif-italic">clarity.</span>
            </h2>
            <p className="footer-about-copy">
              Evaluate nine physicochemical water parameters across three
              independent classifiers—Logistic Regression, Support Vector Machine,
              and Random Forest—paired with MySQL assessment archiving and NDWQS /
              WHO reference guidance.
            </p>
          </div>

          <div className="footer-health-card" aria-label="Live backend service status">
            <span className="mono-label" style={{ color: 'var(--sky)' }}>
              Service Status
            </span>

            <div className="footer-health-row">
              <span className="footer-health-key">Prediction API ({API_BASE_URL})</span>
              <span className="footer-health-status">
                {isCheckingHealth ? (
                  <Skeleton variant="dark" width="84px" height="14px" inline />
                ) : (
                  <>
                    <span
                      className={`status-dot ${apiOnline ? 'status-dot--ok' : 'status-dot--down'}`}
                      aria-hidden="true"
                    />
                    <span>{apiOnline ? 'Operational' : 'Unreachable'}</span>
                  </>
                )}
              </span>
            </div>

            <div className="footer-health-row">
              <span className="footer-health-key">Model Service (LR · SVM · RF)</span>
              <span className="footer-health-status">
                {isCheckingHealth ? (
                  <Skeleton variant="dark" width="76px" height="14px" inline />
                ) : (
                  <>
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
                  </>
                )}
              </span>
            </div>

            <div className="footer-health-row">
              <span className="footer-health-key">History Storage (MySQL)</span>
              <span className="footer-health-status">
                {isCheckingHealth ? (
                  <Skeleton variant="dark" width="96px" height="14px" inline />
                ) : (
                  <>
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
                  </>
                )}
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
            Purity is a computational water-quality screening tool for informational
            use. Its predictions are statistical estimates and do not replace
            certified laboratory testing or guarantee drinking-water safety.
          </p>
          <div className="footer-academic-meta">
            <div>Water Quality Classification</div>
            <div>NDWQS 2079 · WHO Reference</div>
          </div>
        </div>
      </div>

      <div className="footer-wordmark-wrap" aria-hidden="true">
        <span className="footer-wordmark">Purity</span>
      </div>
    </footer>
  );
}
