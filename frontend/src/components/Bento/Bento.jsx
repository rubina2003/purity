import React from 'react';
import { Link } from 'react-router-dom';
import { CANONICAL_PARAMETERS } from '../../config/waterData';
import './Bento.css';

export default function Bento() {
  return (
    <section className="bento-outer" aria-labelledby="bento-section-title">
      <div className="container">
        <div className="bento-panel dark-surface">
          <div className="bento-header">
            <div>
              <span className="mono-label bento-kicker">02 — System Overview</span>
              <h2 id="bento-section-title" className="bento-title">
                Independent models, canonical inputs,{' '}
                <span className="serif-italic">structured clarity.</span>
              </h2>
            </div>
            <p className="bento-subtitle">
              Three custom classifiers evaluate the same nine physicochemical
              features while keeping empirical predictions distinct from published
              water-quality guidelines.
            </p>
          </div>

          <div className="bento-grid">
            {/* Models Preview Card */}
            <article className="bento-card" aria-label="Final held-out model summary">
              <div>
                <div className="mono-label bento-card-eyebrow">
                  <span>Models</span>
                  <span>Held-Out Test · N = 656</span>
                </div>
                <h3 className="bento-card-heading">
                  Three classifiers evaluated on the isolated test partition.
                </h3>

                <div className="bento-model-list">
                  <div className="bento-model-row">
                    <div>
                      <span className="bento-model-name">SVM</span>
                      <span className="bento-model-sub">Candidate SVM-3 · RBF kernel via SMO</span>
                    </div>
                    <span className="bento-model-metric">Accuracy: 68.14%</span>
                  </div>

                  <div className="bento-model-row">
                    <div>
                      <span className="bento-model-name">Random Forest</span>
                      <span className="bento-model-sub">Candidate RF-Base · 100 Gini trees</span>
                    </div>
                    <span className="bento-model-metric">Macro F1: 0.6196</span>
                  </div>

                  <div className="bento-model-row">
                    <div>
                      <span className="bento-model-name">Logistic Regression</span>
                      <span className="bento-model-sub">Candidate LR-2 · Linear baseline</span>
                    </div>
                    <span className="bento-model-metric">Baseline model</span>
                  </div>
                </div>
              </div>

              <div className="bento-footnote">
                <Link to="/models" className="hero-secondary-link">
                  <span>View full model evaluation</span>
                  <span aria-hidden="true">→</span>
                </Link>
              </div>
            </article>

            {/* Illustrative Output Card */}
            <article className="bento-card bento-card--output" aria-label="Illustrative output card">
              <div>
                <span className="bento-illustrative-badge">
                  ILLUSTRATIVE SAMPLE — NOT A LIVE ASSESSMENT
                </span>

                <h3 className="bento-output-title">
                  A report you can read{' '}
                  <span className="serif-italic">at a glance.</span>
                </h3>

                <div className="bento-output-sheet">
                  <div className="bento-output-row">
                    <div>
                      <span className="bento-output-param">pH</span>
                      <span className="bento-output-limit">Reference limit: 6.5–8.5</span>
                    </div>
                    <span className="bento-output-reading">7.2</span>
                  </div>

                  <div className="bento-output-row">
                    <div>
                      <span className="bento-output-param">Turbidity</span>
                      <span className="bento-output-limit">Reference limit: 5 NTU</span>
                    </div>
                    <span className="bento-output-reading">3.1 NTU</span>
                  </div>

                  <div className="bento-verdict-row">
                    <span className="mono-label" style={{ color: 'var(--text-on-dark)' }}>
                      Verdict
                    </span>
                    <span className="bento-verdict-pill">
                      <span className="bento-verdict-dot" aria-hidden="true" />
                      <span>Likely potable</span>
                    </span>
                  </div>
                </div>
              </div>

              <p className="bento-footnote">
                Design preview only — never recorded in prediction history. Run a
                real assessment via the Test a sample page.
              </p>
            </article>

            {/* Standards / Parameters Preview Card */}
            <article className="bento-card" aria-label="Nine physicochemical parameters">
              <div>
                <div className="mono-label bento-card-eyebrow">
                  <span>Input Schema</span>
                  <span>9 Canonical Features</span>
                </div>

                <div className="bento-chip-cloud" role="list">
                  {CANONICAL_PARAMETERS.map((param, index) => (
                    <span key={param.key} className="bento-chip" role="listitem">
                      <span className="bento-chip-idx">0{index + 1}</span>
                      <span>{param.label}</span>
                    </span>
                  ))}
                </div>
              </div>

              <div className="bento-footnote">
                <Link to="/standards" className="hero-secondary-link">
                  <span>Inspect NDWQS &amp; WHO reference values</span>
                  <span aria-hidden="true">→</span>
                </Link>
              </div>
            </article>
          </div>
        </div>
      </div>
    </section>
  );
}
