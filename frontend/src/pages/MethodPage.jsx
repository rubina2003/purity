import React from 'react';
import { Link } from 'react-router-dom';
import { CANONICAL_PARAMETERS } from '../config/waterData';
import WaterReveal from '../components/WaterReveal/WaterReveal';
import { triggerWaterRipple } from '../utils/waterRipple';
import './PageLayout.css';

const MISSING_STATS = [
  { feature: 'ph', missing: '491 (14.99%)', trainMean: '7.09502', std: '1.44584' },
  { feature: 'Sulfate', missing: '781 (23.84%)', trainMean: '333.81904', std: '36.24275' },
  { feature: 'Trihalomethanes', missing: '162 (4.95%)', trainMean: '66.66890', std: '15.58469' },
];

export default function MethodPage() {
  return (
    <div className="page-shell">
      <div className="container">
        <header className="page-hero-band">
          <span className="mono-label page-eyebrow">Methodology</span>
          <h1 className="page-title">
            Zero-leakage preprocessing and{' '}
            <span className="serif-italic" style={{ color: 'var(--accent-blue)' }}>
              transparent
            </span>{' '}
            classification.
          </h1>
          <p className="page-lead">
            Every step of Purity&rsquo;s analytical pipeline—stratified splitting,
            missing-value imputation, standardization, model training, and JSON
            artifact serialization—was engineered directly in Python and NumPy for
            full transparency and reproducibility.
          </p>
        </header>

        {/* Dataset & Target */}
        <WaterReveal as="section" className="editorial-block" aria-labelledby="method-dataset-heading">
          <div className="editorial-two-col">
            <span className="mono-label editorial-block-label">01 — Dataset</span>
            <div>
              <h2 id="method-dataset-heading" className="editorial-block-title">
                Water Potability Benchmark Data
              </h2>
              <p className="editorial-prose">
                Training and testing use the Kaggle Water Potability Dataset
                (<strong>3,276</strong> samples), capturing nine continuous
                physicochemical indicators alongside a binary{' '}
                <code>Potability</code> target (<code>0</code> = Non-potable,{' '}
                <code>1</code> = Potable).
              </p>

              <div className="editorial-stat-grid">
                <div className="editorial-stat-card">
                  <span className="editorial-stat-num">3,276</span>
                  <span className="editorial-stat-desc">Total dataset records</span>
                </div>
                <div className="editorial-stat-card">
                  <span className="editorial-stat-num">09</span>
                  <span className="editorial-stat-desc">Canonical input features</span>
                </div>
                <div className="editorial-stat-card">
                  <span className="editorial-stat-num">60.99%</span>
                  <span className="editorial-stat-desc">Class 0 — Non-potable (1,998)</span>
                </div>
                <div className="editorial-stat-card">
                  <span className="editorial-stat-num">39.01%</span>
                  <span className="editorial-stat-desc">Class 1 — Potable (1,278)</span>
                </div>
              </div>

              <div className="editorial-table-wrap editorial-desktop-table">
                <div className="editorial-table-scroll">
                  <table className="editorial-table">
                    <thead>
                      <tr>
                        <th scope="col">#</th>
                        <th scope="col">API Key</th>
                        <th scope="col">Parameter</th>
                        <th scope="col">Observed Range</th>
                        <th scope="col">Training Mean</th>
                      </tr>
                    </thead>
                    <tbody>
                      {CANONICAL_PARAMETERS.map((p, idx) => (
                        <tr key={p.key}>
                          <td style={{ fontFamily: 'var(--font-mono)' }}>0{idx + 1}</td>
                          <td><code>{p.key}</code></td>
                          <td>{p.label} ({p.unit})</td>
                          <td style={{ fontFamily: 'var(--font-mono)', fontSize: '0.82rem' }}>
                            {p.datasetRange}
                          </td>
                          <td style={{ fontFamily: 'var(--font-mono)', fontSize: '0.82rem' }}>
                            {p.trainingMean.toFixed(4)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="editorial-mobile-cards" aria-label="Canonical input parameters">
                {CANONICAL_PARAMETERS.map((p, idx) => (
                  <article key={p.key} className="editorial-mobile-card">
                    <div className="editorial-mobile-card-top">
                      <h3 className="editorial-mobile-card-title">
                        0{idx + 1} · {p.label} ({p.unit})
                      </h3>
                      <span className="editorial-mobile-card-tag">{p.key}</span>
                    </div>
                    <div className="editorial-mobile-meta-grid">
                      <div>
                        <span className="editorial-mobile-meta-label">Observed Range</span>
                        <span className="editorial-mobile-meta-val">{p.datasetRange}</span>
                      </div>
                      <div>
                        <span className="editorial-mobile-meta-label">Training Mean</span>
                        <span className="editorial-mobile-meta-val">
                          {p.trainingMean.toFixed(4)}
                        </span>
                      </div>
                    </div>
                  </article>
                ))}
              </div>
            </div>
          </div>
        </WaterReveal>

        {/* Preprocessing */}
        <WaterReveal as="section" className="editorial-block" aria-labelledby="method-prep-heading">
          <div className="editorial-two-col">
            <span className="mono-label editorial-block-label">02 — Preprocessing</span>
            <div>
              <h2 id="method-prep-heading" className="editorial-block-title">
                Missing-Value Imputation &amp; Standardization
              </h2>
              <p className="editorial-prose">
                Because 38.6% of records have at least one unmeasured value across{' '}
                <code>ph</code>, <code>Sulfate</code>, or <code>Trihalomethanes</code>,
                Purity fits a mean imputer and z-score scaler strictly on the 2,620
                training records and locks those parameters for all subsequent
                evaluations. Incoming samples with blank fields reuse those frozen
                training means without data leakage.
              </p>

              <div className="editorial-table-wrap editorial-desktop-table">
                <div className="editorial-table-scroll">
                  <table className="editorial-table">
                    <thead>
                      <tr>
                        <th scope="col">Feature with Missing Values</th>
                        <th scope="col">Missing in Dataset</th>
                        <th scope="col">Frozen Training Mean</th>
                        <th scope="col">Frozen Std Dev</th>
                      </tr>
                    </thead>
                    <tbody>
                      {MISSING_STATS.map((row) => (
                        <tr key={row.feature}>
                          <td><code>{row.feature}</code></td>
                          <td>{row.missing}</td>
                          <td style={{ fontFamily: 'var(--font-mono)' }}>{row.trainMean}</td>
                          <td style={{ fontFamily: 'var(--font-mono)' }}>{row.std}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="editorial-mobile-cards" aria-label="Missing value statistics">
                {MISSING_STATS.map((row) => (
                  <article key={row.feature} className="editorial-mobile-card">
                    <div className="editorial-mobile-card-top">
                      <h3 className="editorial-mobile-card-title">
                        <code>{row.feature}</code>
                      </h3>
                      <span className="editorial-mobile-card-tag">{row.missing}</span>
                    </div>
                    <div className="editorial-mobile-meta-grid">
                      <div>
                        <span className="editorial-mobile-meta-label">Frozen Mean</span>
                        <span className="editorial-mobile-meta-val">{row.trainMean}</span>
                      </div>
                      <div>
                        <span className="editorial-mobile-meta-label">Frozen Std Dev</span>
                        <span className="editorial-mobile-meta-val">{row.std}</span>
                      </div>
                    </div>
                  </article>
                ))}
              </div>
            </div>
          </div>
        </WaterReveal>

        {/* Partitioning & Workflow */}
        <WaterReveal as="section" className="editorial-block" aria-labelledby="method-workflow-heading">
          <div className="editorial-two-col">
            <span className="mono-label editorial-block-label">03 — Workflow</span>
            <div>
              <h2 id="method-workflow-heading" className="editorial-block-title">
                Stratified Evaluation &amp; Live Screening Flow
              </h2>
              <p className="editorial-prose">
                A deterministic stratified 80:20 split separates{' '}
                <strong>2,620</strong> training records from <strong>656</strong>{' '}
                held-out test records (400 Class 0, 256 Class 1). Hyperparameters were
                tuned exclusively within a nested validation split (2,096 train / 524
                validation), keeping the 656 test records strictly isolated until final
                evaluation.
              </p>

              <div className="editorial-steps-list">
                <article className="editorial-step-item">
                  <span className="mono-label" style={{ color: 'var(--accent-blue)' }}>
                    Step 01
                  </span>
                  <h3 className="editorial-step-title">Schema Validation</h3>
                  <p className="editorial-step-body">
                    Client and API checks verify all nine parameter keys, rejecting
                    booleans and non-finite inputs while allowing optional{' '}
                    <code>null</code> entries for unmeasured readings.
                  </p>
                </article>

                <article className="editorial-step-item">
                  <span className="mono-label" style={{ color: 'var(--accent-blue)' }}>
                    Step 02
                  </span>
                  <h3 className="editorial-step-title">Frozen Preprocessing</h3>
                  <p className="editorial-step-body">
                    Unmeasured values are filled with training-derived means and
                    scaled using frozen training variance prior to scoring.
                  </p>
                </article>

                <article className="editorial-step-item">
                  <span className="mono-label" style={{ color: 'var(--accent-blue)' }}>
                    Step 03
                  </span>
                  <h3 className="editorial-step-title">Parallel 3-Model Scoring</h3>
                  <p className="editorial-step-body">
                    In-memory instances of SVM-3, RF-Base, and LR-2 evaluate the
                    sample independently and return their native scores and binary
                    verdicts.
                  </p>
                </article>

                <article className="editorial-step-item">
                  <span className="mono-label" style={{ color: 'var(--accent-blue)' }}>
                    Step 04
                  </span>
                  <h3 className="editorial-step-title">Resilient History Storage</h3>
                  <p className="editorial-step-body">
                    Raw inputs (preserving <code>null</code> where unmeasured) and all
                    three model results are stored in MySQL, degrading gracefully with{' '}
                    <code>history_saved: false</code> if storage is unavailable.
                  </p>
                </article>
              </div>

              <div className="editorial-action-row">
                <Link
                  to="/models"
                  className="btn-editorial-primary"
                  onClick={triggerWaterRipple}
                >
                  <span>Inspect the three models</span>
                  <span aria-hidden="true">→</span>
                </Link>
                <Link
                  to="/assessment"
                  className="btn-editorial-secondary"
                  onClick={triggerWaterRipple}
                >
                  <span>Test a sample now</span>
                </Link>
              </div>
            </div>
          </div>
        </WaterReveal>
      </div>
    </div>
  );
}
