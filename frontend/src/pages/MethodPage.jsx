import React from 'react';
import { Link } from 'react-router-dom';
import { CANONICAL_PARAMETERS } from '../config/waterData';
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
              from-scratch
            </span>{' '}
            classification.
          </h1>
          <p className="page-lead">
            Every analytical stage in Purity—stratified partitioning, missing-value
            imputation, standardization, classifier optimization, and JSON artifact
            persistence—was engineered manually in Python and NumPy without
            scikit-learn, pickle, or joblib.
          </p>
        </header>

        {/* Dataset & Target */}
        <section className="editorial-block" aria-labelledby="method-dataset-heading">
          <div className="editorial-two-col">
            <span className="mono-label editorial-block-label">01 — Dataset</span>
            <div>
              <h2 id="method-dataset-heading" className="editorial-block-title">
                Kaggle Water Potability Benchmark
              </h2>
              <p className="editorial-prose">
                Training and empirical evaluation use the approved Kaggle Water
                Potability Dataset (<code>water_potability.csv</code>), containing{' '}
                <strong>3,276</strong> water samples described by nine continuous
                physicochemical features and a single binary target column,{' '}
                <code>Potability</code>.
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

              <div className="editorial-table-wrap">
                <div className="editorial-table-scroll">
                  <table className="editorial-table">
                    <thead>
                      <tr>
                        <th scope="col">#</th>
                        <th scope="col">Canonical API Key</th>
                        <th scope="col">Parameter</th>
                        <th scope="col">Dataset Span</th>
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
            </div>
          </div>
        </section>

        {/* Preprocessing */}
        <section className="editorial-block" aria-labelledby="method-prep-heading">
          <div className="editorial-two-col">
            <span className="mono-label editorial-block-label">02 — Preprocessing</span>
            <div>
              <h2 id="method-prep-heading" className="editorial-block-title">
                Missing-Value Imputation &amp; Manual Standardization
              </h2>
              <p className="editorial-prose">
                Nearly 38.6% of records in the dataset contain at least one unmeasured
                reading across <code>ph</code>, <code>Sulfate</code>, or{' '}
                <code>Trihalomethanes</code>. Dropping incomplete rows would discard
                substantial signal; instead, Purity fits a manual mean imputer and
                manual z-score standardizer strictly on the outer training partition
                (<code>N = 2,620</code>) and freezes those moments inside{' '}
                <code>models/final/preprocessing.json</code>.
              </p>

              <div className="editorial-table-wrap">
                <div className="editorial-table-scroll">
                  <table className="editorial-table">
                    <thead>
                      <tr>
                        <th scope="col">Feature with Missing Values</th>
                        <th scope="col">Missing in Full Dataset</th>
                        <th scope="col">Frozen Training Mean</th>
                        <th scope="col">Frozen Training Std Dev</th>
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
            </div>
          </div>
        </section>

        {/* Partitioning & Workflow */}
        <section className="editorial-block" aria-labelledby="method-workflow-heading">
          <div className="editorial-two-col">
            <span className="mono-label editorial-block-label">03 — Workflow</span>
            <div>
              <h2 id="method-workflow-heading" className="editorial-block-title">
                Stratified Partitioning &amp; Live Prediction Flow
              </h2>
              <p className="editorial-prose">
                A deterministic stratified 80:20 outer split (<code>random_state = 42</code>)
                separates <strong>2,620</strong> training records from{' '}
                <strong>656</strong> held-out test records (400 Class 0, 256 Class 1).
                Hyperparameter tuning occurred strictly on a nested 80:20 split inside
                the training pool (2,096 inner train / 524 validation), leaving the 656
                outer test records untouched until final Phase 4.3 evaluation.
              </p>

              <div className="editorial-steps-list">
                <article className="editorial-step-item">
                  <span className="mono-label" style={{ color: 'var(--accent-blue)' }}>
                    Step 01
                  </span>
                  <h3 className="editorial-step-title">Canonical Schema Validation</h3>
                  <p className="editorial-step-body">
                    Client and Flask validators enforce all nine exact keys, rejecting
                    booleans and non-finite inputs while permitting optional <code>null</code>{' '}
                    entries for unmeasured parameters.
                  </p>
                </article>

                <article className="editorial-step-item">
                  <span className="mono-label" style={{ color: 'var(--accent-blue)' }}>
                    Step 02
                  </span>
                  <h3 className="editorial-step-title">Frozen Preprocessing Transform</h3>
                  <p className="editorial-step-body">
                    Missing inputs are imputed with training-derived means and standardized
                    using frozen training variance—never recomputed from incoming user inputs.
                  </p>
                </article>

                <article className="editorial-step-item">
                  <span className="mono-label" style={{ color: 'var(--accent-blue)' }}>
                    Step 03
                  </span>
                  <h3 className="editorial-step-title">Independent 3-Model Inference</h3>
                  <p className="editorial-step-body">
                    In-memory singleton instances of SVM-3, RF-Base, and LR-2 evaluate
                    the sample simultaneously and return their native continuous scores
                    and binary classifications.
                  </p>
                </article>

                <article className="editorial-step-item">
                  <span className="mono-label" style={{ color: 'var(--accent-blue)' }}>
                    Step 04
                  </span>
                  <h3 className="editorial-step-title">Resilient MySQL Archiving</h3>
                  <p className="editorial-step-body">
                    Raw inputs (preserving <code>null</code> where unmeasured) and all
                    three model outputs are persisted to <code>prediction_history</code>,
                    degrading gracefully with <code>history_saved: false</code> if MySQL is offline.
                  </p>
                </article>
              </div>

              <div className="editorial-action-row">
                <Link to="/models" className="btn-editorial-primary">
                  <span>Inspect the three models</span>
                  <span aria-hidden="true">→</span>
                </Link>
                <Link to="/assessment" className="btn-editorial-secondary">
                  <span>Test a sample now</span>
                </Link>
              </div>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
