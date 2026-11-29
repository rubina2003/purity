import React from 'react';
import { Link } from 'react-router-dom';
import ModelInformation from '../components/ModelInformation/ModelInformation';
import WaterReveal from '../components/WaterReveal/WaterReveal';
import { triggerWaterRipple } from '../utils/waterRipple';
import './PageLayout.css';

const SCORE_SEMANTICS_ROWS = [
  {
    model: 'Logistic Regression (LR-2)',
    apiField: 'estimated_probability_class_1',
    meaning: 'Estimated sigmoid probability σ(wᵀx + b) ∈ (0, 1). Linear baseline model.',
    rule: 'Class 1 if p ≥ 0.50',
  },
  {
    model: 'Support Vector Machine (SVM-3)',
    apiField: 'decision_score',
    meaning: 'Raw signed kernel decision score (margin) f(x). Neither a probability nor a geometric distance.',
    rule: 'Class 1 if f(x) ≥ 0',
  },
  {
    model: 'Random Forest (RF-Base)',
    apiField: 'class_1_vote_proportion',
    meaning: 'Uncalibrated fraction of 100 decision trees voting Class 1. Not a calibrated probability.',
    rule: 'Class 1 if vote ≥ 0.50',
  },
];

export default function ModelsPage({
  liveModelInfo,
  modelsError = '',
  isLoadingModels = false,
}) {
  return (
    <div className="page-shell">
      <div className="container">
        <header className="page-hero-band">
          <span className="mono-label page-eyebrow">Classifiers &amp; Evaluation</span>
          <h1 className="page-title">
            Three independent models,{' '}
            <span className="serif-italic" style={{ color: 'var(--accent-blue)' }}>
              honestly benchmarked.
            </span>
          </h1>
          <p className="page-lead">
            Compare final held-out test performance (N = 656) across Logistic
            Regression (linear baseline), Support Vector Machine (RBF kernel), and
            Random Forest (100 Gini decision trees). Each model reports its native
            mathematical output independently.
          </p>
        </header>
      </div>

      <ModelInformation
        liveModelInfo={liveModelInfo}
        modelsError={modelsError}
        isLoadingModels={isLoadingModels}
        embeddedInPage
      />

      <div className="container models-semantics-wrap">
        <WaterReveal as="section" className="editorial-block" aria-labelledby="score-distinction-heading">
          <div className="editorial-two-col">
            <span className="mono-label editorial-block-label">Score Semantics</span>
            <div>
              <h2 id="score-distinction-heading" className="editorial-block-title">
                Why the three continuous outputs are not equivalent probabilities
              </h2>

              <div className="editorial-table-wrap editorial-desktop-table">
                <div className="editorial-table-scroll">
                  <table className="editorial-table">
                    <thead>
                      <tr>
                        <th scope="col">Model</th>
                        <th scope="col">API Field</th>
                        <th scope="col">Mathematical Meaning</th>
                        <th scope="col">Decision Rule</th>
                      </tr>
                    </thead>
                    <tbody>
                      {SCORE_SEMANTICS_ROWS.map((row) => (
                        <tr key={row.apiField}>
                          <td><strong>{row.model}</strong></td>
                          <td><code>{row.apiField}</code></td>
                          <td>{row.meaning}</td>
                          <td>{row.rule}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="editorial-mobile-cards" aria-label="Model score semantics">
                {SCORE_SEMANTICS_ROWS.map((row) => (
                  <article key={row.apiField} className="editorial-mobile-card">
                    <div className="editorial-mobile-card-top">
                      <h3 className="editorial-mobile-card-title">{row.model}</h3>
                    </div>
                    <div className="editorial-mobile-meta-grid editorial-mobile-meta-grid--single">
                      <div>
                        <span className="editorial-mobile-meta-label">API Field</span>
                        <span className="editorial-mobile-meta-val">{row.apiField}</span>
                      </div>
                      <div>
                        <span className="editorial-mobile-meta-label">Decision Rule</span>
                        <span className="editorial-mobile-meta-val editorial-mobile-meta-val--ink">
                          {row.rule}
                        </span>
                      </div>
                    </div>
                    <p className="editorial-mobile-card-body">{row.meaning}</p>
                  </article>
                ))}
              </div>

              <div className="editorial-action-row">
                <Link
                  to="/assessment"
                  className="btn-editorial-primary"
                  onClick={triggerWaterRipple}
                >
                  <span>Evaluate a live sample</span>
                  <span aria-hidden="true">→</span>
                </Link>
                <Link
                  to="/standards"
                  className="btn-editorial-secondary"
                  onClick={triggerWaterRipple}
                >
                  <span>View NDWQS &amp; WHO standards</span>
                </Link>
              </div>
            </div>
          </div>
        </WaterReveal>
      </div>
    </div>
  );
}
