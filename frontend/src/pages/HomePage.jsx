import React from 'react';
import { Link } from 'react-router-dom';
import Hero from '../components/Hero/Hero';
import Bento from '../components/Bento/Bento';
import './HomePage.css';

export default function HomePage({ reducedMotion, isMobile }) {
  return (
    <>
      <Hero reducedMotion={reducedMotion} isMobile={isMobile} />

      {/* Concise Method Preview */}
      <section className="home-preview-band" aria-labelledby="home-method-heading">
        <div className="container home-preview-grid">
          <div className="mono-label home-preview-label">01 — Method</div>
          <div>
            <h2 id="home-method-heading" className="home-preview-heading">
              Nine readings. Three models.{' '}
              <span className="serif-italic" style={{ color: 'var(--accent-blue)' }}>
                One clear verdict.
              </span>
            </h2>
            <p className="home-preview-copy">
              Built manually from scratch in Python and NumPy without scikit-learn,
              Purity trains Logistic Regression, Support Vector Machine, and Random
              Forest on 2,620 outer training records from the Kaggle Water Potability
              Dataset and evaluates them independently on 656 held-out test samples.
            </p>
            <Link to="/method" className="home-preview-link">
              <span>Explore the complete methodology</span>
              <span aria-hidden="true">→</span>
            </Link>
          </div>
        </div>
      </section>

      {/* Compact System & Models Bento Preview */}
      <Bento />

      {/* Concise Standards Reference Preview */}
      <section className="home-preview-band" aria-labelledby="home-standards-heading">
        <div className="container home-preview-grid">
          <div className="mono-label home-preview-label">03 — Standards</div>
          <div>
            <h2 id="home-standards-heading" className="home-preview-heading">
              Empirical screening beside{' '}
              <span className="serif-italic" style={{ color: 'var(--accent-blue)' }}>
                NDWQS &amp; WHO.
              </span>
            </h2>
            <p className="home-preview-copy">
              Machine-learning potability predictions are kept conceptually distinct
              from regulatory water-quality guidelines published under Nepal&rsquo;s
              National Drinking Water Quality Standards (2079) and the WHO 4th Edition.
            </p>

            <div className="home-standards-strip">
              <div className="home-standard-mini">
                <span className="home-standard-mini-val">6.5 – 8.5</span>
                <span className="home-standard-mini-name">pH Range</span>
                <span className="home-standard-mini-note">NDWQS 2079 &amp; WHO</span>
              </div>
              <div className="home-standard-mini">
                <span className="home-standard-mini-val">5 NTU</span>
                <span className="home-standard-mini-name">Turbidity Ceiling</span>
                <span className="home-standard-mini-note">NDWQS 2079 &amp; WHO</span>
              </div>
              <div className="home-standard-mini">
                <span className="home-standard-mini-val">250 mg/L</span>
                <span className="home-standard-mini-name">Sulfate Reference</span>
                <span className="home-standard-mini-note">NDWQS 2079 &amp; WHO</span>
              </div>
            </div>

            <Link to="/standards" className="home-preview-link">
              <span>View verified standards reference</span>
              <span aria-hidden="true">→</span>
            </Link>
          </div>
        </div>
      </section>

      {/* Assessment & History Entry Band */}
      <section className="home-cta-section" aria-labelledby="home-cta-heading">
        <div className="container">
          <div className="home-cta-card">
            <div>
              <span className="mono-label" style={{ color: 'var(--accent-blue)' }}>
                04 — Live Inference
              </span>
              <h2 id="home-cta-heading" className="home-cta-title">
                Ready to screen a water{' '}
                <span className="serif-italic" style={{ color: 'var(--accent-blue)' }}>
                  sample?
                </span>
              </h2>
              <p className="home-cta-sub">
                Submit up to nine physicochemical readings directly to the Flask API
                to obtain independent verdicts from all three classifiers and persist
                the record to MySQL.
              </p>
            </div>

            <div className="home-cta-actions">
              <Link to="/assessment" className="btn-editorial-primary">
                <span>Test a sample</span>
                <span aria-hidden="true">→</span>
              </Link>
              <Link to="/history" className="btn-editorial-secondary">
                <span>Prediction history</span>
              </Link>
            </div>
          </div>
        </div>
      </section>
    </>
  );
}
