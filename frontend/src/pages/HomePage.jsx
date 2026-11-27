import React from 'react';
import { Link } from 'react-router-dom';
import Hero from '../components/Hero/Hero';
import Bento from '../components/Bento/Bento';
import WaterReveal from '../components/WaterReveal/WaterReveal';
import { triggerWaterRipple } from '../utils/waterRipple';
import './HomePage.css';

export default function HomePage({ reducedMotion, isMobile }) {
  return (
    <>
      <Hero reducedMotion={reducedMotion} isMobile={isMobile} />

      {/* Concise Method Preview */}
      <section className="home-preview-band" aria-labelledby="home-method-heading">
        <WaterReveal className="container home-preview-grid">
          <div className="mono-label home-preview-label">01 — Method</div>
          <div>
            <h2 id="home-method-heading" className="home-preview-heading">
              Nine readings. Three models.{' '}
              <span className="serif-italic" style={{ color: 'var(--accent-blue)' }}>
                One clear verdict.
              </span>
            </h2>
            <p className="home-preview-copy">
              Purity screens drinking-water chemistry across nine standard
              physicochemical inputs using three custom classifiers—Logistic
              Regression, Support Vector Machine, and Random Forest—trained on
              2,620 samples and tested independently on 656 held-out records.
            </p>
            <Link to="/method" className="home-preview-link">
              <span>Explore the complete methodology</span>
              <span aria-hidden="true">→</span>
            </Link>
          </div>
        </WaterReveal>
      </section>

      {/* Compact System & Models Bento Preview */}
      <WaterReveal>
        <Bento />
      </WaterReveal>

      {/* Concise Standards Reference Preview */}
      <section className="home-preview-band" aria-labelledby="home-standards-heading">
        <WaterReveal className="container home-preview-grid">
          <div className="mono-label home-preview-label">03 — Standards</div>
          <div>
            <h2 id="home-standards-heading" className="home-preview-heading">
              Empirical screening beside{' '}
              <span className="serif-italic" style={{ color: 'var(--accent-blue)' }}>
                NDWQS &amp; WHO.
              </span>
            </h2>
            <p className="home-preview-copy">
              Machine-learning potability estimates remain clearly separated from
              published water-quality limits under Nepal&rsquo;s National Drinking
              Water Quality Standards (2079) and the WHO Guidelines (4th Edition).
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
        </WaterReveal>
      </section>

      {/* Assessment & History Entry Band */}
      <section className="home-cta-section" aria-labelledby="home-cta-heading">
        <WaterReveal className="container">
          <div className="home-cta-card">
            <div>
              <span className="mono-label" style={{ color: 'var(--accent-blue)' }}>
                04 — Live Screening
              </span>
              <h2 id="home-cta-heading" className="home-cta-title">
                Ready to screen a water{' '}
                <span className="serif-italic" style={{ color: 'var(--accent-blue)' }}>
                  sample?
                </span>
              </h2>
              <p className="home-cta-sub">
                Submit up to nine physicochemical readings to receive independent
                verdicts from all three classifiers and archive the assessment
                automatically.
              </p>
            </div>

            <div className="home-cta-actions">
              <Link
                to="/assessment"
                className="btn-editorial-primary"
                onClick={triggerWaterRipple}
              >
                <span>Test a sample</span>
                <span aria-hidden="true">→</span>
              </Link>
              <Link
                to="/history"
                className="btn-editorial-secondary"
                onClick={triggerWaterRipple}
              >
                <span>Prediction history</span>
              </Link>
            </div>
          </div>
        </WaterReveal>
      </section>
    </>
  );
}
