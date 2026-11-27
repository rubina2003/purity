import React from 'react';
import { Link } from 'react-router-dom';
import WaterReveal from '../components/WaterReveal/WaterReveal';
import { triggerWaterRipple } from '../utils/waterRipple';
import './PageLayout.css';

export default function AboutPage() {
  return (
    <div className="page-shell">
      <div className="container">
        <header className="page-hero-band">
          <span className="mono-label page-eyebrow">About Purity</span>
          <h1 className="page-title">
            Water-quality screening built on{' '}
            <span className="serif-italic" style={{ color: 'var(--accent-blue)' }}>
              transparent
            </span>{' '}
            models.
          </h1>
          <p className="page-lead">
            Purity helps users screen nine physicochemical water-quality readings
            across three independent machine-learning classifiers, store sample
            history reliably, and compare measurements alongside published NDWQS
            and WHO reference guidelines.
          </p>
        </header>

        <WaterReveal as="section" className="editorial-block" aria-labelledby="about-purpose-heading">
          <div className="editorial-two-col">
            <span className="mono-label editorial-block-label">01 — Purpose</span>
            <div>
              <h2 id="about-purpose-heading" className="editorial-block-title">
                Clearer Preliminary Screening
              </h2>
              <p className="editorial-prose">
                Drinking water from municipal distribution lines, groundwater wells,
                spring spouts, and commercial suppliers varies considerably in pH,
                mineral hardness, turbidity, sulfate, and disinfectant residuals.
                While accredited laboratory testing remains the only way to certify
                safety, rapid computational screening makes it easier to interpret
                multi-parameter measurements and review historical readings over time.
              </p>
            </div>
          </div>
        </WaterReveal>

        <WaterReveal as="section" className="editorial-block" aria-labelledby="about-capabilities-heading">
          <div className="editorial-two-col">
            <span className="mono-label editorial-block-label">02 — Capabilities</span>
            <div>
              <h2 id="about-capabilities-heading" className="editorial-block-title">
                What Purity Provides
              </h2>
              <div className="editorial-steps-list">
                <article className="editorial-step-item">
                  <h3 className="editorial-step-title">Three Independent Classifiers</h3>
                  <p className="editorial-step-body">
                    Runs Logistic Regression, RBF-kernel Support Vector Machine, and a
                    100-tree Random Forest simultaneously so users can compare linear,
                    kernel, and tree-based perspectives side by side.
                  </p>
                </article>
                <article className="editorial-step-item">
                  <h3 className="editorial-step-title">Auditable Model Artifacts</h3>
                  <p className="editorial-step-body">
                    Stores preprocessing moments, model weights, support vectors, and
                    decision trees in human-readable JSON rather than opaque binary
                    blobs.
                  </p>
                </article>
                <article className="editorial-step-item">
                  <h3 className="editorial-step-title">Resilient Prediction History</h3>
                  <p className="editorial-step-body">
                    Archives raw input readings and all three model outputs in MySQL
                    for later inspection while keeping live inference available even if
                    the database is temporarily offline.
                  </p>
                </article>
                <article className="editorial-step-item">
                  <h3 className="editorial-step-title">Published Standards Context</h3>
                  <p className="editorial-step-body">
                    Presents verified Nepal NDWQS 2079 and WHO drinking-water limits
                    separately from ML verdicts to avoid conflating statistical scores
                    with regulatory compliance.
                  </p>
                </article>
              </div>
            </div>
          </div>
        </WaterReveal>

        <WaterReveal as="section" className="editorial-block" aria-labelledby="about-stack-heading">
          <div className="editorial-two-col">
            <span className="mono-label editorial-block-label">03 — Architecture</span>
            <div>
              <h2 id="about-stack-heading" className="editorial-block-title">
                System Stack
              </h2>
              <div className="editorial-table-wrap">
                <div className="editorial-table-scroll">
                  <table className="editorial-table">
                    <thead>
                      <tr>
                        <th scope="col">Layer</th>
                        <th scope="col">Technology</th>
                        <th scope="col">Role</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <td><strong>Frontend</strong></td>
                        <td>React 18, Vite, React Router, CSS, Raw WebGL2</td>
                        <td>Multi-page interface, responsive desktop/mobile layouts, water graphics</td>
                      </tr>
                      <tr>
                        <td><strong>Backend API</strong></td>
                        <td>Python, Flask, Flask-CORS</td>
                        <td>Singleton model serving, 9-parameter validation, REST endpoints</td>
                      </tr>
                      <tr>
                        <td><strong>Classification Engine</strong></td>
                        <td>Custom Python, NumPy, Pandas</td>
                        <td>From-scratch LR, SMO SVM, Random Forest, imputation, and scaling</td>
                      </tr>
                      <tr>
                        <td><strong>Data Persistence</strong></td>
                        <td>MySQL / MariaDB + JSON</td>
                        <td>Automated prediction history storage &amp; versioned model bundles</td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </div>
        </WaterReveal>

        <WaterReveal as="section" className="editorial-block" aria-labelledby="about-limits-heading">
          <div className="editorial-two-col">
            <span className="mono-label editorial-block-label">04 — Limitations</span>
            <div>
              <h2 id="about-limits-heading" className="editorial-block-title">
                Known Limitations &amp; Safety Notice
              </h2>
              <p className="editorial-prose">
                Physicochemical readings alone cannot detect biological pathogens
                (such as <em>E. coli</em> or fecal coliforms) or heavy metals (such as
                arsenic and lead). Furthermore, substantial distribution overlap in
                the underlying dataset bounds held-out accuracy at 68.14% (SVM-3), so
                outputs should be used strictly for preliminary screening rather than
                as a final safety determination.
              </p>

              <div className="editorial-callout">
                <strong>Safety Notice:</strong> Purity is a computational
                water-quality screening tool for informational use. Its predictions
                are statistical estimates and do not replace certified laboratory
                testing or guarantee drinking-water safety.
              </div>

              <div className="editorial-action-row">
                <Link
                  to="/assessment"
                  className="btn-editorial-primary"
                  onClick={triggerWaterRipple}
                >
                  <span>Try live assessment</span>
                  <span aria-hidden="true">→</span>
                </Link>
                <Link
                  to="/history"
                  className="btn-editorial-secondary"
                  onClick={triggerWaterRipple}
                >
                  <span>View prediction history</span>
                </Link>
              </div>
            </div>
          </div>
        </WaterReveal>
      </div>
    </div>
  );
}
