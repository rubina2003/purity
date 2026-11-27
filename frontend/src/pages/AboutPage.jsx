import React from 'react';
import { Link } from 'react-router-dom';
import './PageLayout.css';

export default function AboutPage() {
  return (
    <div className="page-shell">
      <div className="container">
        <header className="page-hero-band">
          <span className="mono-label page-eyebrow">About Purity</span>
          <h1 className="page-title">
            Academic water-quality screening built on{' '}
            <span className="serif-italic" style={{ color: 'var(--accent-blue)' }}>
              transparent
            </span>{' '}
            algorithms.
          </h1>
          <p className="page-lead">
            Purity is a decision-support prototype created for Tribhuvan University,
            Bachelor of Computer Applications (BCA), 8th Semester — Project III. It
            demonstrates end-to-end applied machine learning without black-box
            frameworks.
          </p>
        </header>

        <section className="editorial-block" aria-labelledby="about-purpose-heading">
          <div className="editorial-two-col">
            <span className="mono-label editorial-block-label">01 — Background</span>
            <div>
              <h2 id="about-purpose-heading" className="editorial-block-title">
                Why Purity Was Developed
              </h2>
              <p className="editorial-prose">
                Across Nepal and the Kathmandu Valley, drinking water drawn from
                municipal distribution lines, tube wells, traditional stone spouts,
                and commercial jars exhibits wide physicochemical variability. While
                accredited laboratory assays remain essential for certifying safety,
                computational screening provides an accessible educational tool for
                exploring how supervised classifiers interpret multi-parameter water
                chemistry.
              </p>
              <p className="editorial-prose">
                Academically, Purity fulfills Project III&rsquo;s core mandate:
                implementing preprocessing, stratified evaluation, classification
                algorithms, and serialization entirely from first principles in Python
                rather than delegating to scikit-learn.
              </p>
            </div>
          </div>
        </section>

        <section className="editorial-block" aria-labelledby="about-scope-heading">
          <div className="editorial-two-col">
            <span className="mono-label editorial-block-label">02 — Objectives &amp; Scope</span>
            <div>
              <h2 id="about-scope-heading" className="editorial-block-title">
                Strictly Bounded Academic Scope
              </h2>
              <div className="editorial-steps-list">
                <article className="editorial-step-item">
                  <h3 className="editorial-step-title">Custom Supervised Classifiers</h3>
                  <p className="editorial-step-body">
                    Implement and benchmark Logistic Regression, RBF-kernel SVM (SMO),
                    and a 100-tree Gini Random Forest from scratch on the Kaggle Water
                    Potability Dataset.
                  </p>
                </article>
                <article className="editorial-step-item">
                  <h3 className="editorial-step-title">Auditable JSON Persistence</h3>
                  <p className="editorial-step-body">
                    Serialize trained weights, support vectors, and decision trees into
                    versioned JSON artifacts verified to numerical equivalence against
                    in-memory models.
                  </p>
                </article>
                <article className="editorial-step-item">
                  <h3 className="editorial-step-title">Full-Stack REST &amp; MySQL Integration</h3>
                  <p className="editorial-step-body">
                    Serve live inference via Flask with canonical 9-feature validation
                    and automatic non-destructive MySQL initialization for prediction
                    history retrieval.
                  </p>
                </article>
                <article className="editorial-step-item">
                  <h3 className="editorial-step-title">Clear Regulatory Separation</h3>
                  <p className="editorial-step-body">
                    Provide static NDWQS 2079 and WHO reference tables alongside
                    predictions without conflating empirical model scores with legal
                    water certification.
                  </p>
                </article>
              </div>
            </div>
          </div>
        </section>

        <section className="editorial-block" aria-labelledby="about-stack-heading">
          <div className="editorial-two-col">
            <span className="mono-label editorial-block-label">03 — Technology Stack</span>
            <div>
              <h2 id="about-stack-heading" className="editorial-block-title">
                Approved System Architecture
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
                        <td>React 18, Vite 6, React Router, Plain CSS, Raw WebGL2</td>
                        <td>Multi-page editorial client, GPU water simulations, mobile &amp; desktop UX</td>
                      </tr>
                      <tr>
                        <td><strong>Backend API</strong></td>
                        <td>Python 3.13, Flask, Flask-CORS</td>
                        <td>Singleton model serving, 9-feature schema validation, REST endpoints</td>
                      </tr>
                      <tr>
                        <td><strong>Machine Learning</strong></td>
                        <td>Pure Python, NumPy, Pandas (No scikit-learn)</td>
                        <td>Custom LR, SMO SVM, Random Forest, imputation, scaling, and metrics</td>
                      </tr>
                      <tr>
                        <td><strong>Persistence</strong></td>
                        <td>MySQL / MariaDB + Python Standard Library <code>json</code></td>
                        <td>Auto-initialized <code>prediction_history</code> table &amp; transparent model bundles</td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          </div>
        </section>

        <section className="editorial-block" aria-labelledby="about-limits-heading">
          <div className="editorial-two-col">
            <span className="mono-label editorial-block-label">04 — Limitations</span>
            <div>
              <h2 id="about-limits-heading" className="editorial-block-title">
                Limitations &amp; Academic Disclaimer
              </h2>
              <p className="editorial-prose">
                The Kaggle benchmark dataset exhibits substantial overlap between
                potable and non-potable physicochemical distributions and omits
                microbiological pathogens (such as <em>E. coli</em> and fecal
                coliforms) as well as heavy metals (such as arsenic or lead).
                Consequently, held-out classification accuracy peaks at 68.14% (SVM-3),
                and outputs should be interpreted solely as experimental computational
                signals.
              </p>

              <div className="editorial-callout">
                <strong>Academic Disclaimer:</strong> Purity is a decision-support
                prototype developed for academic purposes. Its predictions do not
                replace certified laboratory testing or guarantee drinking-water safety.
              </div>

              <div className="editorial-action-row">
                <Link to="/assessment" className="btn-editorial-primary">
                  <span>Try live assessment</span>
                  <span aria-hidden="true">→</span>
                </Link>
                <Link to="/history" className="btn-editorial-secondary">
                  <span>View prediction history</span>
                </Link>
              </div>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
