import React from 'react';
import './Statement.css';

export default function Statement() {
  return (
    <section id="method" className="statement-section" aria-labelledby="method-heading">
      <div className="container statement-grid">
        <div className="mono-label statement-label">01 — Method</div>

        <div>
          <h2 id="method-heading" className="statement-headline">
            Nine readings. Three models.{' '}
            <span className="statement-headline-serif">One clear verdict.</span>
          </h2>

          <p className="statement-lead">
            Every stage of Purity&rsquo;s analytical pipeline—stratified partitioning,
            training-mean imputation, feature standardization, and all three supervised
            classifiers—was implemented manually from scratch in Python and NumPy,
            without scikit-learn or opaque binary serializers.
          </p>

          <div className="statement-pillars">
            <article className="statement-pillar">
              <span className="mono-label statement-pillar-num">Partitioning</span>
              <h3 className="statement-pillar-title">Zero-Leakage Evaluation</h3>
              <p className="statement-pillar-text">
                Trained and evaluated on the approved Kaggle Water Potability Dataset
                (3,276 records): 2,620 samples in the outer training partition and 656
                samples quarantined in the independent held-out test partition.
              </p>
            </article>

            <article className="statement-pillar">
              <span className="mono-label statement-pillar-num">Inference</span>
              <h3 className="statement-pillar-title">Native Model Outputs</h3>
              <p className="statement-pillar-text">
                Each classifier reports its true mathematical output—sigmoid
                probability for Logistic Regression, raw SMO margin for SVM, and
                uncalibrated vote proportion across 100 Gini trees for Random Forest.
              </p>
            </article>

            <article className="statement-pillar">
              <span className="mono-label statement-pillar-num">Persistence</span>
              <h3 className="statement-pillar-title">Auditable JSON Artifacts</h3>
              <p className="statement-pillar-text">
                Finalized weights, 1,964 RBF support vectors, and 100 decision trees are
                serialized as human-readable JSON schemas loaded once at Flask startup
                with verified numerical equivalence.
              </p>
            </article>
          </div>
        </div>
      </div>
    </section>
  );
}
