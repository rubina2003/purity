import React from 'react';
import AssessmentForm from '../components/AssessmentForm/AssessmentForm';
import './PageLayout.css';

export default function AssessmentPage({
  onSubmitAssessment,
  isSubmitting,
  predictionResponse,
  apiError,
}) {
  return (
    <div className="page-shell">
      <div className="container">
        <header className="page-hero-band" style={{ marginBottom: '36px' }}>
          <span className="mono-label page-eyebrow">Live Water Assessment</span>
          <h1 className="page-title">
            Test a water{' '}
            <span className="serif-italic" style={{ color: 'var(--accent-blue)' }}>
              sample.
            </span>
          </h1>
          <p className="page-lead">
            Enter up to nine physicochemical water readings. Requests execute
            against the Flask REST API (<code>POST /api/predict</code>), returning
            independent verdicts from SVM-3, Random Forest, and Logistic Regression
            and archiving the record in MySQL.
          </p>
        </header>

        <AssessmentForm
          onSubmitAssessment={onSubmitAssessment}
          isSubmitting={isSubmitting}
          predictionResponse={predictionResponse}
          apiError={apiError}
        />
      </div>
    </div>
  );
}
