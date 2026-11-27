import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import { CANONICAL_PARAMETERS } from '../../config/waterData';
import { triggerWaterRipple } from '../../utils/waterRipple';
import PredictionResults from '../PredictionResults/PredictionResults';
import './AssessmentForm.css';

const NUMERIC_PATTERN = /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/;

function createEmptyValues() {
  const initial = {};
  for (const param of CANONICAL_PARAMETERS) {
    initial[param.key] = '';
  }
  return initial;
}

function createSampleValues() {
  const sample = {};
  for (const param of CANONICAL_PARAMETERS) {
    sample[param.key] = param.sampleValue;
  }
  return sample;
}

function validateSingleField(rawValue) {
  if (typeof rawValue === 'boolean') {
    return 'Boolean values are not valid measurements.';
  }
  const str = String(rawValue ?? '').trim();
  if (str === '') {
    return null;
  }
  const lower = str.toLowerCase();
  if (
    lower === 'true' ||
    lower === 'false' ||
    lower === 'nan' ||
    lower === 'inf' ||
    lower === '-inf' ||
    lower === 'infinity' ||
    lower === '-infinity'
  ) {
    return 'Enter a finite numerical reading or leave blank if unmeasured.';
  }
  if (!NUMERIC_PATTERN.test(str)) {
    return 'Enter a valid numeric value (digits and optional decimal point).';
  }
  const parsed = Number(str);
  if (!Number.isFinite(parsed)) {
    return 'Reading must be a finite number.';
  }
  return null;
}

export default function AssessmentForm({
  onSubmitAssessment,
  isSubmitting,
  predictionResponse,
  apiError,
}) {
  const [values, setValues] = useState(() => createSampleValues());
  const [fieldErrors, setFieldErrors] = useState({});
  const [formError, setFormError] = useState('');

  const handleFieldChange = (key, rawVal) => {
    setValues((prev) => ({ ...prev, [key]: rawVal }));
    setFormError('');
    const err = validateSingleField(rawVal);
    setFieldErrors((prev) => {
      if (prev[key] === err) return prev;
      return { ...prev, [key]: err };
    });
  };

  const handleLoadSample = () => {
    setValues(createSampleValues());
    setFieldErrors({});
    setFormError('');
  };

  const handleClear = () => {
    setValues(createEmptyValues());
    setFieldErrors({});
    setFormError('');
  };

  const blankParameters = CANONICAL_PARAMETERS.filter(
    (p) => String(values[p.key] ?? '').trim() === ''
  );

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (isSubmitting) return;

    const nextFieldErrors = {};
    const payloadFeatures = {};
    let measuredCount = 0;

    for (const param of CANONICAL_PARAMETERS) {
      const raw = values[param.key];
      const err = validateSingleField(raw);
      if (err) {
        nextFieldErrors[param.key] = err;
      } else {
        const trimmed = String(raw ?? '').trim();
        if (trimmed === '') {
          payloadFeatures[param.key] = null;
        } else {
          payloadFeatures[param.key] = Number(trimmed);
          measuredCount += 1;
        }
      }
    }

    setFieldErrors(nextFieldErrors);

    if (Object.keys(nextFieldErrors).length > 0) {
      setFormError('Correct the highlighted numeric input errors before running inference.');
      return;
    }

    if (measuredCount === 0) {
      setFormError('Enter at least one numerical water-quality reading before submitting.');
      return;
    }

    setFormError('');
    await onSubmitAssessment(payloadFeatures);
  };

  return (
    <div className="assessment-workspace">
      <div className="assessment-header" style={{ marginBottom: '28px' }}>
        <div className="assessment-header-actions">
          <button
            type="button"
            className="btn-editorial-secondary"
            onClick={handleLoadSample}
            disabled={isSubmitting}
          >
            Load example readings
          </button>
          <button
            type="button"
            className="btn-editorial-secondary"
            onClick={handleClear}
            disabled={isSubmitting}
          >
            Clear fields
          </button>
          <Link to="/history" className="btn-editorial-secondary">
            Prediction history →
          </Link>
        </div>
      </div>

      <div className="assessment-layout">
        <form
          className="assessment-card"
          onSubmit={handleSubmit}
          noValidate
          aria-label="Nine-parameter water quality assessment form"
        >
          <div className="assessment-card-top">
            <h2 className="assessment-card-heading">Physicochemical Measurements</h2>
            <span className="assessment-card-meta">
              {9 - blankParameters.length} of 9 measured · Unmeasured fields optional
            </span>
          </div>

          <div className="assessment-inputs-grid">
            {CANONICAL_PARAMETERS.map((param) => {
              const inputId = `param-input-${param.key}`;
              const errId = `param-err-${param.key}`;
              const hasError = Boolean(fieldErrors[param.key]);

              return (
                <div key={param.key} className="param-field">
                  <div className="param-label-row">
                    <label htmlFor={inputId} className="param-label">
                      {param.label}
                    </label>
                    <span className="param-unit">{param.unit}</span>
                  </div>

                  <input
                    id={inputId}
                    name={param.key}
                    type="text"
                    inputMode="decimal"
                    autoComplete="off"
                    className={`param-input ${hasError ? 'param-input--error' : ''}`}
                    placeholder={param.placeholder}
                    value={values[param.key]}
                    disabled={isSubmitting}
                    aria-invalid={hasError}
                    aria-describedby={hasError ? errId : undefined}
                    onChange={(e) => handleFieldChange(param.key, e.target.value)}
                  />

                  {hasError ? (
                    <span id={errId} className="param-error-msg" role="alert">
                      {fieldErrors[param.key]}
                    </span>
                  ) : (
                    <span className="param-range-hint">
                      Dataset span: {param.datasetRange}
                    </span>
                  )}
                </div>
              );
            })}
          </div>

          {blankParameters.length > 0 && blankParameters.length < 9 && (
            <p className="assessment-imputation-note">
              <strong>Missing-value handling:</strong>{' '}
              {blankParameters.length === 1
                ? `1 unmeasured field (${blankParameters[0].label})`
                : `${blankParameters.length} unmeasured fields (${blankParameters
                    .map((p) => p.label)
                    .join(', ')})`}{' '}
              will be sent as <code>null</code> and imputed using frozen outer-training
              means on the Flask server.
            </p>
          )}

          {(formError || apiError) && (
            <div className="assessment-form-alert" role="alert">
              <strong>Assessment notice: </strong>
              <span>{formError || apiError}</span>
            </div>
          )}

          <div className="assessment-submit-bar">
            <span className="assessment-api-note">
              POST /api/predict · Canonical 9-feature contract
            </span>

            <button
              type="submit"
              className="btn-editorial-primary"
              disabled={isSubmitting}
              onClick={triggerWaterRipple}
            >
              {isSubmitting ? (
                <>
                  <span className="spinner-ring" aria-hidden="true" />
                  <span>Evaluating sample…</span>
                </>
              ) : (
                <>
                  <span>Evaluate sample</span>
                  <span aria-hidden="true">→</span>
                </>
              )}
            </button>
          </div>
        </form>

        <PredictionResults
          predictionResponse={predictionResponse}
          isSubmitting={isSubmitting}
        />
      </div>
    </div>
  );
}
