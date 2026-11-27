import React from 'react';
import { Link } from 'react-router-dom';
import { VERIFIED_STANDARDS_TABLE } from '../config/waterData';
import WaterReveal from '../components/WaterReveal/WaterReveal';
import { triggerWaterRipple } from '../utils/waterRipple';
import './PageLayout.css';

export default function StandardsPage() {
  return (
    <div className="page-shell">
      <div className="container">
        <header className="page-hero-band">
          <span className="mono-label page-eyebrow">Regulatory Reference</span>
          <h1 className="page-title">
            Nepal NDWQS 2079 &amp;{' '}
            <span className="serif-italic" style={{ color: 'var(--accent-blue)' }}>
              WHO guidelines.
            </span>
          </h1>
          <p className="page-lead">
            Published drinking-water reference limits from Nepal&rsquo;s National
            Drinking Water Quality Standards (2079 BS) and the World Health
            Organization (4th Edition), presented as static reference context
            separate from machine-learning classification.
          </p>
        </header>

        <WaterReveal className="editorial-callout" style={{ marginTop: 0, marginBottom: '36px' }}>
          <strong>How to read this reference:</strong> Purity does not perform
          regulatory compliance certification. The three ML classifiers evaluate
          statistical patterns from the benchmark dataset, while the limits below
          summarize published drinking-water guidelines. Dataset <code>Solids</code>{' '}
          values (mean ≈ 22,014 ppm) are <strong>not</strong> treated as equivalent
          to standard mg/L Total Dissolved Solids (TDS) limits without verified unit
          equivalence, and microbiological testing (<em>E. coli</em> / coliforms)
          requires laboratory culture analysis.
        </WaterReveal>

        {/* Desktop & Tablet Table View */}
        <WaterReveal className="standards-desktop-table">
          <div className="editorial-table-wrap" style={{ marginTop: 0 }}>
            <div className="editorial-table-scroll">
              <table className="editorial-table">
                <thead>
                  <tr>
                    <th scope="col">Parameter</th>
                    <th scope="col">NDWQS 2079 Limit</th>
                    <th scope="col">WHO Reference (4th Ed.)</th>
                    <th scope="col">Unit</th>
                    <th scope="col">Relation to Dataset</th>
                  </tr>
                </thead>
                <tbody>
                  {VERIFIED_STANDARDS_TABLE.map((row) => (
                    <tr key={row.parameter}>
                      <td><strong>{row.parameter}</strong></td>
                      <td style={{ fontFamily: 'var(--font-mono)', color: 'var(--accent-blue)', whiteSpace: 'nowrap' }}>
                        {row.ndwqs}
                      </td>
                      <td style={{ color: 'var(--text-on-light-muted)' }}>{row.who}</td>
                      <td style={{ fontFamily: 'var(--font-mono)', fontSize: '0.8rem', whiteSpace: 'nowrap' }}>
                        {row.unit}
                      </td>
                      <td style={{ color: 'var(--text-on-light-muted)', fontSize: '0.84rem' }}>
                        {row.datasetRelation}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </WaterReveal>

        {/* Dedicated Mobile Single-Column Reference Cards */}
        <div className="standards-mobile-cards" aria-label="Standards reference list">
          {VERIFIED_STANDARDS_TABLE.map((row) => (
            <article key={row.parameter} className="standard-mobile-card">
              <div className="standard-mobile-card-top">
                <h2 className="standard-mobile-card-title">{row.parameter}</h2>
                <span className="standard-mobile-card-unit">{row.unit}</span>
              </div>
              <div className="standard-mobile-limits">
                <div>
                  <span className="standard-mobile-limit-label">NDWQS 2079</span>
                  <span className="standard-mobile-limit-val">{row.ndwqs}</span>
                </div>
                <div>
                  <span className="standard-mobile-limit-label">WHO 4th Ed.</span>
                  <span className="standard-mobile-limit-val" style={{ color: 'var(--text-on-light)' }}>
                    {row.who}
                  </span>
                </div>
              </div>
              <p className="standard-mobile-relation">{row.datasetRelation}</p>
            </article>
          ))}
        </div>

        <WaterReveal className="editorial-callout">
          <strong>Primary Sources:</strong> Government of Nepal (2079 BS / 2022),{' '}
          <em>National Drinking Water Quality Standards (NDWQS) and Implementation Directives</em>;
          World Health Organization (2022),{' '}
          <em>Guidelines for Drinking-water Quality, 4th Edition incorporating the First and Second Addenda</em>.
        </WaterReveal>

        <div className="editorial-action-row">
          <Link
            to="/assessment"
            className="btn-editorial-primary"
            onClick={triggerWaterRipple}
          >
            <span>Go to sample assessment</span>
            <span aria-hidden="true">→</span>
          </Link>
          <Link
            to="/method"
            className="btn-editorial-secondary"
            onClick={triggerWaterRipple}
          >
            <span>Review data methodology</span>
          </Link>
        </div>
      </div>
    </div>
  );
}
