import React from 'react';
import { VERIFIED_STANDARDS_TABLE } from '../../config/waterData';
import './StandardsReference.css';

export default function StandardsReference() {
  return (
    <section
      id="standards"
      className="standards-section"
      aria-labelledby="standards-heading"
    >
      <div className="container">
        <div className="standards-header">
          <div>
            <span className="mono-label standards-kicker">06 — Regulatory Reference</span>
            <h2 id="standards-heading" className="standards-title">
              NDWQS 2079 &amp; WHO{' '}
              <span className="serif-italic">guidelines.</span>
            </h2>
          </div>

          <div className="standards-distinction">
            <strong>Static Reference vs. Machine Learning:</strong> The published
            thresholds below provide static regulatory context from Nepal&rsquo;s
            National Drinking Water Quality Standards (2079 BS) and WHO guidelines.
            They are strictly separate from the three ML classifiers, which predict
            potability from statistical patterns in the Kaggle dataset.
          </div>
        </div>

        <div className="standards-table-card">
          <div className="standards-table-scroll">
            <table className="standards-table">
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
                    <td className="standards-param-name">{row.parameter}</td>
                    <td className="standards-limit-mono">{row.ndwqs}</td>
                    <td className="standards-who-col">{row.who}</td>
                    <td className="standards-unit-col">{row.unit}</td>
                    <td className="standards-note-col">{row.datasetRelation}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="standards-sources-bar">
            <strong>Primary references:</strong> Government of Nepal (2079 BS / 2022),{' '}
            <em>National Drinking Water Quality Standards (NDWQS) and Implementation Directives</em>;
            World Health Organization (2022),{' '}
            <em>Guidelines for Drinking-water Quality, 4th Edition incorporating the First and Second Addenda</em>.
            No automated regulatory compliance certification is performed by this prototype.
          </div>
        </div>
      </div>
    </section>
  );
}
