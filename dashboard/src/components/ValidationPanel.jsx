import { mockValidationData } from '../mockData';
import './ValidationPanel.css';

function ValidationPanel() {
  const { neupertEffect, crossValidation, externalValidation } = mockValidationData;

  return (
    <div className="panel validation-panel">
      <div className="panel-header">
        <h3>External Validation</h3>
        <span className="panel-badge">USP #2</span>
      </div>

      <div className="validation-sections">
        {/* Neupert Effect */}
        <div className="validation-section neupert-section">
          <h4>
            <span className="icon">🔬</span>
            Neupert Effect Verification
            {neupertEffect.verified && (
              <span className="neupert-badge">✓ Verified</span>
            )}
          </h4>
          <p className="validation-description">{neupertEffect.description}</p>
          <div className="metric-row">
            <span className="metric-label">Correlation</span>
            <span className="metric-value good">{neupertEffect.correlation}</span>
          </div>
          <div className="metric-row">
            <span className="metric-label">Sample Size</span>
            <span className="metric-value">{neupertEffect.sampleSize} events</span>
          </div>
        </div>

        {/* Cross Validation */}
        <div className="validation-section">
          <h4>
            <span className="icon">📊</span>
            {crossValidation.method}
          </h4>
          <div className="metric-row">
            <span className="metric-label">Test Period</span>
            <span className="metric-value">{crossValidation.testPeriod}</span>
          </div>
          <div className="metric-row">
            <span className="metric-label">Accuracy</span>
            <span className="metric-value good">{(crossValidation.accuracy * 100).toFixed(0)}%</span>
          </div>
          <div className="metric-row">
            <span className="metric-label">F1 Score</span>
            <span className="metric-value good">{crossValidation.f1Score}</span>
          </div>
          <div className="metric-row">
            <span className="metric-label">AUC-ROC</span>
            <span className="metric-value good">{crossValidation.auc}</span>
          </div>
        </div>

        {/* External */}
        <div className="validation-section">
          <h4>
            <span className="icon">🛰️</span>
            NOAA / SWPC Agreement
          </h4>
          <div className="metric-row">
            <span className="metric-label">GOES Agreement</span>
            <span className="metric-value good">{(externalValidation.goesAgreement * 100).toFixed(0)}%</span>
          </div>
          <div className="metric-row">
            <span className="metric-label">NOAA Comparison</span>
            <span className="metric-value warning">{(externalValidation.noaaComparison * 100).toFixed(0)}%</span>
          </div>
          <div className="metric-row">
            <span className="metric-label">SWPC Correlation</span>
            <span className="metric-value warning">{(externalValidation.swpcCorrelation * 100).toFixed(0)}%</span>
          </div>
        </div>
      </div>
    </div>
  );
}

export default ValidationPanel;
