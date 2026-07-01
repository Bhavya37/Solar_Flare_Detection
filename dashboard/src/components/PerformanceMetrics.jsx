import { mockPerformanceMetrics } from '../mockData';
import './PerformanceMetrics.css';

function PerformanceMetrics() {
  const m = mockPerformanceMetrics;
  const accuracy = ((m.truePositives + m.trueNegatives) / m.totalPredictions * 100).toFixed(1);
  const precision = (m.truePositives / (m.truePositives + m.falsePositives) * 100).toFixed(1);
  const recall = (m.truePositives / (m.truePositives + m.falseNegatives) * 100).toFixed(1);
  const f1 = (2 * (precision * recall) / (parseFloat(precision) + parseFloat(recall))).toFixed(1);

  const statsCards = [
    { label: 'Total Predictions', value: m.totalPredictions.toLocaleString(), icon: '📊' },
    { label: 'True Positives', value: m.truePositives, icon: '✅', color: '#10b981' },
    { label: 'False Positives', value: m.falsePositives, icon: '⚠️', color: '#f59e0b' },
    { label: 'False Negatives', value: m.falseNegatives, icon: '❌', color: '#ef4444' },
  ];

  const derivedMetrics = [
    { label: 'Accuracy', value: `${accuracy}%`, good: parseFloat(accuracy) > 80 },
    { label: 'Precision', value: `${precision}%`, good: parseFloat(precision) > 75 },
    { label: 'Recall (POD)', value: `${recall}%`, good: parseFloat(recall) > 70 },
    { label: 'F1 Score', value: `${f1}%`, good: parseFloat(f1) > 70 },
    { label: 'Avg Lead Time', value: `${m.avgLeadTime} min`, good: true },
    { label: 'Median Lead Time', value: `${m.medianLeadTime} min`, good: true },
  ];

  return (
    <div className="panel performance-panel">
      <div className="panel-header">
        <h3>Model Performance</h3>
        <span className="panel-badge">{m.modelVersion}</span>
      </div>

      {/* Confusion Matrix Stats */}
      <div className="stats-grid">
        {statsCards.map((card) => (
          <div key={card.label} className="stat-card">
            <span className="stat-icon">{card.icon}</span>
            <span className="stat-value" style={{ color: card.color || 'var(--text-primary)' }}>
              {card.value}
            </span>
            <span className="stat-label">{card.label}</span>
          </div>
        ))}
      </div>

      {/* Derived Metrics */}
      <div className="metrics-section">
        <h4>Derived Metrics</h4>
        <div className="derived-metrics">
          {derivedMetrics.map((metric) => (
            <div key={metric.label} className="metric-row">
              <span className="metric-label">{metric.label}</span>
              <span className={`metric-value ${metric.good ? 'good' : 'warning'}`}>
                {metric.value}
              </span>
            </div>
          ))}
        </div>
      </div>

      {/* System Info */}
      <div className="system-info">
        <div className="info-row">
          <span>Data Source</span>
          <span>{m.dataSource}</span>
        </div>
        <div className="info-row">
          <span>Uptime</span>
          <span>{(m.uptimeHours / 24).toFixed(0)} days</span>
        </div>
        <div className="info-row">
          <span>Last Calibration</span>
          <span>{new Date(m.lastCalibration).toLocaleDateString()}</span>
        </div>
      </div>
    </div>
  );
}

export default PerformanceMetrics;
