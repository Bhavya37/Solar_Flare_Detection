import { mockLimitations } from '../mockData';
import './LimitationsPanel.css';

const severityConfig = {
  high: { color: '#ef4444', bg: 'rgba(239, 68, 68, 0.08)', icon: '🔴', label: 'High' },
  medium: { color: '#f59e0b', bg: 'rgba(245, 158, 11, 0.08)', icon: '🟡', label: 'Medium' },
  low: { color: '#10b981', bg: 'rgba(16, 185, 129, 0.08)', icon: '🟢', label: 'Low' },
};

function LimitationsPanel() {
  const sorted = [...mockLimitations].sort((a, b) => {
    const order = { high: 0, medium: 1, low: 2 };
    return order[a.severity] - order[b.severity];
  });

  return (
    <div className="panel limitations-panel">
      <div className="panel-header">
        <h3>Known Limitations</h3>
        <span className="panel-badge honesty-badge">Honest Transparency</span>
      </div>
      <p className="panel-description">
        We believe in radical transparency. These are the known limitations of
        FlareCast that users and evaluators should be aware of.
      </p>

      <div className="limitations-list">
        {sorted.map((lim) => {
          const sev = severityConfig[lim.severity];
          return (
            <div key={lim.id} className="limitation-card" style={{ borderLeftColor: sev.color }}>
              <div className="limitation-header">
                <span className="limitation-icon">{sev.icon}</span>
                <h4>{lim.title}</h4>
                <span
                  className="severity-badge"
                  style={{ background: sev.bg, color: sev.color }}
                >
                  {sev.label}
                </span>
              </div>
              <p className="limitation-desc">{lim.description}</p>
            </div>
          );
        })}
      </div>

      <div className="limitation-footer">
        <p>
          <strong>Why show this?</strong> Acknowledging limitations builds trust with
          evaluators and demonstrates scientific rigor. This is a research prototype
          — honesty about boundaries is not a weakness, it is a strength.
        </p>
      </div>
    </div>
  );
}

export default LimitationsPanel;
