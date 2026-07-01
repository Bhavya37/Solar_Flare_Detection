import { mockEventTable } from '../mockData';
import './EventTable.css';

const statusConfig = {
  predicted: { label: 'Pending', color: '#f59e0b', icon: '⏳' },
  confirmed: { label: 'Confirmed', color: '#10b981', icon: '✓' },
  missed: { label: 'Missed', color: '#ef4444', icon: '✗' },
  false_alarm: { label: 'False Alarm', color: '#8b5cf6', icon: '⚠' },
};

const classColors = {
  B: '#3b82f6',
  C: '#22d3ee',
  M: '#f59e0b',
  X: '#ef4444',
};

function EventTable() {
  return (
    <div className="panel event-table-panel">
      <div className="panel-header">
        <h3>Recent Predictions</h3>
        <span className="panel-badge">{mockEventTable.length} events</span>
      </div>
      <div className="table-wrapper">
        <table className="event-table">
          <thead>
            <tr>
              <th>Time (UTC)</th>
              <th>Class</th>
              <th>Confidence</th>
              <th>Lead Time</th>
              <th>Peak Flux</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody>
            {mockEventTable.map((event) => {
              const status = statusConfig[event.status] || statusConfig.predicted;
              const classLetter = event.class[0];
              return (
                <tr key={event.id} className={`event-row ${event.status}`}>
                  <td className="mono">
                    {new Date(event.timestamp).toLocaleTimeString('en-US', {
                      hour12: false,
                      hour: '2-digit',
                      minute: '2-digit',
                    })}
                  </td>
                  <td>
                    <span
                      className="class-badge"
                      style={{
                        background: `${classColors[classLetter]}20`,
                        color: classColors[classLetter],
                        borderColor: `${classColors[classLetter]}40`,
                      }}
                    >
                      {event.class}
                    </span>
                  </td>
                  <td>
                    <div className="confidence-cell">
                      <div className="confidence-bar-bg">
                        <div
                          className="confidence-bar-fill"
                          style={{ width: `${event.confidence * 100}%` }}
                        />
                      </div>
                      <span className="mono">{(event.confidence * 100).toFixed(0)}%</span>
                    </div>
                  </td>
                  <td className="mono">{event.leadTime}m</td>
                  <td className="mono">{event.peakFlux.toExponential(1)}</td>
                  <td>
                    <span
                      className="status-badge"
                      style={{
                        background: `${status.color}18`,
                        color: status.color,
                        borderColor: `${status.color}40`,
                      }}
                    >
                      <span>{status.icon}</span> {status.label}
                    </span>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export default EventTable;
