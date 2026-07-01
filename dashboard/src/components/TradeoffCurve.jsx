import Plot from '../PlotComponent';
import { mockTradeoffData } from '../mockData';
import './TradeoffCurve.css';

function TradeoffCurve() {
  const { leadTimes, precision, recall, f1, currentOperatingPoint } = mockTradeoffData;

  const data = [
    {
      x: leadTimes,
      y: precision,
      type: 'scatter',
      mode: 'lines+markers',
      name: 'Precision',
      line: { color: '#3b82f6', width: 2.5, shape: 'spline' },
      marker: { size: 5, color: '#3b82f6' },
    },
    {
      x: leadTimes,
      y: recall,
      type: 'scatter',
      mode: 'lines+markers',
      name: 'Recall',
      line: { color: '#10b981', width: 2.5, shape: 'spline' },
      marker: { size: 5, color: '#10b981' },
    },
    {
      x: leadTimes,
      y: f1,
      type: 'scatter',
      mode: 'lines+markers',
      name: 'F1 Score',
      line: { color: '#f59e0b', width: 2.5, shape: 'spline', dash: 'dot' },
      marker: { size: 5, color: '#f59e0b' },
    },
    {
      x: [currentOperatingPoint.leadTime],
      y: [currentOperatingPoint.precision],
      type: 'scatter',
      mode: 'markers',
      name: 'Operating Point',
      marker: {
        size: 14,
        color: '#ef4444',
        symbol: 'diamond',
        line: { color: '#fff', width: 2 },
      },
      showlegend: true,
    },
  ];

  const layout = {
    paper_bgcolor: 'transparent',
    plot_bgcolor: 'transparent',
    margin: { t: 20, r: 20, b: 50, l: 50 },
    font: { family: 'Inter, sans-serif', color: '#94a3b8', size: 12 },
    xaxis: {
      title: { text: 'Lead Time (minutes)', standoff: 15 },
      gridcolor: 'rgba(255,255,255,0.05)',
      zerolinecolor: 'rgba(255,255,255,0.1)',
      range: [0, 65],
    },
    yaxis: {
      title: { text: 'Score', standoff: 15 },
      gridcolor: 'rgba(255,255,255,0.05)',
      zerolinecolor: 'rgba(255,255,255,0.1)',
      range: [0.3, 1],
    },
    legend: {
      orientation: 'h',
      y: -0.2,
      x: 0.5,
      xanchor: 'center',
      bgcolor: 'transparent',
    },
    shapes: [
      {
        type: 'line',
        x0: currentOperatingPoint.leadTime,
        x1: currentOperatingPoint.leadTime,
        y0: 0.3,
        y1: 1,
        line: { color: '#ef444460', width: 1, dash: 'dash' },
      },
    ],
    annotations: [
      {
        x: currentOperatingPoint.leadTime,
        y: currentOperatingPoint.precision + 0.05,
        text: `${currentOperatingPoint.leadTime}min`,
        showarrow: false,
        font: { color: '#ef4444', size: 11 },
      },
    ],
  };

  return (
    <div className="panel tradeoff-panel">
      <div className="panel-header">
        <h3>Lead Time vs Accuracy Tradeoff</h3>
        <span className="panel-badge">USP #3</span>
      </div>
      <p className="panel-description">
        Visualizing the fundamental tradeoff: longer lead times mean lower precision.
        The red diamond marks our current operating point — optimized for F1.
      </p>
      <div className="chart-container">
        <Plot data={data} layout={layout} config={{ responsive: true, displayModeBar: false }} style={{ width: '100%', height: '350px' }} />
      </div>
    </div>
  );
}

export default TradeoffCurve;
