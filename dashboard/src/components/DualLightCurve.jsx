import { useMemo } from 'react'
import Plot from '../PlotComponent'
import { mockLightCurveData } from '../mockData'
import './DualLightCurve.css'

const plotlyLayout = {
  paper_bgcolor: 'transparent',
  plot_bgcolor: 'transparent',
  font: {
    family: 'Inter, sans-serif',
    color: '#8b97b5',
    size: 11,
  },
  margin: { l: 70, r: 20, t: 35, b: 40 },
  xaxis: {
    gridcolor: 'rgba(100, 120, 180, 0.08)',
    linecolor: 'rgba(100, 120, 180, 0.15)',
    zerolinecolor: 'rgba(100, 120, 180, 0.1)',
    tickfont: { size: 10, family: 'JetBrains Mono, monospace' },
  },
  yaxis: {
    gridcolor: 'rgba(100, 120, 180, 0.08)',
    linecolor: 'rgba(100, 120, 180, 0.15)',
    zerolinecolor: 'rgba(100, 120, 180, 0.1)',
    tickfont: { size: 10, family: 'JetBrains Mono, monospace' },
    exponentformat: 'e',
  },
  hovermode: 'x unified',
  hoverlabel: {
    bgcolor: 'rgba(15, 22, 41, 0.95)',
    bordercolor: 'rgba(100, 140, 255, 0.3)',
    font: { family: 'Inter, sans-serif', size: 12, color: '#e8ecf4' },
  },
}

const plotlyConfig = {
  displayModeBar: true,
  modeBarButtonsToRemove: ['select2d', 'lasso2d', 'autoScale2d'],
  displaylogo: false,
  responsive: true,
}

function DualLightCurve() {
  const data = mockLightCurveData

  const softXrayTrace = useMemo(() => ({
    x: data.timestamps,
    y: data.softXray,
    type: 'scattergl',
    mode: 'lines',
    name: 'Soft X-ray (1–8 Å)',
    line: {
      color: '#ff9100',
      width: 1.5,
      shape: 'spline',
    },
    fill: 'tozeroy',
    fillcolor: 'rgba(255, 145, 0, 0.06)',
  }), [data])

  const hardXrayTrace = useMemo(() => ({
    x: data.timestamps,
    y: data.hardXray,
    type: 'scattergl',
    mode: 'lines',
    name: 'Hard X-ray (0.5–4 Å)',
    line: {
      color: '#448aff',
      width: 1.5,
      shape: 'spline',
    },
    fill: 'tozeroy',
    fillcolor: 'rgba(68, 138, 255, 0.06)',
  }), [data])

  // Flare class threshold lines for soft X-ray
  const thresholdShapes = [
    { y: 1e-7, label: 'A', color: 'rgba(79, 195, 247, 0.3)' },
    { y: 1e-6, label: 'B', color: 'rgba(79, 195, 247, 0.3)' },
    { y: 1e-5, label: 'C', color: 'rgba(129, 199, 132, 0.3)' },
    { y: 1e-4, label: 'M', color: 'rgba(255, 183, 77, 0.3)' },
    { y: 1e-3, label: 'X', color: 'rgba(239, 83, 80, 0.3)' },
  ]

  const softLayout = {
    ...plotlyLayout,
    title: {
      text: 'Soft X-ray Flux (GOES 1–8 Å)',
      font: { size: 13, color: '#e8ecf4', family: 'Inter, sans-serif' },
      x: 0.02,
      xanchor: 'left',
    },
    yaxis: {
      ...plotlyLayout.yaxis,
      type: 'log',
      title: { text: 'W/m²', font: { size: 10 }, standoff: 10 },
      range: [-8, -3],
    },
    xaxis: {
      ...plotlyLayout.xaxis,
      title: '',
    },
    shapes: thresholdShapes.map((t) => ({
      type: 'line',
      x0: 0,
      x1: 1,
      y0: t.y,
      y1: t.y,
      xref: 'paper',
      yref: 'y',
      line: { color: t.color, width: 1, dash: 'dot' },
    })),
    annotations: thresholdShapes.map((t) => ({
      x: 1.02,
      y: Math.log10(t.y),
      xref: 'paper',
      yref: 'y',
      text: t.label,
      showarrow: false,
      font: { size: 10, color: t.color.replace('0.3', '0.7'), family: 'JetBrains Mono, monospace' },
    })),
    height: 260,
  }

  const hardLayout = {
    ...plotlyLayout,
    title: {
      text: 'Hard X-ray Flux (GOES 0.5–4 Å)',
      font: { size: 13, color: '#e8ecf4', family: 'Inter, sans-serif' },
      x: 0.02,
      xanchor: 'left',
    },
    yaxis: {
      ...plotlyLayout.yaxis,
      type: 'log',
      title: { text: 'W/m²', font: { size: 10 }, standoff: 10 },
    },
    xaxis: {
      ...plotlyLayout.xaxis,
      title: { text: 'Time (UTC)', font: { size: 10 }, standoff: 5 },
    },
    height: 240,
  }

  return (
    <div className="dual-lightcurve">
      <div className="lightcurve-card glass-card">
        <Plot
          data={[softXrayTrace]}
          layout={softLayout}
          config={plotlyConfig}
          useResizeHandler
          style={{ width: '100%', height: '260px' }}
        />
      </div>
      <div className="lightcurve-card glass-card">
        <Plot
          data={[hardXrayTrace]}
          layout={hardLayout}
          config={plotlyConfig}
          useResizeHandler
          style={{ width: '100%', height: '240px' }}
        />
      </div>
    </div>
  )
}

export default DualLightCurve
