import { useState, useEffect } from 'react'
import { mockClassificationData } from '../mockData'
import './ClassificationBars.css'

function ClassificationBars() {
  const [probs, setProbs] = useState(mockClassificationData)
  const [animated, setAnimated] = useState(false)

  useEffect(() => {
    // Trigger animation after mount
    const timer = setTimeout(() => setAnimated(true), 100)
    return () => clearTimeout(timer)
  }, [])

  // Simulate live updates
  useEffect(() => {
    const interval = setInterval(() => {
      setProbs((prev) => {
        const noise = () => (Math.random() - 0.5) * 0.03
        const raw = {
          B: Math.max(0, Math.min(1, prev.B + noise())),
          C: Math.max(0, Math.min(1, prev.C + noise())),
          M: Math.max(0, Math.min(1, prev.M + noise())),
          X: Math.max(0, Math.min(1, prev.X + noise())),
        }
        // Normalize
        const total = raw.B + raw.C + raw.M + raw.X
        return {
          B: raw.B / total,
          C: raw.C / total,
          M: raw.M / total,
          X: raw.X / total,
        }
      })
    }, 2000)
    return () => clearInterval(interval)
  }, [])

  const classes = [
    { key: 'B', label: 'B-class', color: 'var(--class-b)', desc: 'Minor' },
    { key: 'C', label: 'C-class', color: 'var(--class-c)', desc: 'Moderate' },
    { key: 'M', label: 'M-class', color: 'var(--class-m)', desc: 'Strong' },
    { key: 'X', label: 'X-class', color: 'var(--class-x)', desc: 'Extreme' },
  ]

  const maxProb = Math.max(...Object.values(probs))
  const predictedClass = Object.entries(probs).reduce((a, b) =>
    b[1] > a[1] ? b : a
  )[0]

  return (
    <div className="classification-bars glass-card">
      <div className="section-title">Flare Classification</div>

      <div className="classification-predicted">
        <span className="predicted-label">Most Likely</span>
        <span
          className="predicted-class mono"
          style={{ color: classes.find((c) => c.key === predictedClass)?.color }}
        >
          {predictedClass}-class
        </span>
        <span className="predicted-prob mono">
          {(probs[predictedClass] * 100).toFixed(1)}%
        </span>
      </div>

      <div className="bars-container">
        {classes.map((cls, i) => {
          const prob = probs[cls.key]
          const isMax = prob === maxProb
          return (
            <div
              key={cls.key}
              className={`bar-row ${isMax ? 'bar-active' : ''}`}
              style={{ animationDelay: `${i * 0.1}s` }}
            >
              <div className="bar-header">
                <div className="bar-label">
                  <span
                    className="bar-class-letter mono"
                    style={{ color: cls.color }}
                  >
                    {cls.key}
                  </span>
                  <span className="bar-class-desc">{cls.desc}</span>
                </div>
                <span className="bar-value mono" style={{ color: cls.color }}>
                  {(prob * 100).toFixed(1)}%
                </span>
              </div>
              <div className="bar-track">
                <div
                  className="bar-fill"
                  style={{
                    width: animated ? `${prob * 100}%` : '0%',
                    background: `linear-gradient(90deg, ${cls.color}dd, ${cls.color}88)`,
                    boxShadow: isMax
                      ? `0 0 12px ${cls.color}44, 0 0 4px ${cls.color}66`
                      : 'none',
                  }}
                />
              </div>
            </div>
          )
        })}
      </div>

      <div className="classification-footer">
        <div className="footer-item">
          <span className="footer-label">Update Rate</span>
          <span className="footer-value mono">2s</span>
        </div>
        <div className="footer-item">
          <span className="footer-label">Model</span>
          <span className="footer-value mono">v0.4.2</span>
        </div>
      </div>
    </div>
  )
}

export default ClassificationBars
