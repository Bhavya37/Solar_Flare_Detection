import { useState, useEffect } from 'react'
import { mockAlertData } from '../mockData'
import './AlertBanner.css'

function AlertBanner() {
  const [alert, setAlert] = useState(mockAlertData)
  const [countdown, setCountdown] = useState(alert.leadTimeMinutes * 60)

  useEffect(() => {
    const timer = setInterval(() => {
      setCountdown((prev) => Math.max(0, prev - 1))
    }, 1000)
    return () => clearInterval(timer)
  }, [])

  const formatCountdown = (seconds) => {
    const m = Math.floor(seconds / 60)
    const s = seconds % 60
    return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`
  }

  const levelConfig = {
    NOMINAL: {
      color: 'var(--alert-nominal)',
      bg: 'var(--alert-nominal-bg)',
      label: 'NOMINAL',
      borderColor: 'rgba(0, 230, 118, 0.3)',
      glowColor: 'rgba(0, 230, 118, 0.15)',
    },
    WATCH: {
      color: 'var(--alert-watch)',
      bg: 'var(--alert-watch-bg)',
      label: 'WATCH',
      borderColor: 'rgba(255, 235, 59, 0.3)',
      glowColor: 'rgba(255, 235, 59, 0.15)',
    },
    WARNING: {
      color: 'var(--alert-warning)',
      bg: 'var(--alert-warning-bg)',
      label: 'WARNING',
      borderColor: 'rgba(255, 152, 0, 0.4)',
      glowColor: 'rgba(255, 152, 0, 0.2)',
    },
    ALERT: {
      color: 'var(--alert-alert)',
      bg: 'var(--alert-alert-bg)',
      label: 'ALERT',
      borderColor: 'rgba(255, 23, 68, 0.4)',
      glowColor: 'rgba(255, 23, 68, 0.2)',
    },
  }

  const config = levelConfig[alert.level] || levelConfig.NOMINAL

  return (
    <div
      className={`alert-banner alert-${alert.level.toLowerCase()}`}
      style={{
        '--alert-color': config.color,
        '--alert-bg': config.bg,
        '--alert-border': config.borderColor,
        '--alert-glow': config.glowColor,
      }}
    >
      <div className="alert-pulse-ring" />
      <div className="alert-content">
        <div className="alert-left">
          <div className="alert-status-badge">
            <span className="alert-dot" />
            <span className="alert-level-text">{config.label}</span>
          </div>
          <div className="alert-message">
            <span className="alert-class">{alert.predictedClass}</span>
            <span className="alert-desc">{alert.message}</span>
          </div>
        </div>
        <div className="alert-right">
          <div className="alert-metric">
            <span className="alert-metric-label">Confidence</span>
            <span className="alert-metric-value">{(alert.confidence * 100).toFixed(0)}%</span>
          </div>
          <div className="alert-countdown">
            <span className="alert-metric-label">Time to Event</span>
            <span className="alert-countdown-value mono">{formatCountdown(countdown)}</span>
          </div>
        </div>
      </div>
    </div>
  )
}

export default AlertBanner
