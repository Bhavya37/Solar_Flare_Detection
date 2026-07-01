import { useState, useEffect } from 'react'
import './App.css'
import AlertBanner from './components/AlertBanner'
import DualLightCurve from './components/DualLightCurve'
import ClassificationBars from './components/ClassificationBars'
import EventTable from './components/EventTable'
import TradeoffCurve from './components/TradeoffCurve'
import ValidationPanel from './components/ValidationPanel'
import LimitationsPanel from './components/LimitationsPanel'
import PerformanceMetrics from './components/PerformanceMetrics'

function App() {
  const [activeTab, setActiveTab] = useState('monitor')
  const [currentTime, setCurrentTime] = useState(new Date())

  useEffect(() => {
    const timer = setInterval(() => setCurrentTime(new Date()), 1000)
    return () => clearInterval(timer)
  }, [])

  const formatTime = (date) => {
    return date.toLocaleTimeString('en-US', {
      hour12: false,
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    })
  }

  const formatDate = (date) => {
    return date.toLocaleDateString('en-US', {
      year: 'numeric',
      month: 'short',
      day: 'numeric',
    })
  }

  const tabs = [
    { id: 'monitor', label: 'Monitor', icon: '◉' },
    { id: 'analysis', label: 'Analysis', icon: '◈' },
    { id: 'transparency', label: 'Transparency', icon: '◇' },
  ]

  return (
    <div className="app">
      {/* Header */}
      <header className="header">
        <div className="header-left">
          <div className="logo">
            <div className="logo-icon" />
            <div className="logo-text">
              <h1>FlareCast</h1>
              <span className="subtitle">Solar Flare Prediction System</span>
            </div>
          </div>
        </div>
        <div className="header-right">
          <div className="status-indicator">
            <span className="status-dot" />
            <span>LIVE — GOES-16 XRS</span>
          </div>
          <div className="clock">
            <span>{formatDate(currentTime)}</span>
            {' '}
            <span style={{ color: 'var(--text-primary)', fontWeight: 600 }}>
              {formatTime(currentTime)}
            </span>
            {' '}
            <span style={{ fontSize: '0.7rem', opacity: 0.6 }}>UTC+5:30</span>
          </div>
        </div>
      </header>

      {/* Navigation */}
      <nav className="nav-tabs">
        {tabs.map((tab) => (
          <button
            key={tab.id}
            className={`nav-tab ${activeTab === tab.id ? 'active' : ''}`}
            onClick={() => setActiveTab(tab.id)}
          >
            <span className="nav-tab-icon">{tab.icon}</span>
            {tab.label}
          </button>
        ))}
      </nav>

      {/* Content */}
      <main className="content" key={activeTab}>
        {activeTab === 'monitor' && (
          <div className="monitor-grid">
            <AlertBanner />
            <div className="monitor-top">
              <div className="monitor-charts">
                <DualLightCurve />
              </div>
              <ClassificationBars />
            </div>
            <EventTable />
          </div>
        )}

        {activeTab === 'analysis' && (
          <div className="analysis-grid">
            <TradeoffCurve />
            <ValidationPanel />
          </div>
        )}

        {activeTab === 'transparency' && (
          <div className="transparency-grid">
            <LimitationsPanel />
            <PerformanceMetrics />
          </div>
        )}
      </main>

      {/* Footer */}
      <footer className="footer">
        FlareCast v0.4.2-alpha — Research Prototype — Not for operational use
        &nbsp;|&nbsp; Data: NOAA GOES XRS &nbsp;|&nbsp;
        Built for ISRO Space Weather Challenge 2026
      </footer>
    </div>
  )
}

export default App
