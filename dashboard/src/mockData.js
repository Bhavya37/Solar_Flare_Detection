/* ===== FlareCast Dashboard — Mock Data Layer ===== */
/* Replace these with fetch() calls to http://localhost:8000 when backend is ready */

// Generate time series data for light curves
function generateTimeSeries(hours = 6, intervalMinutes = 1) {
  const now = new Date();
  const points = [];
  const totalPoints = (hours * 60) / intervalMinutes;

  for (let i = 0; i < totalPoints; i++) {
    const t = new Date(now.getTime() - (totalPoints - i) * intervalMinutes * 60000);
    points.push(t.toISOString());
  }
  return points;
}

function generateFlux(times, base, noiseScale, flarePositions = []) {
  return times.map((_, i) => {
    let val = base + (Math.random() - 0.5) * noiseScale;
    // Add flare signatures
    for (const fp of flarePositions) {
      const dist = Math.abs(i - fp.pos);
      if (dist < fp.width) {
        const intensity = fp.peak * Math.exp(-0.5 * (dist / (fp.width / 3)) ** 2);
        val += intensity;
      }
    }
    return Math.max(val, base * 0.1);
  });
}

const timeLabels = generateTimeSeries(6, 1);

// Flare events in the data
const flareEvents = [
  { pos: 120, width: 30, peak: 5e-5 },
  { pos: 240, width: 20, peak: 2e-4 },
  { pos: 310, width: 15, peak: 8e-5 },
];

export const mockLightCurveData = {
  timestamps: timeLabels,
  softXray: generateFlux(timeLabels, 1e-6, 3e-7, flareEvents),
  hardXray: generateFlux(timeLabels, 5e-8, 2e-8, flareEvents.map(f => ({
    ...f,
    peak: f.peak * 0.3,
    pos: f.pos + 2 // Hard X-ray leads soft X-ray (Neupert effect)
  }))),
};

export const mockAlertData = {
  level: 'WARNING', // NOMINAL, WATCH, WARNING, ALERT
  message: 'M2.3 class flare predicted within 45 minutes',
  predictedClass: 'M2.3',
  confidence: 0.78,
  leadTimeMinutes: 45,
  timestamp: new Date().toISOString(),
};

export const mockClassificationData = {
  B: 0.12,
  C: 0.31,
  M: 0.45,
  X: 0.12,
};

export const mockTradeoffData = {
  leadTimes: [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60],
  precision: [0.95, 0.93, 0.90, 0.87, 0.83, 0.79, 0.74, 0.69, 0.63, 0.57, 0.50, 0.43],
  recall: [0.40, 0.48, 0.55, 0.62, 0.68, 0.73, 0.77, 0.80, 0.82, 0.84, 0.85, 0.86],
  f1: [0.56, 0.63, 0.68, 0.73, 0.75, 0.76, 0.76, 0.74, 0.72, 0.68, 0.63, 0.57],
  currentOperatingPoint: { leadTime: 30, precision: 0.79, recall: 0.73 },
};

export const mockValidationData = {
  neupertEffect: {
    verified: true,
    correlation: 0.87,
    description: 'Hard X-ray time derivative correlates with soft X-ray flux profile — Neupert effect confirmed in 87% of detected events.',
    sampleSize: 142,
  },
  crossValidation: {
    accuracy: 0.82,
    precision: 0.79,
    recall: 0.73,
    f1Score: 0.76,
    auc: 0.89,
    method: '5-fold stratified cross-validation',
    testPeriod: 'Jan 2023 – Dec 2024',
  },
  externalValidation: {
    goesAgreement: 0.84,
    noaaComparison: 0.76,
    swpcCorrelation: 0.71,
  },
};

export const mockLimitations = [
  {
    id: 1,
    title: 'Training Data Bias',
    severity: 'high',
    description: 'Model trained primarily on Solar Cycle 24–25 data. Performance on extreme events (X10+) is not validated due to insufficient historical samples.',
  },
  {
    id: 2,
    title: 'Temporal Resolution',
    severity: 'medium',
    description: 'GOES XRS data at 1-minute cadence limits detection of sub-minute impulsive phase dynamics.',
  },
  {
    id: 3,
    title: 'No Multi-wavelength Input',
    severity: 'medium',
    description: 'Current model uses X-ray data only. EUV, radio, and magnetogram data could significantly improve predictions.',
  },
  {
    id: 4,
    title: 'Class Imbalance',
    severity: 'high',
    description: 'X-class flares represent <1% of training data. Oversampling techniques partially address this but may introduce artifacts.',
  },
  {
    id: 5,
    title: 'Lead Time vs Accuracy Tradeoff',
    severity: 'medium',
    description: 'Prediction accuracy degrades significantly beyond 30-minute lead times. Real-time monitoring recommended for critical applications.',
  },
  {
    id: 6,
    title: 'No CME Prediction',
    severity: 'low',
    description: 'This system predicts flare class only — coronal mass ejection (CME) association is not modeled.',
  },
  {
    id: 7,
    title: 'Prototype Status',
    severity: 'high',
    description: 'This is a research prototype. Not validated for operational space weather forecasting. Should not be used as sole decision-making tool.',
  },
];

export const mockEventTable = [
  { id: 1, timestamp: '2026-06-26T19:45:00Z', class: 'M2.3', confidence: 0.78, leadTime: 45, status: 'predicted', peakFlux: 2.3e-5 },
  { id: 2, timestamp: '2026-06-26T18:20:00Z', class: 'C4.1', confidence: 0.91, leadTime: 32, status: 'confirmed', peakFlux: 4.1e-6 },
  { id: 3, timestamp: '2026-06-26T16:55:00Z', class: 'C1.7', confidence: 0.85, leadTime: 28, status: 'confirmed', peakFlux: 1.7e-6 },
  { id: 4, timestamp: '2026-06-26T15:10:00Z', class: 'B8.2', confidence: 0.93, leadTime: 22, status: 'confirmed', peakFlux: 8.2e-7 },
  { id: 5, timestamp: '2026-06-26T13:30:00Z', class: 'M1.1', confidence: 0.72, leadTime: 38, status: 'missed', peakFlux: 1.1e-5 },
  { id: 6, timestamp: '2026-06-26T11:05:00Z', class: 'C2.5', confidence: 0.88, leadTime: 25, status: 'confirmed', peakFlux: 2.5e-6 },
  { id: 7, timestamp: '2026-06-26T09:40:00Z', class: 'X1.2', confidence: 0.65, leadTime: 52, status: 'confirmed', peakFlux: 1.2e-4 },
  { id: 8, timestamp: '2026-06-26T07:15:00Z', class: 'C7.8', confidence: 0.82, leadTime: 30, status: 'confirmed', peakFlux: 7.8e-6 },
];

export const mockPerformanceMetrics = {
  totalPredictions: 1247,
  truePositives: 198,
  falsePositives: 53,
  trueNegatives: 934,
  falseNegatives: 62,
  avgLeadTime: 28.4,
  medianLeadTime: 25,
  uptimeHours: 2184,
  lastCalibration: '2026-06-20T08:00:00Z',
  modelVersion: 'v0.4.2-alpha',
  dataSource: 'GOES-16/17 XRS',
};
