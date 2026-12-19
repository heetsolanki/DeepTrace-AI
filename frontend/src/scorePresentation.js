export const SCORE_BANDS = [
  {
    max: 0.2,
    inclusive: true,
    color: '#4ADE80',
    printColor: '#15803D',
    printBg: '#ECFDF5',
    tone: 'auth-strong',
    signal: 'Strong authenticity signal',
    shortLabel: '0.00–0.20',
  },
  {
    max: 0.4,
    inclusive: true,
    color: '#A3E635',
    printColor: '#4D7C0F',
    printBg: '#F7FEE7',
    tone: 'auth-moderate',
    signal: 'Moderate authenticity signal',
    shortLabel: '0.20–0.40',
  },
  {
    max: 0.6,
    inclusive: false,
    color: '#FACC15',
    printColor: '#B45309',
    printBg: '#FFFBEB',
    tone: 'boundary',
    signal: 'Near decision boundary',
    shortLabel: '0.40–0.60',
  },
  {
    max: 0.8,
    inclusive: false,
    color: '#FB923C',
    printColor: '#C2410C',
    printBg: '#FFF7ED',
    tone: 'manip-moderate',
    signal: 'Moderate manipulation signal',
    shortLabel: '0.60–0.80',
  },
  {
    max: 1.0,
    inclusive: true,
    color: '#F87171',
    printColor: '#B91C1C',
    printBg: '#FEF2F2',
    tone: 'manip-strong',
    signal: 'Strong manipulation signal',
    shortLabel: '0.80–1.00',
  },
]

export function isValidUnitScore(value) {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1
}

export function getScorePresentation(value) {
  if (!isValidUnitScore(value)) {
    return {
      valid: false,
      value: null,
      formatted: 'Unavailable',
      percent: null,
      color: '#94A3B8',
      printColor: '#475569',
      printBg: '#F1F5F9',
      tone: 'unavailable',
      signal: 'Score unavailable',
    }
  }

  for (const band of SCORE_BANDS) {
    const matches = band.inclusive ? value <= band.max : value < band.max
    if (matches) {
      return {
        valid: true,
        value,
        formatted: value.toFixed(3),
        percent: Math.round(value * 1000) / 10,
        color: band.color,
        printColor: band.printColor,
        printBg: band.printBg,
        tone: band.tone,
        signal: band.signal,
      }
    }
  }

  const last = SCORE_BANDS[SCORE_BANDS.length - 1]
  return {
    valid: true,
    value,
    formatted: value.toFixed(3),
    percent: 100,
    color: last.color,
    printColor: last.printColor,
    printBg: last.printBg,
    tone: last.tone,
    signal: last.signal,
  }
}

export function getCoveragePresentation(coverage) {
  if (!isValidUnitScore(coverage)) {
    return {
      valid: false,
      percent: 0,
      formatted: 'Unavailable',
      color: '#94A3B8',
      printColor: '#475569',
      tone: 'unavailable',
      label: 'Unavailable',
    }
  }

  const percent = Math.round(coverage * 1000) / 10
  const formatted = `${percent.toFixed(1)}%`

  if (coverage < 0.25) {
    return { valid: true, percent, formatted, color: '#F87171', printColor: '#B91C1C', tone: 'low', label: 'Low (<25%)' }
  }
  if (coverage < 0.5) {
    return { valid: true, percent, formatted, color: '#FBBF24', printColor: '#B45309', tone: 'limited', label: 'Limited (25%–50%)' }
  }
  if (coverage < 0.75) {
    return { valid: true, percent, formatted, color: '#61E4C7', printColor: '#0F766E', tone: 'partial', label: 'Moderate (50%–75%)' }
  }
  return { valid: true, percent, formatted, color: '#4ADE80', printColor: '#15803D', tone: 'high', label: 'High (75%+)' }
}
