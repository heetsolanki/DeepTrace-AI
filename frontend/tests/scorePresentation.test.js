import { describe, expect, it } from 'vitest'
import { getCoveragePresentation, getScorePresentation } from '../src/scorePresentation'

describe('getScorePresentation thresholds and safety', () => {
  it.each([
    [0.0, '#4ADE80', 'auth-strong', 'Strong authenticity signal', '0.000'],
    [0.2, '#4ADE80', 'auth-strong', 'Strong authenticity signal', '0.200'],
    [0.2001, '#A3E635', 'auth-moderate', 'Moderate authenticity signal', '0.200'],
    [0.4, '#A3E635', 'auth-moderate', 'Moderate authenticity signal', '0.400'],
    [0.4001, '#FACC15', 'boundary', 'Near decision boundary', '0.400'],
    [0.5999, '#FACC15', 'boundary', 'Near decision boundary', '0.600'],
    [0.6, '#FB923C', 'manip-moderate', 'Moderate manipulation signal', '0.600'],
    [0.7999, '#FB923C', 'manip-moderate', 'Moderate manipulation signal', '0.800'],
    [0.8, '#F87171', 'manip-strong', 'Strong manipulation signal', '0.800'],
    [1.0, '#F87171', 'manip-strong', 'Strong manipulation signal', '1.000'],
  ])('maps %s cleanly to %s (%s)', (score, color, tone, signal, formatted) => {
    const res = getScorePresentation(score)
    expect(res.valid).toBe(true)
    expect(res.color).toBe(color)
    expect(res.tone).toBe(tone)
    expect(res.signal).toBe(signal)
    expect(res.formatted).toBe(formatted)
  })

  it.each([null, undefined, NaN, Infinity, -Infinity, -0.01, 1.01, '0.5', false])(
    'handles missing or invalid score %p gracefully',
    bad => {
      const res = getScorePresentation(bad)
      expect(res.valid).toBe(false)
      expect(res.formatted).toBe('Unavailable')
      expect(res.percent).toBeNull()
      expect(res.tone).toBe('unavailable')
      expect(res.signal).toBe('Score unavailable')
    }
  )
})

describe('getCoveragePresentation thresholds and safety', () => {
  it.each([
    [0.0, '#F87171', 'low', '0.0%'],
    [0.249, '#F87171', 'low', '24.9%'],
    [0.25, '#FBBF24', 'limited', '25.0%'],
    [0.499, '#FBBF24', 'limited', '49.9%'],
    [0.5, '#61E4C7', 'partial', '50.0%'],
    [0.749, '#61E4C7', 'partial', '74.9%'],
    [0.75, '#4ADE80', 'high', '75.0%'],
    [1.0, '#4ADE80', 'high', '100.0%'],
  ])('maps coverage %s to %s (%s)', (cov, color, tone, formatted) => {
    const res = getCoveragePresentation(cov)
    expect(res.valid).toBe(true)
    expect(res.color).toBe(color)
    expect(res.tone).toBe(tone)
    expect(res.formatted).toBe(formatted)
  })

  it.each([null, undefined, NaN, -0.1, 1.2])('handles invalid coverage %p gracefully', bad => {
    const res = getCoveragePresentation(bad)
    expect(res.valid).toBe(false)
    expect(res.formatted).toBe('Unavailable')
    expect(res.tone).toBe('unavailable')
  })
})
