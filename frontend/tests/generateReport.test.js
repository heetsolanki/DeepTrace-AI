import { describe, expect, it, vi } from 'vitest'
import zlib from 'node:zlib'
import { jsPDF } from 'jspdf'
import {
  buildReportFilename,
  generatePdfReport,
  REPORT_DISCLAIMER,
} from '../src/utils/generateReport'
import { image, video } from './fixtures'

function extractPdfText(arrayBuffer) {
  const bytes = Buffer.from(arrayBuffer)
  const raw = bytes.toString('latin1')
  const chunks = [raw]
  const streamRegex = /stream\r?\n([\s\S]*?)\r?\nendstream/g
  let match
  while ((match = streamRegex.exec(raw)) !== null) {
    const startOffset = match.index + match[0].indexOf(match[1])
    const streamSlice = bytes.subarray(startOffset, startOffset + match[1].length)
    try {
      chunks.push(zlib.inflateSync(streamSlice).toString('latin1'))
    } catch {
      // Non-flate or image stream; ignore
    }
  }
  return chunks.join('\n')
}

describe('buildReportFilename', () => {
  it('formats and sanitizes image and video report filenames', () => {
    expect(buildReportFilename({
      mode: 'image',
      reportId: 'DT-AB12CD34',
      completedAt: '2026-12-19T05:30:00.000Z',
    })).toBe('DeepTrace_AI_Image_Report_2026-12-19_DT-AB12CD34.pdf')

    expect(buildReportFilename({
      mode: 'video',
      reportId: '../bad:id*name?',
      completedAt: '2026-12-19T05:30:00.000Z',
    })).toBe('DeepTrace_AI_Video_Report_2026-12-19_bad-id-name.pdf')
  })
})

describe('generatePdfReport', () => {
  it('generates a valid selectable-text image PDF report with required fields and disclaimer', async () => {
    const saveMock = vi.fn()
    const file = new File(['x'.repeat(2048)], 'portrait_check.png', { type: 'image/png' })
    const out = await generatePdfReport({
      mode: 'image',
      file,
      result: { ...image, warning_codes: ['no_face_detected'] },
      reportMeta: { reportId: 'DT-IMG12345', completedAt: '2026-12-19T06:00:00.000Z' },
      thumbnail: null,
      download: true,
      saveFn: saveMock,
    })

    expect(saveMock).toHaveBeenCalledWith(expect.anything(), 'DeepTrace_AI_Image_Report_2026-12-19_DT-IMG12345.pdf')
    expect(out.filename).toBe('DeepTrace_AI_Image_Report_2026-12-19_DT-IMG12345.pdf')
    expect(out.pageCount).toBe(1)

    const pdfText = extractPdfText(out.arrayBuffer)
    expect(pdfText.startsWith('%PDF-')).toBe(true)
    expect(pdfText).toContain('Media Analysis Report')
    expect(pdfText).toContain('DT-IMG12345')
    expect(pdfText).toContain('portrait_check.png')
    expect(pdfText).toContain('Possible signs of AI or editing')
    expect(pdfText).toContain('0.720')
    expect(pdfText).toContain('0.310')
    expect(pdfText).toContain('Views disagree')
    expect(pdfText).toContain('No face detected in the image.')
    expect(pdfText).toContain('Page 1 of 1')
    expect(pdfText).toContain('conclusive evidence of media authenticity')
    expect(pdfText).toContain('older AI generators')
  })

  it('generates a video PDF report including INCONCLUSIVE, thresholds, and frame diagnostics across pages', async () => {
    const file = new File(['v'.repeat(4096)], 'clip_test.mp4', { type: 'video/mp4' })
    const out = await generatePdfReport({
      mode: 'video',
      file,
      result: video,
      reportMeta: { reportId: 'DT-VID99999', completedAt: '2026-12-19T06:15:00.000Z' },
      thumbnail: null,
      download: false,
    })

    const pdfText = extractPdfText(out.arrayBuffer)
    expect(out.filename).toBe('DeepTrace_AI_Video_Report_2026-12-19_DT-VID99999.pdf')
    expect(pdfText).toContain('Inconclusive')
    expect(pdfText).toContain(video.reason)
    expect(pdfText).toContain('0.800')
    expect(pdfText).toContain('0 of 16 analyzed')
    expect(pdfText).toContain('Score threshold: 0.5')
    expect(pdfText).toContain('Min face coverage: 0.25')
    expect(pdfText).toContain('No faces detected in the sampled frames.')
    expect(pdfText).toContain('Sampled Frame Diagnostics')
    expect(pdfText).toContain(REPORT_DISCLAIMER.slice(0, 48))
  })

  it('handles missing or invalid scores, missing metadata, and very long filenames without throwing', async () => {
    const longName = `${'very_long_forensic_clip_segment_'.repeat(7)}final_capture.mp4`
    const file = new File(['v'], longName, { type: '' })
    const sparseResult = {
      status: 'partial',
      model: null,
      device: undefined,
      verdict: 'INCONCLUSIVE',
      reason: '',
      scores: { mean_face_fake_score: Number.NaN, mean_full_image_fake_score: 1.5 },
      frame_statistics: { face_coverage: -0.2 },
      metadata: {},
      frames: [],
      warning_codes: [],
    }
    const out = await generatePdfReport({
      mode: 'video',
      file,
      result: sparseResult,
      reportMeta: { reportId: 'DT-SPARSE01', completedAt: '2026-12-19T07:00:00.000Z' },
      thumbnail: null,
      download: false,
    })

    const pdfText = extractPdfText(out.arrayBuffer)
    expect(out.pageCount).toBeGreaterThanOrEqual(1)
    expect(pdfText).toContain('Unavailable')
    expect(pdfText).toContain('DT-SPARSE01')
    expect(pdfText).toContain('very_long_forensic_clip_segment_')
  })
})
