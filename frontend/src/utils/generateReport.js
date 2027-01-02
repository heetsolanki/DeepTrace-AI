import { jsPDF } from 'jspdf'
import autoTable from 'jspdf-autotable'
import { getCoveragePresentation, getScorePresentation, SCORE_BANDS } from '../scorePresentation.js'
import { fileSize } from '../upload.js'

export const REPORT_DISCLAIMER =
  'This report contains experimental AI-based media screening results. Model scores are uncalibrated and may be affected by compression, image quality, face visibility and dataset limitations. These results do not constitute conclusive evidence of media authenticity or manipulation. The model was trained on a small set of older AI generators. A low score does not show that an image is genuine.'

export const SCORE_SCALE_EXPLANATION =
  'Fake-class scores are uncalibrated softmax model outputs on a 0.000-1.000 scale (0.00-0.20 very low match with known fakes; >0.20-0.40 low match; >0.40-<0.60 too close to call; 0.60-<0.80 some match; 0.80-1.00 high match with known fakes). They are not calibrated confidence values or verified probabilities of authenticity.'

const WARNING_TEXT = {
  no_face_detected: 'No face detected in the image.',
  no_faces_detected: 'No faces detected in the sampled frames.',
  face_detection_unavailable: 'Face detection was unavailable.',
  face_inference_failed: 'Some face scores could not be computed.',
  invalid_face_prediction: 'A face score could not be used.',
  insufficient_face_coverage: 'Too few frames had usable face scores.',
  partial_face_coverage: 'Only some frames contained a face.',
  partial_video_decode: 'Some requested frames could not be decoded.',
  frame_timestamps_unavailable: 'Reliable frame timestamps are unavailable.',
}

const VERDICT_LABELS = {
  LIKELY_AUTHENTIC: 'No clear signs of face manipulation',
  POTENTIALLY_MANIPULATED: 'Possible face manipulation',
  INCONCLUSIVE: 'Inconclusive',
}

const FACE_STATUS_LABELS = {
  detected: 'Largest face detected',
  no_face: 'No face detected',
  unavailable: 'Face detection unavailable',
}

const COLORS = {
  navy: [15, 23, 42],
  slate: [51, 65, 85],
  muted: [100, 116, 139],
  border: [203, 213, 225],
  softBg: [248, 250, 252],
  teal: [15, 118, 110],
  tealAccent: [13, 148, 136],
  amberBorder: [180, 83, 9],
  amberBg: [255, 251, 235],
  greenBorder: [21, 128, 61],
  greenBg: [236, 253, 245],
  redBorder: [185, 28, 28],
  redBg: [254, 242, 242],
}

const MARGIN_X = 15
const PAGE_WIDTH = 210
const PAGE_HEIGHT = 297
const CONTENT_WIDTH = PAGE_WIDTH - MARGIN_X * 2
const FOOTER_SAFE_Y = PAGE_HEIGHT - 17
const MAX_THUMB_BYTES = 180_000

function hexToRgb(hex) {
  const clean = String(hex || '').replace('#', '')
  if (clean.length !== 6) return COLORS.slate
  return [
    parseInt(clean.slice(0, 2), 16),
    parseInt(clean.slice(2, 4), 16),
    parseInt(clean.slice(4, 6), 16),
  ]
}

function pdfSafeText(value) {
  if (value === null || value === undefined || value === '') return 'Unavailable'
  return String(value)
    .replaceAll('\u2265', '>=')
    .replaceAll('\u2264', '<=')
    .replaceAll('\u2014', '-')
    .replaceAll('\u2013', '-')
    .replaceAll('\u2026', '...')
}

function sanitizeSegment(value, fallback) {
  const clean = String(value || '')
    .trim()
    .replace(/[^A-Za-z0-9_-]+/g, '-')
    .replace(/^-+|-+$/g, '')
  return clean || fallback
}

export function buildReportFilename({ mode, reportId, completedAt }) {
  const modeLabel = mode === 'video' ? 'Video' : 'Image'
  const isoDate = typeof completedAt === 'string' && /^\d{4}-\d{2}-\d{2}/.test(completedAt)
    ? completedAt.slice(0, 10)
    : new Date().toISOString().slice(0, 10)
  const safeDate = sanitizeSegment(isoDate, 'date')
  const safeId = sanitizeSegment(reportId, 'REPORT')
  return `DeepTrace_AI_${modeLabel}_Report_${safeDate}_${safeId}.pdf`
}

function formatCompletedTimestamp(completedAt) {
  if (!completedAt) return 'Unavailable'
  const date = new Date(completedAt)
  if (Number.isNaN(date.getTime())) return pdfSafeText(completedAt)
  return `${date.toISOString().slice(0, 19).replace('T', ' ')} UTC`
}

function imageLabel(prediction) {
  if (prediction === 'fake') return 'Possible signs of AI or editing'
  if (prediction === 'real') return 'No known AI traces found'
  return 'Unavailable'
}

function drawLogoMark(doc, x, y, size = 8) {
  const cx = x + size / 2
  const cy = y + size / 2
  const s = size / 24
  doc.setDrawColor(...COLORS.tealAccent)
  doc.setLineWidth(0.55)
  const outer = [
    [12, 2], [21, 7], [21, 17], [12, 22], [3, 17], [3, 7], [12, 2],
  ]
  for (let i = 0; i < outer.length - 1; i++) {
    doc.line(
      x + outer[i][0] * s,
      y + outer[i][1] * s,
      x + outer[i + 1][0] * s,
      y + outer[i + 1][1] * s
    )
  }
  const inner = [
    [7, 9], [12, 6], [17, 9], [17, 15], [12, 18], [7, 15], [7, 9],
  ]
  for (let i = 0; i < inner.length - 1; i++) {
    doc.line(
      x + inner[i][0] * s,
      y + inner[i][1] * s,
      x + inner[i + 1][0] * s,
      y + inner[i + 1][1] * s
    )
  }
  doc.line(cx, cy - 2 * s, cx, cy + 2 * s)
  doc.line(cx, cy + 2 * s, cx + 3 * s, cy)
}

function drawHeader(doc, { reportId, completedAt, isContinuation = false }) {
  if (isContinuation) {
    drawLogoMark(doc, MARGIN_X, 9.5, 6.5)
    doc.setFont('helvetica', 'bold')
    doc.setFontSize(10)
    doc.setTextColor(...COLORS.navy)
    doc.text('DeepTrace', MARGIN_X + 8.5, 13.8)
    const w = doc.getTextWidth('DeepTrace ')
    doc.setTextColor(...COLORS.teal)
    doc.text('AI', MARGIN_X + 8.5 + w, 13.8)

    doc.setFont('helvetica', 'normal')
    doc.setFontSize(8.5)
    doc.setTextColor(...COLORS.muted)
    doc.text(`Media Analysis Report  |  ID: ${reportId}`, PAGE_WIDTH - MARGIN_X, 13.8, { align: 'right' })

    doc.setDrawColor(...COLORS.tealAccent)
    doc.setLineWidth(0.35)
    doc.line(MARGIN_X, 17.5, PAGE_WIDTH - MARGIN_X, 17.5)
    return 24
  }

  drawLogoMark(doc, MARGIN_X, 13, 9.5)
  doc.setFont('helvetica', 'bold')
  doc.setFontSize(17)
  doc.setTextColor(...COLORS.navy)
  doc.text('DeepTrace', MARGIN_X + 12, 18.8)
  const dtWidth = doc.getTextWidth('DeepTrace ')
  doc.setTextColor(...COLORS.teal)
  doc.text('AI', MARGIN_X + 12 + dtWidth, 18.8)

  doc.setFont('helvetica', 'normal')
  doc.setFontSize(10)
  doc.setTextColor(...COLORS.slate)
  doc.text('Media Analysis Report', MARGIN_X + 12, 23.8)

  doc.setFont('helvetica', 'bold')
  doc.setFontSize(8.5)
  doc.setTextColor(...COLORS.navy)
  doc.text(`Report ID: ${reportId}`, PAGE_WIDTH - MARGIN_X, 17.5, { align: 'right' })
  doc.setFont('helvetica', 'normal')
  doc.setFontSize(8.5)
  doc.setTextColor(...COLORS.muted)
  doc.text(`Completed: ${formatCompletedTimestamp(completedAt)}`, PAGE_WIDTH - MARGIN_X, 22.5, { align: 'right' })

  doc.setDrawColor(...COLORS.tealAccent)
  doc.setLineWidth(0.6)
  doc.line(MARGIN_X, 26, PAGE_WIDTH - MARGIN_X, 26)
  return 30
}

function drawSectionHeading(doc, y, title) {
  let nextY = y
  if (nextY > FOOTER_SAFE_Y - 16) {
    doc.addPage()
    nextY = 24
  }
  doc.setFillColor(...COLORS.tealAccent)
  doc.rect(MARGIN_X, nextY, 2.2, 4.8, 'F')
  doc.setFont('helvetica', 'bold')
  doc.setFontSize(10.5)
  doc.setTextColor(...COLORS.navy)
  doc.text(pdfSafeText(title), MARGIN_X + 4.5, nextY + 3.8)
  return nextY + 6.5
}

function ensureSpace(doc, currentY, neededHeight) {
  if (currentY + neededHeight <= FOOTER_SAFE_Y) return currentY
  doc.addPage()
  return 24
}

async function canvasToThumbnail(drawSource, srcW, srcH) {
  if (typeof document === 'undefined' || !srcW || !srcH) return null
  const canvas = document.createElement('canvas')
  if (typeof canvas.getContext !== 'function') return null
  const ctx = canvas.getContext('2d')
  if (!ctx) return null

  const maxDim = 420
  const scale = Math.min(1, maxDim / Math.max(srcW, srcH))
  const width = Math.max(1, Math.round(srcW * scale))
  const height = Math.max(1, Math.round(srcH * scale))
  canvas.width = width
  canvas.height = height
  ctx.fillStyle = '#0a0f16'
  ctx.fillRect(0, 0, width, height)
  ctx.drawImage(drawSource, 0, 0, width, height)

  const dataUrl = canvas.toDataURL('image/jpeg', 0.82)
  if (!dataUrl || !dataUrl.startsWith('data:image/jpeg') || dataUrl.length > MAX_THUMB_BYTES * 1.4) {
    return null
  }
  return { dataUrl, format: 'JPEG', width, height }
}

export async function extractMediaThumbnail(file, mode) {
  if (!file || typeof URL === 'undefined' || typeof URL.createObjectURL !== 'function') {
    return null
  }
  let objectUrl = null
  try {
    objectUrl = URL.createObjectURL(file)
    if (mode === 'image') {
      if (typeof Image === 'undefined') return null
      return await new Promise(resolve => {
        const img = new Image()
        const timer = setTimeout(() => resolve(null), 1500)
        img.onload = async () => {
          clearTimeout(timer)
          try {
            resolve(await canvasToThumbnail(img, img.naturalWidth, img.naturalHeight))
          } catch {
            resolve(null)
          }
        }
        img.onerror = () => {
          clearTimeout(timer)
          resolve(null)
        }
        img.src = objectUrl
      })
    }

    if (mode === 'video') {
      if (typeof document === 'undefined') return null
      const video = document.createElement('video')
      video.muted = true
      video.playsInline = true
      video.preload = 'metadata'
      return await new Promise(resolve => {
        const timer = setTimeout(() => resolve(null), 1600)
        const captureFrame = async () => {
          clearTimeout(timer)
          try {
            resolve(await canvasToThumbnail(video, video.videoWidth, video.videoHeight))
          } catch {
            resolve(null)
          }
        }
        video.onloadeddata = () => {
          if (Number.isFinite(video.duration) && video.duration > 0.2) {
            video.onseeked = captureFrame
            try {
              video.currentTime = Math.min(0.5, video.duration / 4)
            } catch {
              captureFrame()
            }
          } else {
            captureFrame()
          }
        }
        video.onerror = () => {
          clearTimeout(timer)
          resolve(null)
        }
        video.src = objectUrl
      })
    }
    return null
  } catch {
    return null
  } finally {
    if (objectUrl && typeof URL.revokeObjectURL === 'function') {
      try {
        URL.revokeObjectURL(objectUrl)
      } catch {
        // Ignore cleanup failures
      }
    }
  }
}

function getVerdictTheme(mode, result) {
  if (mode === 'video') {
    const verdict = result?.verdict
    if (verdict === 'INCONCLUSIVE') {
      return {
        label: VERDICT_LABELS.INCONCLUSIVE,
        tone: 'inconclusive',
        border: COLORS.amberBorder,
        bg: COLORS.amberBg,
        text: COLORS.amberBorder,
      }
    }
    if (verdict === 'POTENTIALLY_MANIPULATED') {
      return {
        label: VERDICT_LABELS.POTENTIALLY_MANIPULATED,
        tone: 'manipulated',
        border: COLORS.redBorder,
        bg: COLORS.redBg,
        text: COLORS.redBorder,
      }
    }
    if (verdict === 'LIKELY_AUTHENTIC') {
      return {
        label: VERDICT_LABELS.LIKELY_AUTHENTIC,
        tone: 'authentic',
        border: COLORS.greenBorder,
        bg: COLORS.greenBg,
        text: COLORS.greenBorder,
      }
    }
    return {
      label: 'Unavailable',
      tone: 'unavailable',
      border: COLORS.border,
      bg: COLORS.softBg,
      text: COLORS.slate,
    }
  }

  const pred = result?.full_image?.prediction
  if (pred === 'fake') {
    return {
      label: imageLabel('fake'),
      tone: 'manipulated',
      border: COLORS.redBorder,
      bg: COLORS.redBg,
      text: COLORS.redBorder,
    }
  }
  if (pred === 'real') {
    return {
      label: imageLabel('real'),
      tone: 'authentic',
      border: COLORS.greenBorder,
      bg: COLORS.greenBg,
      text: COLORS.greenBorder,
    }
  }
  return {
    label: 'Unavailable',
    tone: 'unavailable',
    border: COLORS.border,
    bg: COLORS.softBg,
    text: COLORS.slate,
  }
}

function drawScoreScaleBar(doc, x, y, width, scoreValue) {
  const pres = getScorePresentation(scoreValue)
  const segW = (width - 2) / 5
  const bandY = y
  const bandH = 3.2

  SCORE_BANDS.forEach((band, idx) => {
    const rgb = hexToRgb(band.printColor)
    doc.setFillColor(...rgb)
    doc.rect(x + idx * (segW + 0.5), bandY, segW, bandH, 'F')
  })

  if (pres.valid) {
    const markerX = x + Math.max(0, Math.min(1, pres.value)) * width
    doc.setDrawColor(...COLORS.navy)
    doc.setFillColor(255, 255, 255)
    doc.setLineWidth(0.5)
    doc.circle(markerX, bandY + bandH / 2, 1.9, 'FD')
  }

  doc.setFont('helvetica', 'normal')
  doc.setFontSize(7.5)
  doc.setTextColor(...COLORS.muted)
  doc.text('0.00 Low match', x, bandY + 7)
  doc.text('0.50 Threshold', x + width / 2, bandY + 7, { align: 'center' })
  doc.text('1.00 High match', x + width, bandY + 7, { align: 'right' })
}

function formatScoreCell(value) {
  const pres = getScorePresentation(value)
  if (!pres.valid) return { text: 'Unavailable', color: hexToRgb(pres.printColor) }
  return {
    text: `${pres.formatted} (${pres.signal})`,
    color: hexToRgb(pres.printColor),
  }
}

export async function generatePdfReport({
  mode,
  file,
  result,
  reportMeta,
  thumbnail,
  download = true,
  saveFn = null,
} = {}) {
  if (!result || typeof result !== 'object') {
    throw new Error('Analysis result is required to generate a PDF report.')
  }

  const normalizedMode = mode === 'video' ? 'video' : 'image'
  const reportId = reportMeta?.reportId || 'DT-REPORT'
  const completedAt = reportMeta?.completedAt || new Date().toISOString()
  const filename = buildReportFilename({ mode: normalizedMode, reportId, completedAt })

  const resolvedThumbnail = thumbnail !== undefined
    ? thumbnail
    : await extractMediaThumbnail(file, normalizedMode)

  const doc = new jsPDF({
    orientation: 'portrait',
    unit: 'mm',
    format: 'a4',
    compress: true,
  })

  // Page 1 header
  let y = drawHeader(doc, { reportId, completedAt, isContinuation: false })

  // 1. Primary Screening Verdict Card
  const verdictTheme = getVerdictTheme(normalizedMode, result)
  const primaryRawScore = normalizedMode === 'video'
    ? result?.scores?.mean_face_fake_score
    : result?.full_image?.fake_probability
  const primaryScorePres = getScorePresentation(primaryRawScore)
  const primaryScoreRgb = hexToRgb(primaryScorePres.printColor)
  const reasonLines = normalizedMode === 'video' && result.reason
    ? doc.splitTextToSize(pdfSafeText(result.reason), CONTENT_WIDTH - 12)
    : []
  const cardHeight = 29 + (reasonLines.length ? reasonLines.length * 4.0 + 2 : 0)

  doc.setFillColor(...verdictTheme.bg)
  doc.setDrawColor(...verdictTheme.border)
  doc.setLineWidth(0.55)
  doc.roundedRect(MARGIN_X, y, CONTENT_WIDTH, cardHeight, 2.2, 2.2, 'FD')

  doc.setFont('helvetica', 'bold')
  doc.setFontSize(8.5)
  doc.setTextColor(...verdictTheme.text)
  doc.text(
    normalizedMode === 'video' ? 'VIDEO SCREENING VERDICT' : 'FULL-IMAGE SCREENING RESULT',
    MARGIN_X + 5,
    y + 6.2
  )

  doc.setFont('helvetica', 'normal')
  doc.setFontSize(8)
  doc.setTextColor(...COLORS.slate)
  const statusDisplay = result.status === 'partial' ? 'partial' : (result.status || 'complete')
  doc.text(
    `Request status: ${statusDisplay} (completion does not imply authenticity)`,
    PAGE_WIDTH - MARGIN_X - 5,
    y + 6.2,
    { align: 'right' }
  )

  doc.setFont('helvetica', 'bold')
  doc.setFontSize(15)
  doc.setTextColor(...verdictTheme.text)
  doc.text(pdfSafeText(verdictTheme.label), MARGIN_X + 5, y + 12.8)

  doc.setFont('helvetica', 'bold')
  doc.setFontSize(12)
  doc.setTextColor(...primaryScoreRgb)
  const scoreTitle = normalizedMode === 'video' ? 'Mean face score:' : 'Full-image score:'
  doc.text(
    `${scoreTitle} ${primaryScorePres.formatted}`,
    PAGE_WIDTH - MARGIN_X - 5,
    y + 12.8,
    { align: 'right' }
  )

  let innerY = y + 17.5
  if (reasonLines.length) {
    doc.setFont('helvetica', 'normal')
    doc.setFontSize(9)
    doc.setTextColor(...COLORS.slate)
    doc.text(reasonLines, MARGIN_X + 5, innerY)
    innerY += reasonLines.length * 4.2 + 2
  }

  drawScoreScaleBar(doc, MARGIN_X + 5, innerY + 1, CONTENT_WIDTH - 10, primaryRawScore)
  y += cardHeight + 5.5

  // 2. Media File & Run Metadata (+ optional compact thumbnail)
  y = drawSectionHeading(doc, y, 'Media & Screening Metadata')

  const fileName = file?.name || result.filename || 'Unavailable'
  const fileFormat = file?.type || (fileName.includes('.') ? fileName.split('.').pop().toUpperCase() : 'Unavailable')
  const fileBytesText = Number.isFinite(file?.size) ? `${fileSize(file.size)} (${file.size} bytes)` : 'Unavailable'

  const metaRows = [
    ['Report ID', reportId],
    ['Analysis Completed', formatCompletedTimestamp(completedAt)],
    ['Analysis Mode', normalizedMode === 'video' ? 'Video' : 'Image'],
    ['Original File Name', pdfSafeText(fileName)],
    ['File Format / Size', `${pdfSafeText(fileFormat)}  |  ${fileBytesText}`],
    ['Model / Inference Device', `${pdfSafeText(result.model)}  |  ${pdfSafeText(result.device)}`],
  ]

  const hasThumb = Boolean(resolvedThumbnail && resolvedThumbnail.dataUrl && resolvedThumbnail.width && resolvedThumbnail.height)
  const thumbColWidth = hasThumb ? 48 : 0
  const metaTableWidth = hasThumb ? CONTENT_WIDTH - thumbColWidth - 5 : CONTENT_WIDTH

  if (hasThumb) {
    const thumbBoxX = MARGIN_X + metaTableWidth + 5
    const maxW = thumbColWidth - 4
    const maxH = 38
    const ratio = Math.min(maxW / resolvedThumbnail.width, maxH / resolvedThumbnail.height)
    const drawW = Math.max(8, resolvedThumbnail.width * ratio)
    const drawH = Math.max(8, resolvedThumbnail.height * ratio)
    const boxH = drawH + 9

    doc.setDrawColor(...COLORS.border)
    doc.setFillColor(...COLORS.softBg)
    doc.roundedRect(thumbBoxX, y, thumbColWidth, boxH, 1.5, 1.5, 'FD')
    try {
      doc.addImage(
        resolvedThumbnail.dataUrl,
        resolvedThumbnail.format || 'JPEG',
        thumbBoxX + (thumbColWidth - drawW) / 2,
        y + 2.5,
        drawW,
        drawH
      )
      doc.setFont('helvetica', 'normal')
      doc.setFontSize(7.5)
      doc.setTextColor(...COLORS.muted)
      doc.text(
        normalizedMode === 'video' ? 'Sample video frame' : 'Uploaded thumbnail',
        thumbBoxX + thumbColWidth / 2,
        y + boxH - 2.2,
        { align: 'center' }
      )
    } catch {
      doc.setFont('helvetica', 'normal')
      doc.setFontSize(7.5)
      doc.setTextColor(...COLORS.muted)
      doc.text('Preview unavailable', thumbBoxX + thumbColWidth / 2, y + boxH / 2, { align: 'center' })
    }
  }

  autoTable(doc, {
    startY: y,
    margin: { left: MARGIN_X, right: hasThumb ? MARGIN_X + thumbColWidth + 5 : MARGIN_X, top: 24, bottom: 20 },
    tableWidth: metaTableWidth,
    theme: 'grid',
    styles: {
      font: 'helvetica',
      fontSize: 8.3,
      cellPadding: 1.9,
      textColor: COLORS.navy,
      lineColor: COLORS.border,
      lineWidth: 0.2,
      overflow: 'linebreak',
    },
    columnStyles: {
      0: { cellWidth: 42, fontStyle: 'bold', textColor: COLORS.slate, fillColor: COLORS.softBg },
      1: { cellWidth: metaTableWidth - 42 },
    },
    body: metaRows,
  })

  y = Math.max(doc.lastAutoTable.finalY + 5.5, hasThumb ? y + 45 : 0)

  // 3. Mode-Specific Screening Results
  y = drawSectionHeading(
    doc,
    y,
    normalizedMode === 'video' ? 'Video Screening & Coverage Metrics' : 'Image View & Face Analysis Results'
  )

  if (normalizedMode === 'image') {
    const face = result.face_analysis || {}
    const faceDet = result.face_detection || {}
    const fullCell = formatScoreCell(result?.full_image?.fake_probability)
    const faceCell = formatScoreCell(face.fake_probability)

    const imageRows = [
      ['Full-image prediction', imageLabel(result?.full_image?.prediction), null],
      ['Full-image fake-class score', fullCell.text, fullCell.color],
      ['Face detection status', FACE_STATUS_LABELS[face.status] || pdfSafeText(face.status), null],
      ['Faces detected', faceDet.face_count ?? 'Unavailable', null],
      ['Largest-face prediction', face.prediction ? imageLabel(face.prediction) : 'Unavailable', null],
      ['Largest-face fake-class score', faceCell.text, faceCell.color],
      [
        'View agreement',
        result.agreement === null || result.agreement === undefined
          ? 'Unavailable'
          : result.agreement
            ? 'Views agree'
            : 'Views disagree',
        null,
      ],
    ]

    autoTable(doc, {
      startY: y,
      margin: { left: MARGIN_X, right: MARGIN_X, top: 24, bottom: 20 },
      theme: 'grid',
      head: [['Measurement', 'Result']],
      headStyles: { fillColor: COLORS.navy, textColor: [255, 255, 255], fontSize: 8.5, fontStyle: 'bold' },
      styles: { font: 'helvetica', fontSize: 8.3, cellPadding: 2.0, lineColor: COLORS.border, lineWidth: 0.2, overflow: 'linebreak' },
      columnStyles: {
        0: { cellWidth: 66, fontStyle: 'bold', textColor: COLORS.slate, fillColor: COLORS.softBg },
        1: { cellWidth: CONTENT_WIDTH - 66 },
      },
      body: imageRows.map(([k, v]) => [k, pdfSafeText(v)]),
      didParseCell: hookData => {
        if (hookData.section === 'body' && hookData.column.index === 1) {
          const customColor = imageRows[hookData.row.index]?.[2]
          if (customColor) {
            hookData.cell.styles.textColor = customColor
            hookData.cell.styles.fontStyle = 'bold'
          }
        }
      },
    })
    y = doc.lastAutoTable.finalY + 6
  } else {
    const stats = result.frame_statistics || {}
    const meta = result.metadata || {}
    const meanFaceCell = formatScoreCell(result?.scores?.mean_face_fake_score)
    const meanFullCell = formatScoreCell(result?.scores?.mean_full_image_fake_score)
    const covPres = getCoveragePresentation(stats.face_coverage)
    const durationText = Number.isFinite(meta.duration_seconds) ? `${meta.duration_seconds} s` : 'Unavailable'
    const dimsText = Number.isFinite(meta.width) && Number.isFinite(meta.height)
      ? `${meta.width} x ${meta.height}`
      : 'Unavailable'
    const usableFramesText = Number.isInteger(stats.usable_face_predictions) && Number.isInteger(stats.frames_analyzed)
      ? `${stats.usable_face_predictions} of ${stats.frames_analyzed} analyzed`
      : 'Unavailable'

    const videoRows = [
      ['Server screening verdict', VERDICT_LABELS[result.verdict] || pdfSafeText(result.verdict), verdictTheme.text],
      ['Verdict reason', pdfSafeText(result.reason), null],
      ['Mean face fake-class score (primary)', meanFaceCell.text, meanFaceCell.color],
      ['Mean full-frame fake-class score (diagnostic)', meanFullCell.text, meanFullCell.color],
      ['Face-score coverage (visibility indicator only)', `${covPres.formatted} - ${covPres.label}`, hexToRgb(covPres.printColor)],
      ['Usable face frames', usableFramesText, null],
      ['Video duration / FPS / Dimensions', `${durationText}  |  ${meta.fps ?? 'Unavailable'} fps  |  ${dimsText}`, null],
      ['Source / Requested / Analyzed / Dropped frames', `${meta.frame_count ?? 'Unavailable'} source  |  ${stats.frames_requested ?? 'Unavailable'} requested  |  ${stats.frames_analyzed ?? 'Unavailable'} analyzed  |  ${stats.frames_dropped ?? 'Unavailable'} dropped`, null],
      ['Decision & coverage thresholds', `Score threshold: ${result.threshold ?? 'Unavailable'}  |  Min face coverage: ${result.min_face_coverage ?? 'Unavailable'}`, null],
    ]

    autoTable(doc, {
      startY: y,
      margin: { left: MARGIN_X, right: MARGIN_X, top: 24, bottom: 20 },
      theme: 'grid',
      head: [['Video Screening Field', 'Value']],
      headStyles: { fillColor: COLORS.navy, textColor: [255, 255, 255], fontSize: 8.5, fontStyle: 'bold' },
      styles: { font: 'helvetica', fontSize: 8.2, cellPadding: 2.0, lineColor: COLORS.border, lineWidth: 0.2, overflow: 'linebreak' },
      columnStyles: {
        0: { cellWidth: 68, fontStyle: 'bold', textColor: COLORS.slate, fillColor: COLORS.softBg },
        1: { cellWidth: CONTENT_WIDTH - 68 },
      },
      body: videoRows.map(([k, v]) => [k, pdfSafeText(v)]),
      didParseCell: hookData => {
        if (hookData.section === 'body' && hookData.column.index === 1) {
          const customColor = videoRows[hookData.row.index]?.[2]
          if (customColor) {
            hookData.cell.styles.textColor = customColor
            hookData.cell.styles.fontStyle = 'bold'
          }
        }
      },
    })
    y = doc.lastAutoTable.finalY + 6

    if (Array.isArray(result.frames) && result.frames.length > 0) {
      y = drawSectionHeading(doc, y, 'Sampled Frame Diagnostics (Returned by Server)')
      const frameRows = result.frames.map(f => {
        const facePres = getScorePresentation(f.face_fake_probability)
        const fullPres = getScorePresentation(f.fake_probability)
        return [
          String(f.frame_index ?? 'Unavailable'),
          Number.isFinite(f.timestamp_seconds) ? `${f.timestamp_seconds.toFixed(2)} s` : 'Unavailable',
          pdfSafeText(String(f.face_analysis_status || 'Unavailable').replaceAll('_', ' ')),
          f.usable_face_prediction ? facePres.formatted : 'Unavailable',
          fullPres.formatted,
        ]
      })

      autoTable(doc, {
        startY: y,
        margin: { left: MARGIN_X, right: MARGIN_X, top: 24, bottom: 20 },
        theme: 'striped',
        head: [['Frame #', 'Timestamp', 'Face Status', 'Face Fake Score', 'Full-Frame Fake Score']],
        headStyles: { fillColor: COLORS.teal, textColor: [255, 255, 255], fontSize: 8, fontStyle: 'bold' },
        styles: { font: 'helvetica', fontSize: 7.8, cellPadding: 1.8, lineColor: COLORS.border, lineWidth: 0.15 },
        body: frameRows,
      })
      y = doc.lastAutoTable.finalY + 6
    }
  }

  // 4. Score Scale & Interpretation Note
  const scaleLines = doc.splitTextToSize(SCORE_SCALE_EXPLANATION, CONTENT_WIDTH - 8)
  y = ensureSpace(doc, y, scaleLines.length * 3.8 + 12)
  y = drawSectionHeading(doc, y, 'Score Scale Interpretation')
  doc.setFillColor(...COLORS.softBg)
  doc.setDrawColor(...COLORS.border)
  doc.roundedRect(MARGIN_X, y, CONTENT_WIDTH, scaleLines.length * 3.7 + 4.5, 1.5, 1.5, 'FD')
  doc.setFont('helvetica', 'normal')
  doc.setFontSize(8.0)
  doc.setTextColor(...COLORS.slate)
  doc.text(scaleLines, MARGIN_X + 4, y + 4.4)
  y += scaleLines.length * 3.7 + 8.5

  // 5. Warnings
  const warnCodes = Array.isArray(result.warning_codes) ? result.warning_codes : []
  y = drawSectionHeading(doc, y, 'Applicable Warnings')
  if (warnCodes.length === 0) {
    y = ensureSpace(doc, y, 8)
    doc.setFont('helvetica', 'normal')
    doc.setFontSize(8.3)
    doc.setTextColor(...COLORS.slate)
    doc.text('None reported by the screening service.', MARGIN_X, y + 2)
    y += 7
  } else {
    autoTable(doc, {
      startY: y,
      margin: { left: MARGIN_X, right: MARGIN_X, top: 24, bottom: 20 },
      theme: 'grid',
      styles: {
        font: 'helvetica',
        fontSize: 8.1,
        cellPadding: 1.9,
        textColor: COLORS.amberBorder,
        fillColor: COLORS.amberBg,
        lineColor: [245, 158, 11],
        lineWidth: 0.2,
        overflow: 'linebreak',
      },
      columnStyles: {
        0: { cellWidth: 48, fontStyle: 'bold' },
        1: { cellWidth: CONTENT_WIDTH - 48 },
      },
      body: warnCodes.map(code => [
        pdfSafeText(code),
        pdfSafeText(WARNING_TEXT[code] ?? code.replaceAll('_', ' ')),
      ]),
    })
    y = doc.lastAutoTable.finalY + 5
  }

  // 6. Experimental Screening Disclaimer
  const discLines = doc.splitTextToSize(REPORT_DISCLAIMER, CONTENT_WIDTH - 8)
  const discHeight = discLines.length * 3.8 + 10
  y = ensureSpace(doc, y, discHeight)
  doc.setFillColor(...COLORS.softBg)
  doc.setDrawColor(...COLORS.navy)
  doc.setLineWidth(0.4)
  doc.roundedRect(MARGIN_X, y, CONTENT_WIDTH, discHeight - 1.5, 1.5, 1.5, 'FD')
  doc.setFont('helvetica', 'bold')
  doc.setFontSize(8.2)
  doc.setTextColor(...COLORS.navy)
  doc.text('EXPERIMENTAL SCREENING DISCLAIMER', MARGIN_X + 4, y + 4.8)
  doc.setFont('helvetica', 'normal')
  doc.setFontSize(7.9)
  doc.setTextColor(...COLORS.slate)
  doc.text(discLines, MARGIN_X + 4, y + 8.8)

  // Apply repeated headers (pages 2+) and page footers on all pages
  const totalPages = doc.getNumberOfPages()
  for (let pageNum = 1; pageNum <= totalPages; pageNum++) {
    doc.setPage(pageNum)
    if (pageNum > 1) {
      drawHeader(doc, { reportId, completedAt, isContinuation: true })
    }
    doc.setDrawColor(...COLORS.border)
    doc.setLineWidth(0.25)
    doc.line(MARGIN_X, PAGE_HEIGHT - 14, PAGE_WIDTH - MARGIN_X, PAGE_HEIGHT - 14)
    doc.setFont('helvetica', 'normal')
    doc.setFontSize(7.5)
    doc.setTextColor(...COLORS.muted)
    doc.text(
      `DeepTrace AI  |  Experimental screening report  |  ${reportId}`,
      MARGIN_X,
      PAGE_HEIGHT - 9.2
    )
    doc.text(
      `Page ${pageNum} of ${totalPages}`,
      PAGE_WIDTH - MARGIN_X,
      PAGE_HEIGHT - 9.2,
      { align: 'right' }
    )
  }

  const arrayBuffer = doc.output('arraybuffer')
  if (download) {
    if (typeof saveFn === 'function') {
      saveFn(doc, filename)
    } else {
      doc.save(filename)
    }
  }

  return {
    filename,
    reportId,
    completedAt,
    pageCount: totalPages,
    arrayBuffer,
  }
}
