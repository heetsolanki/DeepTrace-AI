import { useEffect, useRef, useState } from 'react'
import { getCoveragePresentation, getScorePresentation, SCORE_BANDS } from '../scorePresentation'
import Icon from './Icon'
import ScanField from './ScanField'

const verdicts = {
  LIKELY_AUTHENTIC: 'No clear signs of face manipulation',
  POTENTIALLY_MANIPULATED: 'Possible face manipulation',
  INCONCLUSIVE: 'Inconclusive',
}
const faces = { detected: 'Largest face detected', no_face: 'No face detected', unavailable: 'Face detection unavailable' }
const warnings = {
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

const scoreText = n => getScorePresentation(n).formatted
const imageLabel = label => label === 'fake' ? 'Possible signs of AI or editing' : 'No known AI traces found'
const imageNote = label => label === 'fake'
  ? 'This is not proof. Real photos are sometimes flagged too.'
  : 'This does not prove the image is real. Images from newer AI tools are often missed.'

function ScoreValue({ value }) {
  const pres = getScorePresentation(value)
  if (!pres.valid) return <span className="score-unavailable">Unavailable</span>
  return <span className="metric-score">
    <span className="score-number" style={{ color: pres.color }}>{pres.formatted}</span>
    <span className="score-signal-chip" style={{ '--signal-color': pres.color }}>
      <i aria-hidden="true" />{pres.signal}
    </span>
  </span>
}

function Rows({ values }) {
  return <dl className="metrics">{values.map(([label, value], index) =>
    <div key={label} style={{ '--row-index': index }}><dt>{label}</dt><dd>{value ?? 'Unavailable'}</dd></div>
  )}</dl>
}

function ScoreScale({ scoreValue, label }) {
  const pres = getScorePresentation(scoreValue)
  return <div className="primary-score-section">
    <div className="primary-score-header">
      <div>
        <span className="primary-score-label">{label}</span>
        <div className="primary-score-readout">
          <strong className="primary-score-number" style={{ color: pres.color }}>{pres.formatted}</strong>
          <span className="score-signal-pill" style={{ '--signal-color': pres.color }}>
            <i aria-hidden="true" />{pres.signal}
          </span>
        </div>
      </div>
    </div>
    <div className="score-scale" aria-label={`Score scale: ${pres.formatted} out of 1.000, ${pres.signal}`}>
      <div className="score-scale-track">
        {SCORE_BANDS.map(band => <span key={band.shortLabel} className="score-band" style={{ backgroundColor: band.color }} />)}
        {pres.valid && <>
          <span className="score-scale-fill" style={{ '--score-pos': `${pres.percent}%`, '--score-color': pres.color }} />
          <span className="score-scale-marker" style={{ '--score-pos': `${pres.percent}%`, '--score-color': pres.color }} />
        </>}
      </div>
      <div className="score-scale-labels">
        <span>0.00 Low match</span>
        <span>0.50 Threshold</span>
        <span>1.00 High match</span>
      </div>
    </div>
  </div>
}

function VerdictCard({ tone, icon, fieldLabel, title, subtitle, requestStatus, scoreValue, scoreLabel }) {
  return <div className={'verdict-card verdict-' + tone} data-verdict-tone={tone}>
    <div className="verdict-top">
      <div className="verdict-heading-group">
        <span className="verdict-icon"><Icon name={icon} size={22} /></span>
        <div>
          <span className="field-label verdict-kicker">{fieldLabel}</span>
          <h3>{title}</h3>
        </div>
      </div>
      <span className="completion-pill" title="API request completion status is separate from the screening verdict">
        Request: {requestStatus === 'partial' ? 'partial' : 'complete'}
      </span>
    </div>
    {subtitle && <p className="verdict-reason">{subtitle}</p>}
    <ScoreScale scoreValue={scoreValue} label={scoreLabel} />
  </div>
}

function CoverageBar({ coverage, usableFrames, analyzedFrames, minCoverage }) {
  const cov = getCoveragePresentation(coverage)
  const thresholdPct = Number.isFinite(minCoverage) ? Math.round(minCoverage * 100) : 25
  return <div className="coverage-card" data-coverage-tone={cov.tone}>
    <div className="coverage-head">
      <span className="coverage-title">Face coverage across sampled frames</span>
      <span className="coverage-badge" style={{ '--cov-color': cov.color }}>
        <strong style={{ color: cov.color }}>{cov.formatted}</strong> · {cov.label}
      </span>
    </div>
    <div className="coverage-track" role="img" aria-label={`Face coverage ${cov.formatted}, ${cov.label}, ${usableFrames} of ${analyzedFrames} analyzed frames`}>
      <div className="coverage-fill" style={{ '--cov-pct': `${cov.percent}%`, '--cov-color': cov.color }} />
      <span className="coverage-threshold" style={{ left: `${thresholdPct}%` }} title={`Minimum coverage guideline: ${thresholdPct}%`} />
    </div>
    <p className="coverage-caption">Indicates usable face-detection coverage ({usableFrames} of {analyzedFrames} frames), not model accuracy or authenticity.</p>
  </div>
}

export function ImageResult({ data }) {
  const face = data.face_analysis
  const fullIsFake = data.full_image.prediction === 'fake'
  return <>
    <VerdictCard
      tone={fullIsFake ? 'manipulated' : 'authentic'}
      icon={fullIsFake ? 'manipulated' : 'authentic'}
      fieldLabel="Full-image result"
      title={imageLabel(data.full_image.prediction)}
      subtitle={imageNote(data.full_image.prediction)}
      requestStatus={data.status}
      scoreValue={data.full_image.fake_probability}
      scoreLabel="Full-image fake-class score"
    />
    <Rows values={[
      ['Full-image fake-class score', <ScoreValue value={data.full_image.fake_probability} />],
      ['Face detection', faces[face.status]],
      ['Faces detected', data.face_detection.face_count],
      ['Largest-face result', face.prediction ? imageLabel(face.prediction) : 'Unavailable'],
      ['Largest-face fake-class score', <ScoreValue value={face.fake_probability} />],
      ['View comparison', data.agreement === null ? 'Unavailable' : data.agreement ? 'Views agree' : 'Views disagree'],
    ]}/>
  </>
}

export function VideoResult({ data }) {
  const s = data.frame_statistics
  const m = data.metadata
  const tone = data.verdict === 'INCONCLUSIVE'
    ? 'inconclusive'
    : data.verdict === 'POTENTIALLY_MANIPULATED'
      ? 'manipulated'
      : 'authentic'
  const icon = tone === 'inconclusive' ? 'inconclusive' : tone === 'manipulated' ? 'manipulated' : 'authentic'

  return <>
    <VerdictCard
      tone={tone}
      icon={icon}
      fieldLabel="Video screening result"
      title={verdicts[data.verdict]}
      subtitle={data.reason}
      requestStatus={data.status}
      scoreValue={data.scores.mean_face_fake_score}
      scoreLabel="Mean face fake-class score"
    />
    <CoverageBar
      coverage={s.face_coverage}
      usableFrames={s.usable_face_predictions}
      analyzedFrames={s.frames_analyzed}
      minCoverage={data.min_face_coverage}
    />
    <Rows values={[
      ['Mean face fake-class score', <ScoreValue value={data.scores.mean_face_fake_score} />],
      ['Mean full-frame fake-class score', <ScoreValue value={data.scores.mean_full_image_fake_score} />],
      ['Usable face frames', `${s.usable_face_predictions} of ${s.frames_analyzed} analyzed`],
      ['Face-score coverage', `${(100 * s.face_coverage).toFixed(1)}%`],
    ]}/>
    <details><summary>Video and frame details</summary><Rows values={[
      ['Video length', `${m.duration_seconds} s`], ['Dimensions', `${m.width} × ${m.height}`],
      ['Frames per second', m.fps], ['Source frames', m.frame_count], ['Samples requested', s.frames_requested],
      ['Samples analyzed', s.frames_analyzed], ['Samples dropped', s.frames_dropped],
      ['Frames with a detection', s.faces_detected], ['Frames without a face', s.frames_without_face],
      ['Detector unavailable', s.frames_face_detection_unavailable], ['Face analysis failed', s.frames_face_inference_failed],
    ]}/><ul className="frames">{data.frames.map(f => <li key={f.frame_index}>Frame {f.frame_index}
      {Number.isFinite(f.timestamp_seconds) && ` · ${f.timestamp_seconds} s`} · {f.face_analysis_status.replaceAll('_',' ')}
      {f.usable_face_prediction && ` · Face score ${scoreText(f.face_fake_probability)}`}</li>)}</ul></details>
  </>
}

export default function Results({ analysis, onReset }) {
  const { state, mode, file } = analysis
  const showResult = state.phase === 'result' && Boolean(state.result) && (!file || !state.file || state.file === file)
  const data = showResult ? state.result : null
  const resultMode = state.mode || mode
  const resultFile = state.file || file
  const heading = useRef(null)
  const [generating, setGenerating] = useState(false)
  const [reportError, setReportError] = useState('')
  useEffect(() => {
    setReportError('')
    setGenerating(false)
    if (data) heading.current?.focus()
  }, [data, state.reportMeta?.reportId])
  const pending = state.phase === 'pending'
  const statusTag = data ? (data.status === 'partial' ? 'Partial' : 'Completed') : pending ? 'Scanning' : 'Standby'

  async function handleDownloadReport() {
    if (!data || generating) return
    setGenerating(true)
    setReportError('')
    try {
      const { generatePdfReport } = await import('../utils/generateReport')
      await generatePdfReport({
        mode: resultMode,
        file: resultFile,
        result: data,
        reportMeta: state.reportMeta,
      })
    } catch {
      setReportError('Unable to generate the PDF report. Please try again.')
    } finally {
      setGenerating(false)
    }
  }

  return <section className="panel output-panel" aria-labelledby="output-title">
    <div className="panel-head"><Icon name="activity"/><h2 ref={heading} tabIndex={-1} id="output-title">Analysis output</h2>
      <span className={'output-state ' + (data ? 'complete' : pending ? 'scanning' : '')}><i/>{statusTag}</span></div>
    {data ? <div className="result-body result-animate" key={data.filename + '-' + resultMode + '-' + (data.verdict || data.full_image?.prediction) + '-' + data.status}>
      {resultMode === 'image' ? <ImageResult data={data}/> : <VideoResult data={data}/>}
      <p className="score-note">Scores are uncalibrated model outputs on a 0–1 scale, not calibrated probabilities of authenticity.</p>
      {data.warning_codes.length > 0 && <ul className="warning-list">{data.warning_codes.map(code =>
        <li key={code}>{warnings[code] ?? code.replaceAll('_',' ')}</li>)}</ul>}
      <div className="model-detail"><Icon name="chip" size={15}/>{data.model} · {data.device}</div>
      {reportError && <p className="notice report-error" role="alert"><Icon name="info" size={16}/>{reportError}</p>}
      <div className="result-actions">
        <button type="button" onClick={handleDownloadReport} className="download-btn" disabled={generating} aria-busy={generating}>
          {generating ? <><span className="btn-spinner" aria-hidden="true"/><span>Generating PDF…</span></> :
            <><Icon name="download" size={16}/><span>Download PDF Report</span></>}
        </button>
        <button type="button" onClick={onReset} className="text-btn">Analyze another file <Icon name="arrow" size={15}/></button>
      </div>
    </div> : <div className={'empty-result' + (pending ? ' is-pending' : '')}>
      <ScanField active={pending}/><div className="empty-text" role="status">
        <h3>{pending ? `Analyzing ${mode}…` : file ? 'Awaiting analysis' : 'Awaiting media'}</h3>
        {pending && <span className="loading-dots" aria-hidden="true"><i/><i/><i/></span>}
        <p>{pending
          ? (mode === 'video' ? 'Waiting for video screening response from the service.' : 'Waiting for image screening response from the service.')
          : file ? 'Run analysis to see the screening result.' : 'Your screening result and diagnostics will appear here.'}</p>
        {pending && <><span className="spinner"/><small>Stopping the wait may leave server processing active.</small></>}
      </div></div>}
  </section>
}
