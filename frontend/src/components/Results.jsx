import { useEffect, useRef } from 'react'
import Icon from './Icon'
import ScanField from './ScanField'

const verdicts = {
  LIKELY_AUTHENTIC: 'Likely authentic', POTENTIALLY_MANIPULATED: 'Potentially manipulated', INCONCLUSIVE: 'Inconclusive',
}
const faces = { detected: 'Largest face detected', no_face: 'No face detected', unavailable: 'Face detection unavailable' }
const warnings = {
  no_face_detected: 'No face detected in the image.', no_faces_detected: 'No faces detected in the sampled frames.',
  face_detection_unavailable: 'Face detection was unavailable.', face_inference_failed: 'Some face scores could not be computed.',
  invalid_face_prediction: 'A face score could not be used.', insufficient_face_coverage: 'Too few frames had usable face scores.',
  partial_face_coverage: 'Only some frames contained a face.', partial_video_decode: 'Some requested frames could not be decoded.',
  frame_timestamps_unavailable: 'Reliable frame timestamps are unavailable.',
}
const score = n => Number.isFinite(n) ? n.toFixed(3) : 'Unavailable'
const imageLabel = label => label === 'fake' ? 'Suggests manipulation' : 'Appears authentic'
function Rows({ values }) {
  return <dl className="metrics">{values.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value ?? 'Unavailable'}</dd></div>)}</dl>
}
export function ImageResult({ data }) {
  const face = data.face_analysis
  return <><span className="field-label">Full-image result</span><h3>{imageLabel(data.full_image.prediction)}</h3>
    <Rows values={[
      ['Full-image fake-class score', score(data.full_image.fake_probability)],
      ['Face detection', faces[face.status]], ['Faces detected', data.face_detection.face_count],
      ['Largest-face result', face.prediction ? imageLabel(face.prediction) : 'Unavailable'],
      ['Largest-face fake-class score', score(face.fake_probability)],
      ['View comparison', data.agreement === null ? 'Unavailable' : data.agreement ? 'Views agree' : 'Views disagree'],
    ]}/></>
}
export function VideoResult({ data }) {
  const s = data.frame_statistics
  const m = data.metadata
  return <><span className="field-label">Video screening result</span><h3>{verdicts[data.verdict]}</h3><p>{data.reason}</p>
    <Rows values={[
      ['Mean face fake-class score', score(data.scores.mean_face_fake_score)],
      ['Mean full-frame fake-class score', score(data.scores.mean_full_image_fake_score)],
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
      {f.usable_face_prediction && ` · Face score ${score(f.face_fake_probability)}`}</li>)}</ul></details></>
}
export default function Results({ analysis, onReset }) {
  const { state, mode, file } = analysis
  const data = state.result
  const heading = useRef(null)
  useEffect(() => { if (data) heading.current?.focus() }, [data])
  const pending = state.phase === 'pending'
  return <section className="panel output-panel" aria-labelledby="output-title">
    <div className="panel-head"><Icon name="activity"/><h2 ref={heading} tabIndex={-1} id="output-title">Analysis output</h2>
      <span className={'output-state ' + (data ? 'complete' : '')}><i/>{data ? data.status : pending ? 'Active' : 'Standby'}</span></div>
    {data ? <div className="result-body">
      {mode === 'image' ? <ImageResult data={data}/> : <VideoResult data={data}/>}
      <p className="score-note">Scores are uncalibrated model outputs on a 0–1 scale.</p>
      {data.warning_codes.length > 0 && <ul className="warning-list">{data.warning_codes.map(code =>
        <li key={code}>{warnings[code] ?? code.replaceAll('_',' ')}</li>)}</ul>}
      <div className="model-detail"><Icon name="chip" size={15}/>{data.model} · {data.device}</div>
      <button onClick={onReset} className="text-btn">Analyze another file <Icon name="arrow" size={15}/></button>
    </div> : <div className="empty-result">
      <ScanField/><div className="empty-text" role="status">
        <h3>{pending ? `Analyzing ${mode}…` : file ? 'Awaiting analysis' : 'Awaiting media'}</h3>
        <p>{pending ? 'Waiting for the screening service to respond.' : file ? 'Run analysis to see the screening result.' : 'Your screening result and diagnostics will appear here.'}</p>
        {pending && <><span className="spinner"/><small>Stopping the wait may leave server processing active.</small></>}
      </div></div>}
  </section>
}
