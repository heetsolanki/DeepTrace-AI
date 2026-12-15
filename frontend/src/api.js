const base = (import.meta.env.VITE_API_BASE || '/api').replace(/\/$/, '')
const messages = {
  invalid_image: 'This image could not be decoded. Choose another image or re-export it.',
  invalid_video: 'This video could not be decoded. Choose another video or re-export it.',
  image_dimensions_exceeded: 'Resize the image to 20 million pixels or fewer.',
  unsupported_media_type: 'Choose a supported file format.',
  media_type_mismatch: 'The file format and media type do not match. Try a new export.',
  video_duration_exceeded: 'Choose a video that is 60 seconds or shorter.',
  service_busy: 'Video analysis is busy. Wait a moment and retry.',
  model_unavailable: 'The screening model is unavailable. Check the service and retry.',
  face_detection_unavailable: 'Face analysis is temporarily unavailable. Try again later.',
  upload_processing_failed: 'The service could not buffer this upload. Please retry.',
  inference_failed: 'The service could not finish the analysis. Retry or choose another file.',
}
export class ApiError extends Error {
  constructor(message, code, retryable = true) {
    super(message)
    this.code = code
    this.retryable = retryable
  }
}
async function request(path, options) {
  let response
  try {
    response = await fetch(base + path, options)
  } catch (err) {
    if (options.signal?.aborted) throw err
    throw new ApiError('Cannot reach the screening service. Check the connection and retry.', 'network')
  }
  const data = await response.json().catch(() => null)
  if (!response.ok) {
    const code = data?.detail?.code
    const fallback = response.status === 422 ? 'The upload was rejected. Choose a file and try again.' :
      `The service returned HTTP ${response.status}. Try again or choose another file.`
    const message = code === 'upload_too_large' ?
      `Choose a file of ${path.endsWith('/image') ? 10 : 100} MiB or less.` : messages[code]
    throw new ApiError(typeof message === 'string' ? message : fallback, code, response.status >= 500)
  }
  return data
}
const invalid = () => new ApiError('The service returned an unexpected response. Please retry.', 'contract')
const labels = ['fake', 'real']
const validScore = n => Number.isFinite(n) && n >= 0 && n <= 1
const optionalScore = n => n === null || validScore(n)
const count = n => Number.isInteger(n) && n >= 0

function validImage(d) {
  const face = d.face_analysis
  return labels.includes(d.full_image?.prediction) && validScore(d.full_image.fake_probability) &&
    ['detected', 'no_face', 'unavailable'].includes(face?.status) &&
    (face.status === 'detected' ? labels.includes(face.prediction) && validScore(face.fake_probability) :
      face.prediction === null && face.fake_probability === null) &&
    (count(d.face_detection?.face_count) || d.face_detection?.face_count === null) &&
    (typeof d.agreement === 'boolean' || d.agreement === null)
}

function validVideo(d) {
  const m = d.metadata
  const s = d.frame_statistics
  return ['LIKELY_AUTHENTIC', 'POTENTIALLY_MANIPULATED', 'INCONCLUSIVE'].includes(d.verdict) &&
    typeof d.reason === 'string' && optionalScore(d.scores?.mean_face_fake_score) &&
    optionalScore(d.scores?.mean_full_image_fake_score) && validScore(s?.face_coverage) &&
    ['frames_requested','frames_analyzed','frames_dropped','usable_face_predictions','faces_detected',
      'frames_without_face','frames_face_detection_unavailable','frames_face_inference_failed'].every(k => count(s[k])) &&
    Number.isFinite(m?.duration_seconds) && Number.isFinite(m.fps) &&
    ['frame_count','width','height'].every(k => count(m[k])) && Array.isArray(d.frames) &&
    d.frames.every(f => count(f?.frame_index) && ['detected','unavailable','no_face','failed'].includes(f.face_analysis_status))
}
export async function getStatus(signal) {
  const data = await request('/status', { signal, cache: 'no-store' })
  if (typeof data?.model_loaded !== 'boolean') throw invalid()
  return data
}
export async function analyze(mode, file, signal) {
  const body = new FormData()
  body.append('file', file, file.name)
  const d = await request('/predict/' + mode, { method: 'POST', body, signal })
  if (!['success', 'partial'].includes(d?.status) || !Array.isArray(d.warning_codes) ||
      !d.warning_codes.every(code => typeof code === 'string') || typeof d.model !== 'string' ||
      typeof d.device !== 'string' || d.probability_type !== 'uncalibrated_softmax') throw invalid()
  if (!(mode === 'image' ? validImage(d) : validVideo(d))) throw invalid()
  return d
}
