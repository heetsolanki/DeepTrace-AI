export const status = { status: 'operational', model_loaded: true, model: 'experiment9', device: 'cpu', gpu_enabled: false }
const common = { status: 'success', model: 'experiment9', device: 'cpu', probability_type: 'uncalibrated_softmax',
  probability_note: 'Uncalibrated softmax scores.', warning_codes: [] }
export const image = { ...common, filename: 'sample.png', inference_strategy: 'full_image_and_largest_yunet_crop',
  prediction: 'fake', confidence: 72, class_probabilities: { fake: 72, real: 28 },
  full_image: { prediction: 'fake', fake_probability: .72, real_probability: .28 },
  full_image_boundary_distance: .22, agreement: false,
  face_analysis: { status: 'detected', face_detected: true, face_count: 1, prediction: 'real', fake_probability: .31,
    real_probability: .69, error_code: null },
  face_detection: { status: 'detected', face_detected: true, face_count: 1, face_box: [2,4,48,60], face_index: 0,
    selection_policy: 'largest_valid_area_then_detector_order', error_code: null } }
export const video = { ...common, filename: 'clip.mp4', inference_strategy: 'uniform_frame_sampling_and_largest_yunet_crop',
  verdict: 'INCONCLUSIVE', reason: 'No usable face predictions were available.', min_face_coverage: .25, threshold: .5,
  scores: { mean_full_image_fake_score: .8, mean_face_fake_score: null },
  frame_statistics: { frames_requested: 16, frames_analyzed: 16, frames_dropped: 0, faces_detected: 0,
    usable_face_predictions: 0, face_coverage: 0, frames_without_face: 16, frames_face_detection_unavailable: 0,
    frames_face_inference_failed: 0 },
  metadata: { fps: 24, duration_seconds: 5, frame_count: 120, width: 1280, height: 720, max_frames_sampled: 16, timestamps_available: true },
  frames: Array.from({ length: 16 }, (_, i) => ({ frame_index: Math.floor(i*119/15), timestamp_seconds: Math.floor(i*119/15)/24,
    prediction: 'fake', fake_probability: .8, real_probability: .2, face_detected: false, face_detection_status: 'no_face',
    face_analysis_status: 'no_face', face_prediction: null, face_fake_probability: null, usable_face_prediction: false,
    status: 'success', warning_codes: ['no_face_detected'] })),
  warning_codes: ['no_faces_detected'], limitations: ['largest_face_only','uncalibrated_softmax_scores','no_temporal_modeling'] }
export const json = (payload, code = 200) => ({ ok: code < 400, status: code, json: async () => payload })
