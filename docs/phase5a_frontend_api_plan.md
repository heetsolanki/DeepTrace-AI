# Phase 5A · Frontend architecture and backend API contract

**Decision for review.** Build one React screening page under the existing, empty `frontend/` directory. Use Vite, JavaScript/JSX, Tailwind CSS and the browser Fetch API. Both modes can use the current FastAPI service through a same-origin proxy. Experiment 9 remains the production baseline. The browser has no model selector, adjustable decision threshold or research-checkpoint path.

## 1. Verified HTTP contract

| Method and path | Request | Successful JSON response |
|---|---|---|
| `GET /` | No body | `{"message":"DeepTrace AI Backend is running!"}` |
| `GET /status` | No body | `status` is the literal string `operational`; `model_loaded` and `gpu_enabled` are booleans; `model` and `device` are strings or null. All five keys are present. |
| `POST /predict/image` | Multipart upload with required part named `file` | HTTP 200, Image response in the appendix |
| `POST /predict/video` | Same multipart field | HTTP 200, Video response in the appendix |

For each POST, put the original binary file in one `FormData` entry named `file`, including filename and part MIME. The browser sets the multipart boundary. No JSON body, base64 wrapper, auth token or inference options are required. The routes return a completed JSON response. There is no job ID, polling endpoint, progress event, processing-time field or server-side cancellation endpoint. FastAPI exposes its default OpenAPI and documentation routes. The application defines no dedicated `/health` or `/ready` route and registers no CORS middleware. [Routes, schemas, validation and lifespan](../backend/main.py)

### Upload rules

| Input | Accepted types and server limits | Browser behavior proposed for 5B |
|---|---|---|
| Image | Part MIME `image/jpeg`, `image/png`, `image/webp`. Up to **10 MiB (10,485,760 bytes)** and **20,000,000 decoded pixels**. Pillow verifies the decoded format against the MIME and loads the image. The filename suffix is not checked. Empty or corrupt bytes fail. EXIF orientation and transparency-to-white processing precede inference. | Show JPG/JPEG, PNG and WebP in the picker. Accept a supported MIME even for an extensionless file. Reject empty and over-limit files before upload. If dimensions are available, check the pixel limit. The server remains authoritative. |
| Video | **100 MiB (104,857,600 bytes)**, maximum **60.0 s** from unrounded source frame count ÷ fps, at most **40,000,000 pixels per frame**. MIME/suffix pairs below. Metadata and actual decodability are checked. Up to **16** uniformly spaced frame indices, fewer for short or partially decoded clips. | Check size, MIME and suffix together. Treat browser duration as a preview estimate, especially near 60 s. A browser without a compatible playback codec may still submit a valid file. Show filename/size and “Preview unavailable in this browser.” |

| Video part MIME | Allowed suffix when present |
|---|---|
| `video/mp4` | `.mp4`, `.m4v` |
| `video/quicktime` | `.mov` |
| `video/x-msvideo`, `video/avi` | `.avi` |
| `video/webm` | `.webm` |
| `video/x-matroska` | `.mkv` |

Both routes normalize part MIME to lowercase and discard parameters. Video suffix comparison is case-insensitive. A video with supported MIME and no suffix gets a canonical temporary suffix. For a browser file with blank or generic MIME and an unambiguous supported suffix, the proposed client may construct a part with the corresponding accepted MIME while preserving bytes and name. Reject unsupported explicit types or conflicting video types locally. If neither MIME nor suffix identifies the format, ask the user to select a supported export. The file picker's `accept` attribute is only a convenience. [Upload validation](../backend/main.py) · [Video limits and decoder](../backend/services/video_processor.py) · [RGB preprocessing](../backend/services/preprocessor.py)

### Availability and concurrency

FastAPI constructs one detector per process during lifespan startup. The default is `models/efficientnet_b0_experiment9_best.pth`; `DEEPTRACE_MODEL_PATH` is a server environment override. The loader reads weights on CPU, checks fake=0/real=1, loads the two-class EfficientNet-B0 strictly, moves it to CUDA when available or CPU otherwise, and uses evaluation mode. Startup failure can leave the service unreachable. The status route describes model presence and CUDA availability. It does not perform a forward pass, check video slots or verify that YuNet will succeed on an upload. YuNet is used on demand. Both prediction routes offload inference to a thread pool; individual classifier forward passes share a lock. [Model loader](../backend/services/inference.py) · [Largest-face detector](../backend/services/detector.py)

A lock-protected counter admits two simultaneous video requests **per process**. The route checks the slot before copying the parsed upload into its temporary file in 1 MiB chunks, and releases it on exit. A third request gets HTTP 503 immediately at the slot check. FastAPI may already have received the multipart body. Images do not consume video slots or have a corresponding explicit admission cap. For a one-GPU demo, propose one backend worker. Multiple workers would each own a detector and two slots. [Admission, cleanup and error mapping](../backend/main.py)

## 2. Screen and workflow

A single page has a heading, a short purpose statement, a labeled Image/Video radio group, an upload area, preview, Analyze action and results region. On desktop, place the selected file and preview beside the result. On mobile, stack controls, preview, actions and result in reading order. Keep method detail and per-frame diagnostics in native disclosure panels. A short persistent explanation reads **“Experimental screening result. This tool cannot establish whether a file is authentic.”**

| State | User experience and transition |
|---|---|
| Open / choose mode | Default to Image. Probe `/status` on entry. “Checking service”, “Available”, “Model unavailable” and “Cannot reach service” are client labels. Use `model_loaded` for readiness. Allow file selection while checking or offline. Provide “Check again”. |
| Choose file | Browse with a labeled native file input or drop one file. A multiple-file drop asks for one file. Show format/size guidance next to the input. Validate immediately, explain failures inline, and only enable Analyze for an eligible selection and ready model. Selection and preview are local until the user presses Analyze. |
| Preview | For an image, show the local image and name. For a video, show a native player with controls, no autoplay, and optional media duration. Browser playback failure does not exclude an otherwise eligible upload. Revoke object URLs on replacement, reset and unmount. |
| Submit / wait | Capture mode and file for this request, disable duplicate submission, and announce “Analyzing image…” or “Analyzing video…”. Use a static status or indeterminate progress indicator. The API supplies no stage transitions, percent complete or ETA. Offer “Stop waiting”. |
| Result | Image uses the full-image interpretation first and the face view underneath. Video uses the returned verdict, reason and usable-frame coverage first. HTTP 200 partial and inconclusive results remain readable. Move focus to the result heading after explicit submission. |
| Error / retry | Retain the selection. Link local corrections to the file control. Offer Retry for transient failures and Choose another file for invalid input. Each retry requires a user action. |
| Another file / mode change | Reset the result, warning and elapsed-time state. Stop waiting on any active request, discard stale responses and release the old preview. Return keyboard focus to the input on “Analyze another file”. |

Use a light neutral background, dark text and one accent for actions. Pair status text with any color or icon. Give the radio group and browse button visible keyboard focus, associate instructions/errors via `aria-describedby`, announce request state via a polite live region, and announce submission errors once. Target 4.5:1 contrast for normal text and 3:1 for large text and control boundaries. Test at 320 CSS pixels and 200% zoom. Permit wrapping of long names. Present frame details as labeled rows on small screens. Respect reduced-motion preferences. Dragging is always optional.

### Result field mapping

| User-facing element | Confirmed source | Presentation |
|---|---|---|
| Image screening result | `prediction`, `full_image.prediction` | “Full image suggests manipulation” or “Full image appears authentic to the model”. The top-level label comes from the full image. Do not combine or vote with the face label. |
| Image scores and agreement | `full_image.fake_probability`, `face_analysis.fake_probability`, `face_analysis.prediction`, `agreement` | Labeled decimals, e.g. “Full-image fake-class score 0.72 / 1”. Display “Views disagree” when false. Null means comparison unavailable. The wire fields `confidence` and `class_probabilities` already use a 0–100 scale; omit these redundant fields from the primary UI. |
| Image face detection | `face_analysis.status`, `face_detection.face_count`, `selection_policy` | “Largest face analyzed”, “No face detected” or “Face analysis unavailable”. No face can still yield a successful full-image result. A detector failure normally returns a partial result with the usable full-image view. |
| Video screening result | `verdict`, `reason` | Map to “Potentially manipulated”, “Likely authentic” or “Inconclusive”. Always show the server reason. Use the returned verdict even if the displayed score rounds to a boundary. |
| Video fake-class score | `scores.mean_face_fake_score`; optional diagnostic `scores.mean_full_image_fake_score` | Use labeled 0–1 decimals. Video verdict uses the unrounded mean of usable face scores and a 0.50 threshold. No usable faces or coverage below 0.25 gives inconclusive. The full-frame average is supplemental. |
| Sampling and coverage | `frame_statistics`, `metadata.frame_count` | “12 usable face scores from 16 analyzed frames (75% coverage)” is illustrative copy. Coverage means usable face predictions / analyzed frames. A frame with a detected face can lack a usable score. Distinguish requested, analyzed, dropped and total source frames. A percentage here describes a measured fraction of frames. |
| Media and frame details | `metadata.duration_seconds`, `fps`, `width`, `height`, `frames[].frame_index`, nullable `timestamp_seconds` | Label duration “Video length”. When timestamps are unavailable, use the returned zero-based frame index. No frame thumbnails or detected-face images are returned. |
| Result quality / method | `status`, `warning_codes`, video `limitations`, `model`, `device`, `probability_note` | Treat `partial` independently of verdict. “Success” can coexist with “Inconclusive”. Keep meaningful warnings visible. Show model-reported name/device in details; identify the model score as an uncalibrated softmax output. |
| Client-only information | Browser File name/size, local preview URL, selected mode, request state, optional elapsed time | If timing is included, label it “Request round trip” and measure with the client clock. It includes transfer and waiting. There is no inference-only duration, forgery location, audio analysis or verified identity in this contract. |

Global video warning codes currently emitted are `partial_video_decode`, `frame_timestamps_unavailable`, `face_detection_unavailable`, `face_inference_failed`, `no_faces_detected`, `insufficient_face_coverage`, and `partial_face_coverage`. Image and individual frame warnings can use singular `no_face_detected`. Frame normalization also handles `invalid_face_prediction`. Use distinct plain-language wording for “no face found” and “face analysis unavailable”. Preserve unfamiliar codes as readable diagnostics. The current video limitations are `largest_face_only`, `uncalibrated_softmax_scores` and `no_temporal_modeling`. [Image result builder](../backend/services/inference.py) · [Video aggregation and response builder](../backend/services/video_inference.py)

## 3. Error and cancellation contract

The application's explicit errors use `{"detail":{"code":"…","message":"…"}}`. FastAPI request validation, including a missing required file, can return a 422 with a **list** in `detail` (entries such as `loc`, `msg`, `type`). Malformed multipart or an upstream proxy can return a string detail or non-JSON body. Parse defensively, fall back to a short status-based message and never render raw HTML.

| HTTP / code | Applies to | Action shown |
|---|---|---|
| 400 `invalid_image`, `invalid_video` | Empty, corrupt or undecodable file; invalid video metadata or excessive frame pixels also map to invalid video | Select a readable file or re-export it. |
| 413 `upload_too_large` | Both | Show the applicable file limit and keep the file name visible. |
| 413 `image_dimensions_exceeded` | Image | Resize below or to 20 million pixels and choose the resized file. |
| 415 `unsupported_media_type`, `media_type_mismatch` | Both | Show supported types. Image compares content to MIME; video compares supplied suffix to MIME. |
| 422 `video_duration_exceeded` | Video | Choose a clip of 60 seconds or less. |
| 422 validation array | Both | Explain that a file is required or the upload could not be submitted. Never translate all 422s as “video too long”. |
| 503 `service_busy` | Video | “Video analysis is busy. Try again shortly.” Keep file and offer Retry. No queue position or retry interval is supplied. |
| 503 `model_unavailable`, `face_detection_unavailable` | Both | Offer Check service / Retry. A warning with the same face code inside a 200 response retains its result. |
| 500 `upload_processing_failed` | Video buffering | Temporary upload-processing error. Offer Retry. |
| 500 `inference_failed` | Both | Analysis failed. Offer Retry or another file. |
| Connection failure, invalid JSON, unknown response or proxy failure | Both | Service/response error with a manual retry. Distinguish a user-initiated abort and return to file-ready state without an error alert. |

Use one `AbortController` per analysis plus an independent status request. Abort on Stop waiting, replacement, mode change or unmount. Associate each submission with a monotonically increasing request ID. Only the current ID can set results, errors or clear the busy state, including in completion handlers. Browser abort ends local waiting; the in-flight server thread can finish and retain its slot until cleanup. Do not promise server cancellation or automatically resend uploads.

## 4. Integration and Phase 5B delivery

JavaScript/JSX suits the empty scaffold, two fixed response shapes and one local workflow. Use React state or a small reducer in the page, native form controls and fetch. Keep the wire keys in one service boundary with lightweight shape checks for the mode, status, nested fields and nulls. Use JSDoc where it clarifies the two payloads. Runtime dependencies are React and React DOM. Build tooling is Vite, its React plugin, Tailwind CSS and the Tailwind Vite plugin. Keep files and results in component memory. The design requires no router, global store, database, auth, analytics or external upload service. [Tailwind Vite integration](https://tailwindcss.com/docs/installation/using-vite)

Proposed files, all scoped to Phase 5B:

```text
frontend/
  package.json, package-lock.json, index.html, vite.config.js, .env.example
  src/
    main.jsx, App.jsx, styles.css
    api.js                   GET status, multipart POST, response/error parsing
    upload.js                MIME, suffix, byte limits and client messages
    useAnalysis.js           request ownership, abort, state and reset
    components/
      FileInputPanel.jsx     mode selector, drop/browse, preview and actions
      ImageResult.jsx        full view, face view, agreement
      VideoResult.jsx        verdict, coverage, metadata and frame details
      ResultDetails.jsx      shared warnings, model details and score explanation
  tests/
    upload.test.js, api.test.js, analysis.test.jsx, fixtures/
```

**Network arrangement.** Use a relative client API base, default `/api`. In development Vite proxies requests matching `/api/` to `http://127.0.0.1:8000` and strips the prefix once. Thus browser `/api/status` maps to FastAPI `/status`, and `/api/predict/video` maps to `/predict/video`. App navigation remains at `/`. For a built site, configure the same prefix rewrite in the serving reverse proxy before its SPA fallback. Vite's development proxy is not part of the built bundle. Accommodate multipart overhead above the 100 MiB file limit and long-running responses at that proxy. A direct browser call from the Vite port to the FastAPI port would cross origins. [Vite server proxy](https://vite.dev/config/server-options.html#server-proxy)

**Configuration.** Propose `VITE_API_BASE=/api` as a public build-time path and `API_PROXY_TARGET=http://127.0.0.1:8000` for Vite's server-side config. Read the latter via Vite config's environment loader if set in `.env.local`. Keep the proxy match consistent with the base path. The research model path is never a frontend environment variable. Check `/status` for `model_loaded: true` and `model: "experiment9"` at demo acceptance. [Vite environment variables](https://vite.dev/guide/env-and-mode)

**Windows runbook for the implementation phase.** From the repo root in PowerShell terminal 1 use `.\venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000`. In terminal 2, after the agreed scaffold and lockfile exist, use `Set-Location .\frontend`, `npm.cmd ci`, then `npm.cmd run dev`. Use the Vite URL printed in terminal 2. `Invoke-RestMethod http://127.0.0.1:8000/status` checks the backend directly. Check the proxied status separately in the browser. Node tooling stays separate from the Python venv.

| Phase 5B sequence | Acceptance check | Engineering estimate |
|---|---|---:|
| 1. Scaffold, proxy, service and fixtures | Browser-origin status GET works. Upload uses the exact MIME/field; explicit errors, validation arrays and non-JSON bodies are handled. | 2–3 h |
| 2. Mode selector, accessible upload, preview and state | Browse/drop/replace/reset, size boundaries, keyboard use, cancel and stale-response handling pass. No upload before Analyze. | 3–4 h |
| 3. Image and video results | Full-image vs face disagreement, absent face, partial detection, inconclusive video, nullable score/time and dropped frames all render from fixtures. | 3–4 h |
| 4. Integration, mobile QA and handoff | Mocked component tests, production build, narrow-screen/keyboard checks, same-origin routing and an approved synthetic upload smoke check per mode pass. | 3–5 h |

**Estimate: 11–16 engineering hours** for one engineer, assuming working local Node/npm and the existing venv/backend. This covers a local demo and deployment routing instructions. External hosting is a separate decision.

Use Vitest for parser, file-rule and reducer tests; add React Testing Library and a DOM test environment for interaction tests. Stub `fetch` and object URLs; fixtures should match the schemas below and the repository's HTTP tests. Cover exact byte limits and one byte over, blank MIME, wrong suffix, extensionless video, missing field vs long duration, preview failure, busy → manual retry, double submit, canceled response racing a new file, HTTP 200 partial/inconclusive, unknown warnings and score rounding near 0.50. Check names and error/status announcements with keyboard and screen reader, contrast, zoom and mobile width. Keep the automated client suite independent of CUDA and checkpoints. Existing HTTP fixtures exercise the backend using generated media. [Image HTTP tests](../tests/test_image_api_http.py) · [Video HTTP tests](../tests/test_video_api_http.py)

## Appendix · Successful response schemas

The following is wire-format notation, not frontend implementation. Object properties listed are returned keys. A nullable value is explicit JSON null. Arrays preserve order. Label means the lowercase string `fake` or `real`. Status means `success` or `partial`. Detection means `detected`, `no_face` or `unavailable`. Scores are JSON numbers. [Pydantic response models](../backend/main.py)

```text
Image
  status: Status                      filename: string|null
  model: string                       device: string
  inference_strategy: string          probability_type: "uncalibrated_softmax"
  probability_note: string            prediction: Label
  confidence: number                  class_probabilities: {fake: number, real: number}
  full_image: {prediction: Label, fake_probability: number, real_probability: number}
  face_analysis: {
    status: Detection, face_detected: boolean|null, face_count: integer|null,
    prediction: Label|null, fake_probability: number|null, real_probability: number|null,
    error_code: string|null
  }
  face_detection: {
    status: Detection, face_detected: boolean|null, face_count: integer|null,
    face_index: integer|null, face_box: [integer, integer, integer, integer]|null,
    selection_policy: string, error_code: string|null
  }
  agreement: boolean|null             warning_codes: string[]
  full_image_boundary_distance: number

Video
  status: Status                      filename: string|null
  model: string                       device: string
  inference_strategy: string          probability_type: "uncalibrated_softmax"
  probability_note: string
  verdict: "LIKELY_AUTHENTIC"|"POTENTIALLY_MANIPULATED"|"INCONCLUSIVE"
  reason: string                      threshold: number
  min_face_coverage: number
  scores: {mean_full_image_fake_score: number|null, mean_face_fake_score: number|null}
  frame_statistics: {
    frames_requested: integer, frames_analyzed: integer, frames_dropped: integer,
    faces_detected: integer, usable_face_predictions: integer, face_coverage: number,
    frames_without_face: integer, frames_face_detection_unavailable: integer,
    frames_face_inference_failed: integer
  }
  metadata: {
    fps: number, frame_count: integer, duration_seconds: number, width: integer,
    height: integer, max_frames_sampled: integer, timestamps_available: boolean
  }
  frames: Array<{
    frame_index: integer, timestamp_seconds: number|null, prediction: Label,
    fake_probability: number, real_probability: number, face_detected: boolean|null,
    face_detection_status: Detection, face_analysis_status: Detection|"failed",
    face_prediction: Label|null, face_fake_probability: number|null,
    usable_face_prediction: boolean, status: Status, warning_codes: string[]
  }>
  warning_codes: string[]             limitations: string[]
```

Current strategy strings are `full_image_and_largest_yunet_crop` and `uniform_frame_sampling_and_largest_yunet_crop`. The image box is clipped `[x, y, width, height]` in oriented image pixels, with policy `largest_valid_area_then_detector_order`. Image `confidence` and class percentages are rounded to two decimal places. The computed image boundary distance is `abs(full_image.fake_probability - 0.5)`, in [0, 0.5]. It measures separation from a tie. The video aggregates and face coverage are rounded to four decimal places for serialization; the backend makes its decision before rounding.
