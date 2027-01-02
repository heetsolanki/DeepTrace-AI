import { expect, it, vi } from 'vitest'
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import App from '../src/App'
import * as reportUtil from '../src/utils/generateReport'
import { image, json, status, video } from './fixtures'

async function workspace(...replies) {
  const fetcher = vi.fn().mockResolvedValueOnce(json(status))
  for (const reply of replies) fetcher.mockImplementationOnce(reply)
  vi.stubGlobal('fetch', fetcher)
  render(<App/>)
  await screen.findByText('Service online')
  return fetcher
}
const click = name => fireEvent.click(screen.getByRole('button', { name }))
function upload(mode = 'image', filename = mode === 'image' ? 'test.png' : 'clip.mp4') {
  const file = new File(['fixture'], filename, { type: mode === 'image' ? 'image/png' : 'video/mp4' })
  fireEvent.change(screen.getByLabelText('Choose ' + mode + ' file'), { target: { files: [file] } })
  return file
}

it('submits multipart only on Analyze and renders both image views', async () => {
  const fetcher = await workspace(async () => json(image))
  const file = upload()
  expect(fetcher).toHaveBeenCalledTimes(1)
  click('Run analysis')
  await screen.findByText('Views disagree')
  expect(screen.getByText('Possible signs of AI or editing')).toBeTruthy()
  expect(screen.getByText('0.310')).toBeTruthy()
  expect(screen.getByText('This is not proof. Real photos are sometimes flagged too.')).toBeTruthy()
  const [path, init] = fetcher.mock.calls[1]
  expect(path).toBe('/api/predict/image')
  expect(init.body.get('file').name).toBe(file.name)
  expect(init.headers).toBeUndefined()
  click('Analyze another file')
  expect(screen.queryByText('Views disagree')).toBeNull()
  expect(URL.revokeObjectURL).toHaveBeenCalled()
})
it('clears incompatible files on switch and displays inconclusive with source and sampled counts', async () => {
  const fetcher = await workspace(async () => json(video))
  upload()
  fireEvent.click(screen.getByRole('radio', { name: 'Video' }))
  expect(screen.queryByText('test.png')).toBeNull()
  expect(screen.getByRole('button', { name: 'Run analysis' }).disabled).toBe(true)
  upload('video')
  click('Run analysis')
  await screen.findByText('Inconclusive')
  expect(fetcher.mock.calls[1][0]).toBe('/api/predict/video')
  expect(screen.getByText(video.reason)).toBeTruthy()
  expect(screen.getByText('0 of 16 analyzed')).toBeTruthy()
  expect(screen.getByText('120')).toBeTruthy()
})
it.each([['LIKELY_AUTHENTIC','No clear signs of face manipulation'],['POTENTIALLY_MANIPULATED','Possible face manipulation']])(
  'uses server verdict %s', async (verdict, label) => {
    await workspace(async () => json({ ...video, verdict, reason: 'Server decision', scores: { mean_face_fake_score: .5, mean_full_image_fake_score: .5 } }))
    fireEvent.click(screen.getByRole('radio', { name: 'Video' }))
    upload('video'); click('Run analysis')
    await screen.findByText(label)
  })
it('keeps the file and retries busy and network failures only on request', async () => {
  const fetcher = await workspace(async () => json({ detail: { code: 'service_busy' } },503),
    async () => { throw new TypeError('internal connection stack') }, async () => json(video))
  fireEvent.click(screen.getByRole('radio', { name: 'Video' }))
  upload('video'); click('Run analysis')
  expect((await screen.findByRole('alert')).textContent).toContain('busy')
  expect(fetcher).toHaveBeenCalledTimes(2)
  click('Retry analysis')
  await screen.findByText(/Cannot reach the screening service/)
  click('Retry analysis')
  await screen.findByText('Inconclusive')
})
it('renders partial image output when face analysis is unavailable', async () => {
  await workspace(async () => json({ ...image, status: 'partial', agreement: null,
    warning_codes: ['face_detection_unavailable'], face_analysis: { ...image.face_analysis, status: 'unavailable',
      prediction: null, fake_probability: null, real_probability: null, face_count: null, face_detected: null,
      error_code: 'face_detection_unavailable' },
    face_detection: { ...image.face_detection, status: 'unavailable', face_detected: null, face_count: null, face_index: null, face_box: null } }))
  upload(); click('Run analysis')
  await screen.findByText('Face detection was unavailable.')
  expect(screen.getByText('Possible signs of AI or editing')).toBeTruthy()
})
it('aborts on stop, then ignores a late completion after replacement', async () => {
  let finish
  const fetcher = await workspace(() => new Promise(resolve => { finish = resolve }), async () => json(image))
  upload(); click('Run analysis')
  expect(screen.getByText('Analyzing image…')).toBeTruthy()
  click('Stop waiting')
  expect(fetcher.mock.calls[1][1].signal.aborted).toBe(true)
  upload('image','replacement.png'); click('Run analysis')
  await screen.findByText('Views disagree')
  await act(async () => { finish(json({ detail: { code: 'inference_failed' } },500)) })
  expect(screen.queryByRole('alert')).toBeNull()
  expect(screen.getByText('Views disagree')).toBeTruthy()
})
it('allows a readiness recheck when the model is unavailable', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValueOnce(json({ ...status, model_loaded: false, model: null, device: null }))
    .mockResolvedValueOnce(json(status)))
  render(<App/>)
  await screen.findByText('Model unavailable')
  upload()
  expect(screen.getByRole('button',{name:'Run analysis'}).disabled).toBe(true)
  click('Check service again')
  await waitFor(() => expect(screen.getByRole('button',{name:'Run analysis'}).disabled).toBe(false))
})

it('validates multi-file drops and permits replacing them with a single supported drop', async () => {
  const fetcher = await workspace()
  const target = screen.getByText('Drop your image here')
  const file = new File(['a'], 'drop.webp', { type: 'image/webp' })
  fireEvent.drop(target, { dataTransfer: { files: [file, file] } })
  expect(screen.getByRole('alert').textContent).toContain('one file')
  fireEvent.drop(target, { dataTransfer: { files: [file] } })
  expect(screen.getByText('drop.webp')).toBeTruthy()
  expect(screen.queryByRole('alert')).toBeNull()
  expect(fetcher).toHaveBeenCalledTimes(1)
})

it('guards decoded image size when dimensions become available', async () => {
  await workspace()
  upload()
  const preview = screen.getByAltText('Selected file preview')
  Object.defineProperties(preview, { naturalWidth: { value: 5001 }, naturalHeight: { value: 4000 } })
  fireEvent.load(preview)
  expect(screen.getByRole('alert').textContent).toContain('20 million')
  expect(screen.getByRole('button', { name: 'Run analysis' }).disabled).toBe(true)
})

it('shows loading scanning animations only while pending and stops them on completion, cancellation, and error', async () => {
  let resolveReq
  let rejectReq
  const fetcher = await workspace(
    () => new Promise(resolve => { resolveReq = resolve }),
    () => new Promise((_, reject) => { rejectReq = reject }),
    async () => json(image),
  )
  upload()
  click('Run analysis')

  // Active scanning animations present while pending
  expect(document.querySelector('.scanfield.scanning')).not.toBeNull()
  expect(document.querySelector('.preview-scan-overlay')).not.toBeNull()
  expect(document.querySelector('.loading-dots')).not.toBeNull()
  expect(document.querySelector('.action.action-pending')).not.toBeNull()
  expect(screen.getByText('Waiting for image screening response from the service.')).toBeTruthy()

  // Cancel stops animations immediately
  click('Stop waiting')
  expect(document.querySelector('.scanfield.scanning')).toBeNull()
  expect(document.querySelector('.preview-scan-overlay')).toBeNull()
  expect(document.querySelector('.loading-dots')).toBeNull()
  expect(document.querySelector('.action.action-pending')).toBeNull()

  // Error stops animations immediately
  click('Run analysis')
  expect(document.querySelector('.scanfield.scanning')).not.toBeNull()
  await act(async () => { rejectReq(new TypeError('network down')) })
  expect(document.querySelector('.scanfield.scanning')).toBeNull()
  expect(document.querySelector('.preview-scan-overlay')).toBeNull()
  expect(screen.getByRole('alert').textContent).toContain('Cannot reach')

  // Retry succeeds and clears scanning state
  click('Retry analysis')
  await screen.findByText('Views disagree')
  expect(document.querySelector('.scanfield.scanning')).toBeNull()
  expect(document.querySelector('.preview-scan-overlay')).toBeNull()
  expect(fetcher).toHaveBeenCalledTimes(4)
  void resolveReq
})

it('applies amber inconclusive verdict styling even when mean face score looks strongly authentic or fake, and renders coverage bar', async () => {
  await workspace(async () => json({
    ...video,
    verdict: 'INCONCLUSIVE',
    reason: 'Insufficient face coverage.',
    scores: { mean_face_fake_score: 0.12, mean_full_image_fake_score: 0.85 },
    frame_statistics: { ...video.frame_statistics, usable_face_predictions: 3, face_coverage: 0.1875 },
  }))
  fireEvent.click(screen.getByRole('radio', { name: 'Video' }))
  upload('video')
  click('Run analysis')

  await screen.findByText('Inconclusive')
  const card = document.querySelector('.verdict-card')
  expect(card.getAttribute('data-verdict-tone')).toBe('inconclusive')
  expect(screen.getByText('Request: complete')).toBeTruthy()
  const coverageCard = document.querySelector('.coverage-card')
  expect(coverageCard.getAttribute('data-coverage-tone')).toBe('low')
  expect(coverageCard.querySelector('strong').style.color).toBe('rgb(248, 113, 113)')
  expect(screen.getAllByText(/18\.8%/).length).toBe(2)
  expect(screen.getByText('3 of 16 analyzed')).toBeTruthy()
})

it('handles missing face scores cleanly and distinguishes video pending messaging', async () => {
  let resolveVideo
  await workspace(() => new Promise(resolve => { resolveVideo = resolve }))
  fireEvent.click(screen.getByRole('radio', { name: 'Video' }))
  upload('video')
  click('Run analysis')
  expect(screen.getByText('Analyzing video…')).toBeTruthy()
  expect(screen.getByText('Waiting for video screening response from the service.')).toBeTruthy()

  await act(async () => {
    resolveVideo(json({
      ...video,
      status: 'partial',
      verdict: 'INCONCLUSIVE',
      scores: { mean_face_fake_score: null, mean_full_image_fake_score: 0.8 },
    }))
  })
  await screen.findByText('Request: partial')
  expect(document.querySelector('.primary-score-number').textContent).toBe('Unavailable')
  expect(document.querySelector('.verdict-card').getAttribute('data-verdict-tone')).toBe('inconclusive')
})

it('shows Download PDF Report only on completion, preserves report identity across clicks, and handles errors/stale selection', async () => {
  let resolvePending
  await workspace(
    async () => json(image),
    () => new Promise(resolve => { resolvePending = resolve }),
    async () => json(video),
  )

  // Standby: no Download PDF Report button
  expect(screen.queryByRole('button', { name: /Download PDF Report/i })).toBeNull()

  // Complete image analysis
  const fileA = upload('image', 'first.png')
  click('Run analysis')
  const dlBtn = await screen.findByRole('button', { name: /Download PDF Report/i })

  const genSpy = vi.spyOn(reportUtil, 'generatePdfReport')
  let resolvePdf
  genSpy.mockImplementationOnce(() => new Promise(resolve => { resolvePdf = resolve }))
  click('Download PDF Report')
  expect(screen.getByRole('button', { name: /Generating PDF/i }).disabled).toBe(true)
  await waitFor(() => expect(resolvePdf).toBeTypeOf('function'))
  await act(async () => { resolvePdf({ filename: 'f.pdf' }) })

  // Second click for the same completed analysis retains identical reportMeta identity
  genSpy.mockResolvedValueOnce({ filename: 'f.pdf' })
  click('Download PDF Report')
  await waitFor(() => expect(genSpy).toHaveBeenCalledTimes(2))
  expect(genSpy.mock.calls[0][0].reportMeta).toEqual(genSpy.mock.calls[1][0].reportMeta)
  expect(genSpy.mock.calls[0][0].file).toBe(fileA)

  // PDF generation error shows alert without clearing displayed screening result
  genSpy.mockRejectedValueOnce(new Error('canvas failure'))
  click('Download PDF Report')
  expect((await screen.findByRole('alert')).textContent).toContain('Unable to generate the PDF report')
  expect(screen.getByText('Possible signs of AI or editing')).toBeTruthy()

  // Selecting a new file clears result & hides Download PDF Report (stale protection)
  upload('image', 'second.png')
  expect(screen.queryByRole('button', { name: /Download PDF Report/i })).toBeNull()

  // Pending state also keeps Download PDF Report hidden
  click('Run analysis')
  expect(screen.queryByRole('button', { name: /Download PDF Report/i })).toBeNull()
  click('Stop waiting')

  // Switching to video and receiving INCONCLUSIVE enables Download PDF Report with new reportId
  fireEvent.click(screen.getByRole('radio', { name: 'Video' }))
  upload('video', 'clip.mp4')
  click('Run analysis')
  await screen.findByText('Inconclusive')
  expect(dlBtn).toBeTruthy()
  expect(screen.getByRole('button', { name: /Download PDF Report/i })).toBeTruthy()

  genSpy.mockResolvedValueOnce({ filename: 'v.pdf' })
  click('Download PDF Report')
  await waitFor(() => expect(genSpy).toHaveBeenCalledTimes(4))
  expect(genSpy.mock.calls[3][0].mode).toBe('video')
  expect(genSpy.mock.calls[3][0].reportMeta.reportId).not.toBe(genSpy.mock.calls[0][0].reportMeta.reportId)

  genSpy.mockRestore()
  void resolvePending
})

it('applies dynamic score colors to primary and diagnostic scores on image and video views', async () => {
  await workspace(async () => json(image))
  upload()
  click('Run analysis')
  await screen.findByText('Views disagree')

  const scoreNumbers = Array.from(document.querySelectorAll('.metrics .score-number')).map(el => ({
    text: el.textContent,
    color: el.style.color,
  }))
  // 0.720 -> #FB923C -> rgb(251, 146, 60); 0.310 -> #A3E635 -> rgb(163, 230, 53)
  expect(scoreNumbers).toEqual([
    { text: '0.720', color: 'rgb(251, 146, 60)' },
    { text: '0.310', color: 'rgb(163, 230, 53)' },
  ])
  expect(document.querySelector('.verdict-card').getAttribute('data-verdict-tone')).toBe('manipulated')
})

it('does not claim that an unflagged image is authentic', async () => {
  const unflagged = { ...image, full_image: { prediction: 'real', fake_probability: 0.012, real_probability: 0.988 } }
  await workspace(async () => json(unflagged))
  upload()
  click('Run analysis')
  await screen.findByText('This does not prove the image is real. Images from newer AI tools are often missed.')
  expect(screen.getAllByText('No known AI traces found').length).toBeGreaterThan(0)
  expect(screen.queryByText(/appears authentic/i)).toBeNull()
  expect(screen.queryByText(/authenticity signal/i)).toBeNull()
})
