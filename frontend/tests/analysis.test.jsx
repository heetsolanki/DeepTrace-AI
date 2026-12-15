import { expect, it, vi } from 'vitest'
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import App from '../src/App'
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
  expect(screen.getByText('Suggests manipulation')).toBeTruthy()
  expect(screen.getByText('0.310')).toBeTruthy()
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
it.each([['LIKELY_AUTHENTIC','Likely authentic'],['POTENTIALLY_MANIPULATED','Potentially manipulated']])(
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
  expect(screen.getByText('Suggests manipulation')).toBeTruthy()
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
