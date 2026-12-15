import { expect, it, vi } from 'vitest'
import { analyze } from '../src/api'
import { json } from './fixtures'

it.each([
  [413,{ detail: { code:'image_dimensions_exceeded' } },'20 million'],
  [422,{ detail: [{ loc:['body','file'], msg:'Field required' }] },'upload was rejected'],
  [422,{ detail: { code:'video_duration_exceeded' } },'60 seconds'],
  [503,{ detail: { code:'model_unavailable' } },'model is unavailable'],
  [500,{ detail: 'private stack trace' },'HTTP 500'],
  [200,{},'unexpected response'],
])('handles HTTP %s safely', async (status, payload, expected) => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(json(payload, status)))
  await expect(analyze('image', new File(['x'],'x.png'))).rejects.toThrow(expected)
})
