import { afterEach, vi } from 'vitest'
import { cleanup } from '@testing-library/react'

Object.defineProperties(URL, {
  createObjectURL: { configurable: true, value: vi.fn(() => 'blob:preview') },
  revokeObjectURL: { configurable: true, value: vi.fn() },
})
afterEach(() => { cleanup(); vi.unstubAllGlobals(); vi.clearAllMocks() })
