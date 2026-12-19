import { useCallback, useEffect, useRef, useState } from 'react'
import { analyze, getStatus } from './api'
import { prepareFile } from './upload'

export function createReportMeta() {
  const rawUuid = typeof globalThis.crypto?.randomUUID === 'function'
    ? globalThis.crypto.randomUUID().replace(/-/g, '')
    : `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 10)}`
  const reportId = `DT-${rawUuid.slice(0, 8).toUpperCase()}`
  const completedAt = new Date().toISOString()
  return { reportId, completedAt }
}

export function useService() {
  const [service, setService] = useState({ state: 'checking' })
  const active = useRef(null)
  const refresh = useCallback(async () => {
    active.current?.abort()
    const controller = new AbortController()
    active.current = controller
    setService({ state: 'checking' })
    try {
      const info = await getStatus(controller.signal)
      if (!controller.signal.aborted) setService({ state: info.model_loaded ? 'online' : 'unavailable', info })
    } catch {
      if (!controller.signal.aborted) setService({ state: 'offline' })
    }
  }, [])
  useEffect(() => {
    refresh()
    return () => active.current?.abort()
  }, [refresh])
  return { service, refresh }
}

export function useAnalysis(onModelUnavailable) {
  const [mode, setMode] = useState('image')
  const [file, setFile] = useState(null)
  const [state, setState] = useState({ phase: 'idle' })
  const active = useRef(null)
  const cancel = useCallback(() => {
    active.current?.abort()
    active.current = null
    setState({ phase: 'idle' })
  }, [])
  useEffect(() => () => active.current?.abort(), [])
  function select(files) {
    cancel()
    setFile(null)
    if (!files.length) return
    try {
      if (files.length !== 1) throw new Error('Choose one file at a time.')
      setFile(prepareFile(files[0], mode))
    } catch (err) {
      setState({ phase: 'invalid', message: err.message })
    }
  }
  function changeMode(next) {
    if (next === mode) return
    select([])
    setMode(next)
  }
  async function submit() {
    if (!file || active.current) return
    const submittedFile = file
    const submittedMode = mode
    const controller = new AbortController()
    active.current = controller
    setState({ phase: 'pending' })
    try {
      const result = await analyze(submittedMode, submittedFile, controller.signal)
      if (active.current === controller) {
        setState({
          phase: 'result',
          result,
          file: submittedFile,
          mode: submittedMode,
          reportMeta: createReportMeta(),
        })
      }
    } catch (err) {
      if (active.current === controller && !controller.signal.aborted) {
        setState({ phase: 'error', message: err.message, retryable: err.retryable })
        if (err.code === 'model_unavailable') onModelUnavailable()
      }
    } finally {
      if (active.current === controller) active.current = null
    }
  }
  return { mode, file, state, select, submit, cancel, changeMode }
}
