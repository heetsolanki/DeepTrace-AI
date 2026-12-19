import { useEffect, useRef, useState } from 'react'
import { acceptList, fileSize, formatText, limits } from '../upload'
import Icon from './Icon'

function Preview({ file, mode, pending, onPixels }) {
  const [url, setUrl] = useState('')
  const [failed, setFailed] = useState(false)
  const [duration, setDuration] = useState(null)
  useEffect(() => {
    const next = URL.createObjectURL(file)
    setUrl(next)
    setFailed(false)
    setDuration(null)
    return () => URL.revokeObjectURL(next)
  }, [file])
  return <div className={'preview' + (pending && !failed ? ' is-scanning' : '')}>
    {failed ? <p>Preview unavailable in this browser.</p> : url && (mode === 'image' ?
      <img src={url} alt="Selected file preview" onError={() => setFailed(true)}
        onLoad={e => onPixels(e.currentTarget.naturalWidth * e.currentTarget.naturalHeight)} /> :
      <video src={url} controls preload="metadata" onError={() => setFailed(true)}
        onLoadedMetadata={e => setDuration(e.currentTarget.duration)} />)}
    {pending && !failed && <div className="preview-scan-overlay" aria-hidden="true">
      <span className="preview-scan-beam" />
    </div>}
    {Number.isFinite(duration) && <small>Video length · {duration.toFixed(1)} s</small>}
  </div>
}
export function ModeSelector({ mode, onChange }) {
  return <fieldset><legend className="field-label">Analysis mode</legend>
    <div className="modes">{['image','video'].map(value => <label key={value} className={mode === value ? 'selected' : ''}>
      <input type="radio" name="mode" value={value} checked={mode === value} onChange={() => onChange(value)} />
      <Icon name={value} size={17}/>{value === 'image' ? 'Image' : 'Video'}
    </label>)}</div>
  </fieldset>
}
export function Notice({ children }) {
  return <p className="notice" role="alert"><Icon name="info" size={16}/>{children}</p>
}
export default function UploadPanel({ analysis, ready, inputRef }) {
  const { mode, file, state, select, changeMode, submit, cancel } = analysis
  const [over, setOver] = useState(false)
  const [oversized, setOversized] = useState(null)
  const dragDepth = useRef(0)
  const isTooLarge = file && oversized === file
  const pending = state.phase === 'pending'
  const retry = state.phase === 'error' && state.retryable
  const choose = () => inputRef.current?.click()
  const reset = () => { select([]); inputRef.current?.focus() }
  const onSelect = files => { setOversized(null); select(files) }
  return <section className="panel input-panel" aria-labelledby="source-title">
    <div className="panel-head"><Icon name="folder"/><h2 id="source-title">Media input</h2></div>
    <div className="panel-body">
      <ModeSelector mode={mode} onChange={changeMode}/>
      <div className="field-label upload-label">Source file</div>
      <input ref={inputRef} type="file" aria-label={`Choose ${mode} file`} className="hidden-picker"
        aria-describedby="format-guide" accept={acceptList(mode)} onChange={e => {
          if (e.target.files.length) onSelect(Array.from(e.target.files))
          e.target.value = ''
        }}/>
      <div className={'dropzone ' + (over ? 'dragover ' : '') + (file ? 'has-file' : '')}
        onDragEnter={e => { e.preventDefault(); dragDepth.current++; setOver(true) }}
        onDragLeave={e => { e.preventDefault(); if (--dragDepth.current <= 0) setOver(false) }}
        onDragOver={e => e.preventDefault()} onDrop={e => {
          e.preventDefault(); dragDepth.current = 0; setOver(false); onSelect(Array.from(e.dataTransfer.files))
        }}>
        {file ? <><Preview file={file} mode={mode} pending={pending} onPixels={pixels => setOversized(pixels > 20_000_000 ? file : null)}/>
          <strong className="filename">{file.name}</strong><small>{fileSize(file.size)}</small>
          <div className="flex gap-4"><button type="button" onClick={choose} className="text-btn">Replace file</button>
            <button type="button" onClick={reset} className="text-btn">Remove</button></div></> :
        <><span className="upload-icon"><Icon name="upload" size={25}/></span>
          <strong>Drop your {mode} here</strong>
          <small>or choose a file from your device</small>
          <button type="button" className="browse" onClick={choose}><Icon name="folder" size={15}/>Browse files</button></>}
      </div>
      <p id="format-guide" className="format-guide"><span>{formatText[mode]}</span><span>Max {limits[mode]} MiB{mode === 'video' && ' · 60 s'}</span></p>
      {isTooLarge && <Notice>Resize the image to 20 million pixels or fewer.</Notice>}
      {['invalid','error'].includes(state.phase) && <Notice>{state.message}</Notice>}
      <div className="action-row">{pending ? <div className="action-pending-group">
        <button type="button" className="action action-pending" disabled aria-busy="true">
          <span className="btn-spinner" aria-hidden="true"/>
          <Icon name="scan" size={18} className="btn-scan-pulse"/>
          <span>{mode === 'video' ? 'Screening video…' : 'Screening image…'}</span>
        </button>
        <button type="button" className="cancel-action" onClick={cancel}>Stop waiting</button>
      </div> :
        <button type="button" className="action" disabled={!ready || !file || isTooLarge || (state.phase === 'error' && !retry)}
          onClick={submit}><Icon name="scan" size={19}/>{retry ? 'Retry analysis' : 'Run analysis'}<Icon name="arrow" size={17}/></button>}</div>
    </div>
  </section>
}
