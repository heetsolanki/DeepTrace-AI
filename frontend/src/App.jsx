import { useRef } from 'react'
import { useAnalysis, useService } from './useAnalysis'
import UploadPanel from './components/UploadPanel'
import Results from './components/Results'
import Icon from './components/Icon'

const statusLabels = { checking: 'Checking service', online: 'Service online', unavailable: 'Model unavailable', offline: 'Service offline' }
function Header({ service, refresh }) {
  return <header className="topbar"><div className="shell flex items-center justify-between gap-3">
    <div className="brand"><span className="brand-icon"><Icon name="mark" size={34}/></span><span>DeepTrace<span className="brand-ai"> AI</span></span></div>
    <div className="service"><span className={'service-label ' + service.state} role="status"><i/>{statusLabels[service.state]}</span>
      <button className="refresh" onClick={refresh} aria-label="Check service again" title="Check service again"><Icon name="refresh" size={15}/></button>
    </div></div></header>
}
function Disclaimer() {
  return <aside className="disclaimer"><span className="info-box"><Icon name="shield" size={20}/></span>
    <div><h2>Experimental screening</h2><p>Model signals can be incomplete or misleading. A screening result cannot establish whether media is authentic.</p></div></aside>
}
export default function App() {
  const { service, refresh } = useService()
  const analysis = useAnalysis(refresh)
  const input = useRef(null)
  return <><Header service={service} refresh={refresh}/><main className="shell">
    <div className="hero"><div className="eyebrow"><span/>Forensic workspace</div><h1>Media analysis</h1>
      <p>Screen images and videos for signs of digital manipulation.</p></div>
    <div className="workspace"><UploadPanel analysis={analysis} inputRef={input} ready={service.state === 'online'}/>
      <Results analysis={analysis} onReset={() => { analysis.select([]); input.current?.focus() }}/></div>
    <Disclaimer/>
  </main></>
}
