import { lazy, Suspense, useEffect, useState } from 'react'
import { Routes, Route, NavLink, useMatch, Navigate } from 'react-router-dom'
import { Clapperboard, LibraryBig, Plus, Settings2 } from 'lucide-react'
import Dashboard from './pages/Dashboard'
import NewJob from './pages/NewJob'
import JobDetail from './pages/JobDetail'
import Settings from './pages/Settings'
import LocalImport from './editor/LocalImport'
import { request } from './editor/http'

const Editor = lazy(() => import('./editor/Editor'))
const nav = ({ isActive }) => 'nav-link' + (isActive ? ' active' : '')

export default function App() {
  const [config, setConfig] = useState(null)
  const match = useMatch('/job/:jobId/clip/:clipId/edit')
  useEffect(() => {
    request('/api/editor/ready').then(setConfig).catch(e => setConfig(e.status === 404 ? {} : {error: true}))
  }, [])
  const loading = <div className="empty-state"><div className="spinner" /></div>
  if (!config) return loading
  if (config.error) return <div className="empty-state">Web API belum siap. <button className="btn btn-secondary" onClick={() => location.reload()}>Coba lagi</button></div>
  if (match && config.ready) return <Suspense fallback={loading}>
    <Editor key={match.pathname} {...match.params} fonts={config.fonts} />
  </Suspense>
  const offline = config.offline
  return (
    <div className="app-layout">
      <aside className="sidebar">
        <div className="sidebar-brand">
          <h1><Clapperboard size={21} /> OSC Web</h1>
          <p>{offline ? 'Editor lokal • Offline' : 'AI Auto-Clipper'}</p>
        </div>
        <nav className="sidebar-nav">
          <NavLink to="/" end className={nav}><LibraryBig size={17} /> {offline ? 'Pustaka' : 'Dashboard'}</NavLink>
          <NavLink to="/new" className={nav}><Plus size={17} /> {offline ? 'Buka video lokal' : 'New Job'}</NavLink>
          {!offline && <NavLink to="/settings" className={nav}><Settings2 size={17} /> Settings</NavLink>}
        </nav>
      </aside>
      <main className="main-content">
        <Routes>
          <Route path="/" element={<Dashboard offline={offline} />} />
          <Route path="/new" element={offline ? <LocalImport /> : <NewJob editor={config.ready} />} />
          {config.ready && <Route path="/local" element={<LocalImport />} />}
          <Route path="/job/:jobId" element={<JobDetail editor={config.ready} offline={offline} />} />
          {!offline && <Route path="/settings" element={<Settings />} />}
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
    </div>
  )
}
