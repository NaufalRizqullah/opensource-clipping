import { lazy, Suspense, useEffect, useState } from 'react'
import { Routes, Route, NavLink, useMatch, Navigate } from 'react-router-dom'
import { Activity, Clapperboard, LibraryBig, Plus, Settings2, Sparkles } from 'lucide-react'
import AutoClip from './editor/AutoClip'
import Dashboard from './pages/Dashboard'
import NewJob from './pages/NewJob'
import JobDetail from './pages/JobDetail'
import Settings from './pages/Settings'
import LocalImport from './editor/LocalImport'
import OfflineStatus from './editor/OfflineStatus'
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
  const libraryOnly = offline && !config.ready
  const auto = offline && config.ready && config.capabilities?.generation
  const generate = auto && <NavLink to="/auto" className={nav}><Sparkles size={17}/> Auto Clip</NavLink>
  if (libraryOnly && match) return <Navigate replace to={'/job/'+match.params.jobId}/>
  const showStatus = <NavLink to="/offline" className={nav}>
    <Activity size={17}/> Status offline
    {config.issues?.length > 0 && <span className="offline-count">{config.issues.length}</span>}
  </NavLink>
  return (
    <div className="app-layout">
      <aside className="sidebar">
        <div className="sidebar-brand">
          <h1><Clapperboard size={21} /> OSC Web</h1>
          <p>{auto ? 'Auto Clip dan editor lokal' : offline ? 'Editor lokal • Offline' : 'AI Auto-Clipper'}</p>
        </div>
        <nav className="sidebar-nav">
          <NavLink to="/" end className={nav}><LibraryBig size={17} /> {offline ? 'Pustaka' : 'Dashboard'}</NavLink>
          {generate}
          {!libraryOnly && <NavLink to="/new" className={nav}><Plus size={17} /> {offline ? 'Buka video lokal' : 'New Job'}</NavLink>}
          {offline && showStatus}
          {!offline && <NavLink to="/settings" className={nav}><Settings2 size={17} /> Settings</NavLink>}
        </nav>
      </aside>
      <main className="main-content">
        {offline && <nav className="offline-mobile">
          <NavLink to="/" end className={nav}><LibraryBig size={17}/> Pustaka</NavLink>{generate}{showStatus}
        </nav>}
        {libraryOnly && <p className="offline-warning" role="status">Mode baca saja. Anda dapat mengunduh video asli dari pustaka.</p>}
        <Routes>
          <Route path="/" element={<Dashboard offline={offline} libraryOnly={libraryOnly} auto={auto} />} />
          {auto && <Route path="/auto" element={<AutoClip links={config.capabilities.link_import}/>}/>}
          {!libraryOnly && <Route path="/new" element={offline ? <LocalImport /> : <NewJob editor={config.ready} />} />}
          {offline && <Route path="/offline" element={<OfflineStatus config={config} />} />}
          {config.ready && <Route path="/local" element={<LocalImport />} />}
          <Route path="/job/:jobId" element={<JobDetail editor={config.ready} offline={offline} auto={auto}/>} />
          {!offline && <Route path="/settings" element={<Settings />} />}
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
    </div>
  )
}
