import { useState, useEffect } from 'react'
import { useParams, Link, useNavigate } from 'react-router-dom'
import { request } from '../editor/http'
import { Captions, Download } from 'lucide-react'
import { fetchJob, createSSEConnection } from '../api'

const STEPS = [
  { key: 'download', label: 'Download' },
  { key: 'transcribe', label: 'Transcribe' },
  { key: 'analyze', label: 'AI Analysis' },
  { key: 'metadata', label: 'Metadata' },
  { key: 'render', label: 'Render' },
  { key: 'done', label: 'Done' },
]

function JobDetail({editor, offline}) {
  const { jobId } = useParams()
  const [job, setJob] = useState(null)
  const [loading, setLoading] = useState(true)

  const [archive, setArchive] = useState([])
  const navigate = useNavigate()
  const [prepareError, setPrepareError] = useState('')
  async function prepare(rank) {
    try {
      const {id} = await request('/api/jobs/' + jobId + '/prepare/' + rank, {})
      navigate('/job/' + id)
    } catch (err) {setPrepareError(err.message)}
  }
  const local = job?.source === 'local'
  useEffect(() => {
    if (!editor || !job || local) return
    request('/api/jobs/' + jobId + '/generations').then(items =>
      setArchive(items.filter(item => !job.clips?.some(c => c.metadata?.editor_id === item.id)))
    ).catch(() => setArchive([]))
  }, [job, jobId, editor, local])

  useEffect(() => {
    let sse = null
    let closed = false

    const load = async () => {
      try {
        const data = await fetchJob(jobId)
        if (closed) return
        setJob(data)

        const terminal = ['completed', 'failed', 'cancelled']
        if (!terminal.includes(data.status)) {
          sse = createSSEConnection(jobId, (event) => {
            if (terminal.includes(event.type)) {
              sse.close()
              fetchJob(jobId).then(setJob)
            } else if (event.type === 'progress') {
              setJob(prev => prev ? { ...prev, status: event.status, progress: event.progress, error: event.error } : prev)
            }
          })
        }
      } catch (err) {
        console.error(err)
      } finally {
        setLoading(false)
      }
    }

    load()
    return () => { closed = true; sse?.close() }
  }, [jobId])

  // Also poll for updates
  useEffect(() => {
    if (!job) return
    const terminal = ['completed', 'failed', 'cancelled']
    if (terminal.includes(job.status)) return

    const interval = setInterval(async () => {
      try {
        const data = await fetchJob(jobId)
        setJob(data)
      } catch {}
    }, 3000)
    return () => clearInterval(interval)
  }, [jobId, job?.status])

  if (loading) return <div className="empty-state"><div className="spinner"></div></div>
  if (!job) return <div className="empty-state"><h3>Job not found</h3></div>

  const currentStep = job.progress?.step || ''
  const percent = job.progress?.percent || 0

  return (
    <div className="fade-in">
      <div className="page-header">
        <div>
          <h2>{local ? 'Video lokal' : 'Job #' + job.id}</h2>
          <p>{job.url || job.upload_filename?.replace(/^[a-f0-9]{12}_/, '') || 'Unknown source'}</p>
        </div>
        <div style={{ display: 'flex', gap: '8px' }}>
          <span className={`badge badge-${job.status}`}>{job.status}</span>
          {local || offline ? <Link to={offline ? '/new' : '/local'} className="btn btn-secondary btn-sm">Buka sumber lokal</Link>
            : <Link to="/new" state={{ reuseJob: job }} className="btn btn-secondary btn-sm">🔁 Clone & Rerun</Link>}
          <Link to="/" className="btn btn-ghost btn-sm">← Kembali</Link>
        </div>
      </div>

      {/* Progress */}
      {!['completed', 'failed', 'cancelled'].includes(job.status) && (
        <div className="card" style={{ marginBottom: '16px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '8px' }}>
            <span style={{ fontSize: '13px', fontWeight: 600 }}>Progress</span>
            <span style={{ fontSize: '13px', color: 'var(--accent-hover)' }}>{Math.round(percent)}%</span>
          </div>
          <div className="progress-bar-bg">
            <div className="progress-bar-fill" style={{ width: `${percent}%` }}></div>
          </div>
          {job.progress?.message && (
            <p style={{ fontSize: '12px', color: 'var(--text-secondary)', marginTop: '10px' }}>
              {job.progress.message}
            </p>
          )}
          <div className="progress-steps" style={{ marginTop: '14px' }}>
            {!local && STEPS.map(s => {
              const stepIdx = STEPS.findIndex(x => x.key === s.key)
              const currentIdx = STEPS.findIndex(x => x.key === currentStep)
              let cls = ''
              if (stepIdx < currentIdx) cls = 'done'
              else if (stepIdx === currentIdx) cls = 'active'
              return (
                <div key={s.key} className={`progress-step ${cls}`}>
                  <span className="step-dot"></span>
                  {s.label}
                </div>
              )
            })}
          </div>
        </div>
      )}

      {/* Error */}
      {job.error && (
        <div className="card" style={{ marginBottom: '16px', borderColor: 'rgba(239,68,68,0.2)' }}>
          <h3 style={{ color: 'var(--error)', fontSize: '14px', marginBottom: '8px' }}>❌ Error</h3>
          <p style={{ fontSize: '13px', color: 'var(--text-secondary)' }}>{job.error}</p>
        </div>
      )}

      {/* Clips */}
      {job.clips && job.clips.length > 0 && (
        <>
          <h3 style={{ fontSize: '16px', fontWeight: 700, marginBottom: '16px' }}>
            Hasil klip ({job.clips.length})
          </h3>
          <div className="clip-grid">
            {job.clips.map((clip, i) => (
              <div key={i} className="clip-card">
                <video className="clip-video" controls preload="metadata" src={clip.download_url} />
                <div className="clip-body">
                  <div className="clip-title">{clip.title || clip.title_en || `Clip ${clip.rank}`}</div>
                  <div className="clip-stats">
                    {clip.viral_score && <span className="viral-score">🔥 {clip.viral_score}</span>}
                    {clip.duration && <span>{Math.round(clip.duration)}s</span>}
                    {!local && <span>Rank #{clip.rank}</span>}
                  </div>
                  <div className="clip-actions">
                    {editor && (clip.metadata?.editor_id ?
                      <Link to={'/job/' + jobId + '/clip/' + clip.metadata.editor_id + '/edit'} className="btn btn-primary btn-sm"><Captions size={16} /> Edit subtitle</Link>
                      : job.config?.no_subs ? <button className="btn btn-secondary btn-sm" onClick={() => prepare(clip.rank)}>Siapkan bahan edit</button>
                      : <small>Teks menyatu dengan video atau master bersih belum tersedia.</small>)}
                    <a href={clip.download_url} download className="btn btn-secondary btn-sm"><Download size={16} /> Unduh asli</a>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </>
      )}

      {/* Log */}
      {prepareError && <p role="alert">{prepareError}</p>}
      {archive.length > 0 && <div className="card"><h3>Generasi sebelumnya</h3>
        {archive.map(item => <Link className="btn btn-secondary btn-sm" key={item.id}
          to={'/job/' + jobId + '/clip/' + item.id + '/edit'}>Klip {item.rank} · {item.generation.slice(0, 8)}</Link>)}
      </div>}
      {job.log && job.log.length > 0 && (
        <div style={{ marginTop: '24px' }}>
          <h3 style={{ fontSize: '14px', fontWeight: 700, marginBottom: '10px' }}>📋 Activity Log</h3>
          <div className="log-viewer">
            {job.log.map((line, i) => <div key={i}>{line}</div>)}
          </div>
        </div>
      )}
    </div>
  )
}

export default JobDetail
