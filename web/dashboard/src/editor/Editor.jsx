import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { ArrowLeft, Captions, Check, Crop, Download, History, Layers, Redo2, RotateCcw, Scissors, Undo2, X } from 'lucide-react'
import { request } from './http'
import useDraft from './useDraft'
import Preview from './Preview'
import Transcript from './Transcript'
import StylePanel from './StylePanel'
import CutPanel from './CutPanel'
import FramePanel from './FramePanel'
import CompositionPanel from './CompositionPanel'
import useProgram from './useProgram'

const processing = item => ['queued','running','verifying'].includes(item.status)
const labels = {succeeded:'Siap', failed:'Gagal', cancelled:'Dibatalkan', interrupted:'Terputus', queued:'Mengantre', verifying:'Memeriksa', running:'Merender'}

function Workspace({base, initial, fonts, jobId}) {
  const [pending,setPending] = useState(false)
  const data = useDraft(base, initial, pending)
  const {draft, edit} = data
  const [time, setTime] = useState(0)
  const [tab, setTab] = useState('Subtitle')
  const [versions, setVersions] = useState(initial.versions)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [invalidFrame, invalid] = useState(false)
  const [media, setSource] = useState(initial.source)
  const source = draft.composition ? {...media,intro:draft.composition.intro} : media
  const composing = tab === 'Komposisi'
  const [view, setView] = useState(null)
  const video = useRef()
  const [playTarget, requestPlay] = useState(null)
  const dialog = useRef()
  const task = versions.find(processing)
  const program = useProgram(base,draft,initial)
  const {info} = program
  const cutting = tab === 'Potongan'
  const framing = tab === 'Bingkai'
  const pause = () => {requestPlay(null); video.current?.pause()}
  const toggle = () => {
    if (!video.current || program.stale) return
    if (video.current.paused && video.current !== playTarget) requestPlay(video.current)
    else pause()
  }
  const seek = ms => {video.current.currentTime = ms/1000; setTime(ms)}

  useEffect(() => {
    if (!task) return
    const timer = setTimeout(() => request(base + '/versions').then(setVersions)
      .catch(() => setVersions(items => [...items])), 600)
    return () => clearTimeout(timer)
  }, [versions, task, base])
  useEffect(() => {
    const onKey = e => {
      if (dialog.current?.open || e.target.closest('input, textarea, select, a')) return
      if (!cutting && e.code === 'Space' && !e.target.closest('button')) {e.preventDefault(); toggle()}
      if (!pending && (e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault()
        if (e.shiftKey) data.redo()
        else data.undo()
      }
    }
    window.addEventListener('keydown',onKey)
    return () => window.removeEventListener('keydown',onKey)
  })

  async function run(action) {
    setBusy(true)
    setError('')
    try {await action()} catch (err) {setError(err.message)}
    finally {setBusy(false)}
  }
  function exportVideo(retry) {
    run(async () => {
      const version = retry ? retry.version : await data.flush()
      await request(base + '/exports', {version, key:crypto.randomUUID(), ...(retry && {retry:retry.id})})
      setVersions(await request(base + '/versions'))
      setTab('Riwayat')
    })
  }
  function restore(id) {
    run(async () => {
      await data.restore(id)
      setTab('Subtitle')
    })
  }
  const download = id => base + '/media/' + id + '?download=true'
  const preview = <Preview key={program.src} {...{base,draft,fonts,info,time,setTime,seek,toggle,program,playTarget,requestPlay}} videoRef={video}/>
  return <main className="ed" data-tab={tab}>
    <header className="ed-row">
      <Link to={'/job/' + jobId} aria-label="Kembali ke klip" aria-disabled={pending}
        title={pending ? 'Terapkan atau batalkan perubahan komposisi dahulu' : 'Kembali ke klip'}
        onClick={e=>{if (pending) e.preventDefault()}}><ArrowLeft size={19}/></Link>
      <div className="ed-title"><strong>Edit klip</strong><small>{info.width} × {info.height} · MP4</small></div>
      <button className="ed-mode" disabled={pending || busy || !source?.baseline?.length} aria-pressed={cutting} onClick={() => {pause();setTab(cutting ? 'Subtitle' : 'Potongan')}}>
        {cutting ? <><Captions/> Subtitle</> : <><Scissors/> Potongan</>}
      </button>
      <button className="ed-mode" disabled={pending || busy || !source?.baseline?.length} aria-pressed={framing}
        onClick={() => {pause();setTab(framing ? 'Subtitle' : 'Bingkai')}}>
        {framing ? <><Captions/> Subtitle</> : <><Crop/> Bingkai</>}
      </button>
      <button className="ed-mode" disabled={busy || pending} aria-pressed={composing} onClick={()=>{pause();setTab(composing?'Subtitle':'Komposisi')}}>
        {composing ? <><Captions/> Subtitle</> : <><Layers/> Komposisi</>}
      </button>
      <button title="Urungkan" disabled={pending || !data.canUndo} onClick={data.undo}><Undo2/></button>
      <button title="Ulangi" disabled={pending || !data.canRedo} onClick={data.redo}><Redo2/></button>
      <span className="ed-row ed-status">{!pending && data.status === 'Tersimpan' && <Check size={15}/>}{pending?'Belum diterapkan':data.status}</span>
      <button className="ed-history-btn" disabled={pending} aria-pressed={tab === 'Riwayat'} onClick={() => setTab(tab === 'Riwayat' ? 'Tampilan' : 'Riwayat')}><History/> Riwayat</button>
      <button className="ed-primary" disabled={pending || !!task || busy || !!data.error || invalidFrame} onClick={() => exportVideo()}>
        <Download/>{task ? task.progress + '%' : 'Ekspor MP4'}</button>
    </header>
    {(data.error || error) && <div className="ed-row ed-warning" role="alert">{data.error?.message || error}
      {data.error?.status === 409 ? <button onClick={() => window.location.reload()}>Muat ulang draf</button> :
        data.error ? <button onClick={() => run(data.flush)}>Simpan lagi</button> : <button onClick={() => setError('')}>Tutup</button>}
    </div>}
    {cutting ? <CutPanel {...{base,source,setSource,data,time,seek,toggle,video,program,requestPlay}}>{preview}</CutPanel> :
    framing ? <FramePanel {...{base,source,initial,data,time,seek,pause,program,invalid,video}}>{preview}</FramePanel> :
    composing ? <CompositionPanel {...{base,source,initial,data,time,seek,pause,program,video,fonts,setPending,requestPlay}}>{preview}</CompositionPanel> :
    <div className="ed-grid">
      {preview}
      <nav className="ed-tabs">
        {['Subtitle','Tampilan','Riwayat'].map(name => <button key={name} aria-pressed={name === tab} onClick={() => setTab(name)}>{name}</button>)}
      </nav>
      <Transcript words={draft.words} change={(words,key) => edit({...draft,words},key)}
        time={time} duration={info.duration} seek={seek} pause={pause}/>
      {tab !== 'Riwayat' ? <StylePanel style={draft.style} fonts={fonts}
        edit={(patch,key) => edit({...draft,style:{...draft.style,...patch}},key)}/> :
        <section className="ed-panel ed-history">
          <h3 className="ed-row"><History size={17}/> Riwayat <button title="Tutup riwayat" onClick={() => setTab('Tampilan')}><X/></button></h3>
          {[{id:'original',status:'succeeded'}, ...versions].map((item,i) => <article key={item.id}>
            <div className="ed-row"><strong>{i ? 'Ekspor ' + (versions.length-i+1) + ' · Draf ' + item.version : 'Video asli'}</strong>
              <small>{labels[item.status]}</small></div>
            {item.error && <p>{item.error}</p>}
            {item.thumbnail && item.status === 'succeeded' &&
              <img className="ed-thumb" alt="Cuplikan ekspor" loading="lazy" src={base+'/versions/'+item.id+'/thumbnail'}/>}
            {processing(item) ? <>
              <progress max="100" value={item.progress}/>
              <button onClick={() => run(() => request(base + '/tasks/' + item.id + '/cancel', {}))}>Batalkan ekspor</button>
            </> : item.status === 'succeeded' ? <>
              <div className="ed-row">
                <button onClick={() => {pause(); setView(item.id); dialog.current.showModal()}}>Putar</button>
                <a href={download(item.id)} download><Download size={15}/>{i ? 'Unduh versi ini' : 'Unduh asli'}</a>
              </div>
              <button disabled={busy} onClick={() => restore(item.id)}><RotateCcw/> Pulihkan ke draf</button>
            </> : <button disabled={busy || !!task} onClick={() => exportVideo(item)}>Coba lagi</button>}
          </article>)}
        </section>}
    </div>}
    <dialog ref={dialog} onClose={() => setView(null)}>
      <button onClick={() => dialog.current.close()}><X/> Tutup</button>
      {view && <video controls autoPlay src={base + '/media/' + view}/>}
    </dialog>
  </main>
}

export default function Editor({jobId, clipId, fonts}) {
  const base = '/api/jobs/' + encodeURIComponent(jobId) + '/clips/' + encodeURIComponent(clipId)
  const [initial, setInitial] = useState(null)
  const [error,setError] = useState('')
  useEffect(() => {
    request(base + '/editor').then(setInitial).catch(e => setError(e.message))
  }, [base])
  if (error || initial?.editable === false) return <div className="empty-state">
    <p>{error || 'Master bersih tidak tersedia.'}</p>
    {initial && <div className="ed-row"><a className="btn btn-secondary" href={base + '/media/original?download=true'}>Unduh asli</a>
      {initial.versions.filter(item => item.status === 'succeeded').map(item =>
        <a className="btn btn-secondary" key={item.id} href={base + '/media/' + item.id + '?download=true'}>Unduh draf {item.version}</a>)}
    </div>}
    <Link className="btn btn-secondary" to={'/job/' + jobId}>Kembali ke klip</Link>
  </div>
  return initial ? <Workspace {...{base,initial,fonts,jobId}}/> : <div className="empty-state"><div className="spinner"/></div>
}
