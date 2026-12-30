import { memo, useEffect, useState } from 'react'
import { Pause, Play, Volume2, VolumeX } from 'lucide-react'
import { request } from './http'
import { clock } from './words'

function useSubtitles(video, base, draft, fonts, info, paused, time, framingPending) {
  const [fallback, setFallback] = useState(() => !window.OffscreenCanvas || !window.Worker)
  const [renderer, setRenderer] = useState(null)
  const [error, setError] = useState('')
  const [frame, setFrame] = useState(null)
  useEffect(() => {
    if (!video || fallback) return
    let closed = false, instance
    const timeout = setTimeout(() => setFallback(true), 12000)
    async function start() {
      const {default: JASSUB} = await import('jassub')
      const files = await Promise.all([...new Set(Object.values(fonts).flat())].map(async name =>
        new Uint8Array(await request('/api/editor/fonts/' + name, null, {type:'arrayBuffer'}))))
      if (closed) return
      instance = new JASSUB({video, fonts:files, queryFonts:false, defaultFont:'Montserrat',
        subContent:'[Script Info]\nScriptType: v4.00+\n[Events]\n'})
      await instance.ready
      if (closed) return
      await instance.resize(true)
      clearTimeout(timeout)
      if (!closed) setRenderer(instance)
    }
    start().catch(() => { if (!closed) setFallback(true) })
    return () => {
      closed = true
      clearTimeout(timeout)
      setRenderer(null)
      instance?.destroy().catch(() => {})
    }
  }, [video, fonts, fallback])

  // Playback is handled by the worker. Refresh the overlay even on a paused frame.
  useEffect(() => {
    if (!video || !renderer || fallback || draft.words.some(w => !w.text.trim())) return
    const controller = new AbortController()
    const {signal} = controller
    const timer = setTimeout(async () => {
      try {
        const ass = await request(base + '/preview-ass', draft, {type:'text', signal})
        if (signal.aborted) return
        await renderer.renderer.setTrack(ass)
        if (signal.aborted) return
        await renderer.manualRender({expectedDisplayTime:performance.now(), mediaTime:video.currentTime,
          width:video.videoWidth, height:video.videoHeight}, true)
        setError('')
      } catch (err) {
        if (!signal.aborted) err.status ? setError(err.message) : setFallback(true)
      }
    }, 200)
    return () => {clearTimeout(timer); controller.abort()}
  }, [base, renderer, video, draft, fallback])

  const still = framingPending || (video && fallback && paused) ? time : null
  useEffect(() => {
    if (still == null) return
    const controller = new AbortController()
    let url
    const timer = setTimeout(async () => {
      try {
        const ms = Math.min(still, Math.max(0,info.duration-40))
        const blob = await request(base + '/preview-frame?ms=' + ms, draft, {type:'blob', signal:controller.signal})
        if (!controller.signal.aborted) {
          url = URL.createObjectURL(blob)
          setFrame(url)
          setError('')
        }
      } catch (err) { if (!controller.signal.aborted && !framingPending) setError(err.message) }
    }, framingPending ? 140 : 220)
    return () => {clearTimeout(timer); controller.abort(); if (url) URL.revokeObjectURL(url); setFrame(null)}
  }, [still, base, draft, info.duration, framingPending])
  return {frame, fallback, error}
}

const Timeline = memo(function Timeline({words, duration}) {
  return <div className="ed-track">{words.map(w => <i key={w.id}
    style={{left:100*w.start/duration+'%',width:100*(w.end-w.start)/duration+'%'}}/>)}</div>
})

export default function Preview({base, draft, fonts, info, videoRef, time, setTime, seek, toggle, program}) {
  const [video, setVideo] = useState(null)
  const [paused, setPaused] = useState(true)
  const [muted, setMuted] = useState(false)
  const {frame, fallback, error} = useSubtitles(program.stale ? null : video, base, draft, fonts, info, paused, time,
    program.stale && !!draft.framing && !draft.composition)
  useEffect(() => {if (program.stale) videoRef.current?.pause()},[program.stale,videoRef])
  useEffect(() => {
    if (paused) return
    let id
    const update = () => {
      setTime(Math.round(videoRef.current.currentTime * 1000))
      id = requestAnimationFrame(update)
    }
    update()
    return () => cancelAnimationFrame(id)
  }, [paused, setTime, videoRef])
  return <section className="ed-preview">
    <div className="ed-shot">
      <div className="ed-video">
        <video ref={videoRef} src={program.src} playsInline muted={muted}
          onLoadedMetadata={e => { if (time) seek(Math.min(time,info.duration-1)) }}
          onLoadedData={e => setVideo(e.currentTarget)} onPlay={() => setPaused(false)}
          onPause={() => setPaused(true)} onSeeked={e => setTime(Math.round(e.currentTarget.currentTime*1000))}
          onClick={toggle} />
        {frame && <img alt="Pratinjau frame lokal" src={frame}/>}
        {program.stale && <div className={'cut-stale'+(frame ? ' has-frame' : '')} role="status">
          <strong>{frame ? 'Frame lokal' : 'Belum diperbarui'}</strong>
          {program.error ? <><span>{program.error}</span><button onClick={program.retry}>Coba lagi</button></> : <span>Menyiapkan hasil…</span>}
        </div>}
      </div>
    </div>
    {fallback && <small>Pratinjau frame lokal · Jeda untuk melihat subtitle.</small>}
    {error && <p role="alert">{error}</p>}
    <div className="ed-transport">
      <div className="ed-row">
        <button title={paused ? 'Putar' : 'Jeda'} disabled={program.stale} onClick={toggle}>{paused ? <Play size={17} fill="currentColor"/> : <Pause size={17}/>}</button>
        <span>{clock(time)} <small>/ {clock(info.duration)}</small></span>
        <button title="Suara" disabled={!info.audio} onClick={() => setMuted(!muted)}>{muted || !info.audio ? <VolumeX size={17}/> : <Volume2 size={17}/>}</button>
      </div>
      <input type="range" min="0" max={info.duration} step="1" value={time} aria-label="Waktu video" onChange={e => seek(+e.target.value)} />
      <Timeline words={draft.words} duration={info.duration}/>
    </div>
  </section>
}
