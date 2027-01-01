import { memo, useEffect, useRef, useState } from 'react'
import { Pause, Play, Volume2, VolumeX } from 'lucide-react'
import { request } from './http'
import { clock } from './words'
import { readCues, TextCues } from './TextCues'
import { cacheCaptions, captionWindows } from './captionCache'

const safeKey = 'osc.editor.safePreview'

function preferLocalFrames() {
  try { return localStorage.getItem(safeKey) === '1' } catch { return false }
}

function useSubtitles(video, base, draft, fonts, info, paused, time, framingPending) {
  const [safe,setSafe] = useState(preferLocalFrames)
  const [failed,setFailed] = useState(false)
  const fallback = safe || failed || !window.OffscreenCanvas || !window.Worker
  function switchPreview() {
    const next = !safe
    setSafe(next)
    setFailed(false)
    setError('')
    try { localStorage.setItem(safeKey, next ? '1' : '0') } catch { /* session only */ }
  }
  const [player, setPlayer] = useState(null)
  const layer = useRef(null)
  const [prepared, setPrepared] = useState(null)
  const [cues, setCues] = useState([])
  const [error, setError] = useState('')
  const [frame, setFrame] = useState(null)
  useEffect(() => {
    if (!video || fallback) return
    let closed = false, instance
    const lost = () => { if (!closed) setFailed(true) }
    const timeout = setTimeout(lost, 12000)
    async function start() {
      const {default: JASSUB} = await import('jassub')
      const files = await Promise.all([...new Set(Object.values(fonts).flat())].map(async name =>
        new Uint8Array(await request('/api/editor/fonts/' + name, null, {type:'arrayBuffer'}))))
      if (closed) return
      // Drive libass manually. The video clock only selects decoded images.
      // Rasterize in output coordinates so panel resizes reuse the same cache.
      const canvas = document.createElement('canvas')
      const scale = Math.min(1,1920/Math.max(info.width,info.height))
      canvas.width = Math.round(info.width*scale)
      canvas.height = Math.round(info.height*scale)
      instance = new JASSUB({canvas, fonts:files, queryFonts:false, defaultFont:'Montserrat',
        subContent:'[Script Info]\nScriptType: v4.00+\n[Events]\n'})
      instance._ro.disconnect()
      instance._worker.addEventListener('error',lost)
      await instance.ready
      if (closed) return
      await instance.renderer._resizeCanvas(canvas.width,canvas.height,info.width,info.height)
      clearTimeout(timeout)
      if (!closed) setPlayer(instance)
    }
    start().catch(lost)
    return () => {
      closed = true
      clearTimeout(timeout)
      instance?._worker.removeEventListener('error',lost)
      setPrepared(null)
      setPlayer(null)
      instance?.destroy().catch(() => {})
    }
  }, [video, fonts, fallback, info.width, info.height])

  useEffect(() => {
    setPrepared(null)
    if (!video || (!player && !fallback) || draft.words.some(w => !w.text.trim())) return
    const controller = new AbortController()
    const {signal} = controller
    let dispose, watchdog
    const fail = () => { if (!signal.aborted) setFailed(true) }
    const timer = setTimeout(async () => {
      try {
        const ass = await request(base + '/preview-ass', draft, {type:'text', signal})
        if (signal.aborted) return
        const cues = readCues(ass)
        if (fallback) {
          setCues(cues)
        } else {
          watchdog = setTimeout(fail,12000)
          await player.renderer.setTrack(ass)
          if (signal.aborted || !layer.current) return
          dispose = cacheCaptions({
            video, layer:layer.current, windows:captionWindows(cues), renderer:player.renderer,
            onReady() { clearTimeout(watchdog); setPrepared(draft) }, onError:fail
          })
        }
        if (signal.aborted) return
        setError('')
      } catch (err) {
        if (signal.aborted) return
        if (err.status || fallback) setError(err.message)
        else setFailed(true)
      }
    }, 200)
    return () => {clearTimeout(timer); clearTimeout(watchdog); controller.abort(); dispose?.()}
  }, [base, player, video, draft, fallback])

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
  const preparing = !fallback && !error && prepared !== draft && !draft.words.some(w => !w.text.trim()) &&
    !!(draft.headline || (draft.style.enabled && draft.words.length))
  return {frame, layer, preparing, cues, fallback, safe, error, switchPreview}
}

const Timeline = memo(function Timeline({words, duration}) {
  return <div className="ed-track">{words.map(w => <i key={w.id}
    style={{left:100*w.start/duration+'%',width:100*(w.end-w.start)/duration+'%'}}/>)}</div>
})

export default function Preview({base, draft, fonts, info, videoRef, time, setTime, seek, toggle, program, playTarget, requestPlay, waitingSource=false}) {
  const [video, setVideo] = useState(null)
  const [paused, setPaused] = useState(true)
  const [muted, setMuted] = useState(false)
  const [playError,setPlayError] = useState('')
  const {frame, layer, preparing:waitingCaptions, cues, fallback, safe, error, switchPreview} = useSubtitles(program.stale ? null : video, base, draft, fonts, info, paused, time,
    program.stale && !!draft.framing && !draft.composition)
  const preparing = waitingSource || waitingCaptions
  useEffect(() => {if (program.stale) videoRef.current?.pause()},[program.stale,videoRef])
  useEffect(() => {
    if (!playTarget) return
    if (program.stale || playTarget !== videoRef.current) return requestPlay(null)
    if (preparing) return
    requestPlay(null)
    setPlayError('')
    playTarget.play().catch(e => {
      if (e.name !== 'AbortError') setPlayError('Hasil belum siap. Coba putar lagi.')
    })
  },[playTarget,requestPlay,preparing,program.stale,videoRef])
  useEffect(() => {
    if (paused) return
    const target = videoRef.current
    if (target.requestVideoFrameCallback) {
      const present = (_,frame) => {
        setTime(Math.round(frame.mediaTime*1000))
        id = target.requestVideoFrameCallback(present)
      }
      let id = target.requestVideoFrameCallback(present)
      return () => target.cancelVideoFrameCallback(id)
    }
    let id
    const update = () => {
      setTime(Math.round(target.currentTime * 1000))
      id = requestAnimationFrame(update)
    }
    update()
    return () => cancelAnimationFrame(id)
  }, [paused, setTime, videoRef])
  return <section className="ed-preview">
    <div className="ed-shot">
      <div className="ed-video">
        <video ref={videoRef} src={program.src} playsInline muted={muted} aria-busy={preparing}
          onLoadedMetadata={e => { if (time) seek(Math.min(time,info.duration-1)) }}
          onLoadedData={e => setVideo(e.currentTarget)} onPlay={() => setPaused(false)}
          onPause={e => {setPaused(true); setTime(Math.round(e.currentTarget.currentTime*1000))}}
          onSeeked={e => setTime(Math.round(e.currentTarget.currentTime*1000))}
          onClick={toggle} />
        {!program.stale && !frame && <div className="ed-captions" aria-hidden="true" style={{'--ratio':info.width/info.height}}>
          {fallback ? <TextCues cues={cues} time={time}/> : <div ref={layer}/>}
        </div>}
        {frame && <img className="ed-frame" alt="Pratinjau frame lokal" src={frame}/>}
        {program.stale && <div className={'cut-stale'+(frame ? ' has-frame' : '')} role="status">
          <strong>{frame ? 'Frame lokal' : 'Belum diperbarui'}</strong>
          {program.error ? <><span>{program.error}</span><button onClick={program.retry}>Coba lagi</button></> : <span>Menyiapkan hasil…</span>}
        </div>}
      </div>
    </div>
    {fallback && <small role="status">{safe ? 'Mode aman aktif' : 'Subtitle langsung sederhana'} · Jeda untuk melihat tampilan FFmpeg lokal.</small>}
    {(error || playError) && <p role="alert">{error || playError}</p>}
    <div className="ed-transport">
      <div className="ed-row">
        <button title={paused ? 'Putar' : 'Jeda'} disabled={program.stale || (paused && preparing)} onClick={toggle}>{paused ? <Play size={17} fill="currentColor"/> : <Pause size={17}/>}</button>
        <span>{paused && preparing && !program.stale ? <small role="status">{waitingSource ? 'Menunggu sumber…' : 'Menyiapkan subtitle…'}</small> :
          <>{clock(time)} <small>/ {clock(info.duration)}</small></>}</span>
        <div className="ed-row ed-preview-actions">
          <button type="button" aria-pressed={safe} onClick={switchPreview}
            title={safe ? 'Kembali ke pratinjau standar' : 'Gunakan teks sederhana dan periksa hasil FFmpeg saat jeda'}>Mode aman</button>
          <button title="Suara" disabled={!info.audio} onClick={() => setMuted(!muted)}>{muted || !info.audio ? <VolumeX size={17}/> : <Volume2 size={17}/>}</button>
        </div>
      </div>
      <input type="range" min="0" max={info.duration} step="1" value={time} aria-label="Waktu video" onChange={e => seek(+e.target.value)} />
      <Timeline words={draft.words} duration={info.duration}/>
    </div>
  </section>
}
