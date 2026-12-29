import { useEffect, useRef, useState } from 'react'
import { ArrowDown, ArrowUp, ChevronFirst, ChevronLast, Copy, Magnet, Pause, Play, Plus, Scissors, Trash2 } from 'lucide-react'
import { request } from './http'
import { uploadVideo } from '../api'
import { clock } from './words'
import { clamp, frames, fps, length, ms, program as ordered, removeRange, snapToWord, toSource } from './cuts'
import SourceWords from './SourceWords'
import Waveform from './Waveform'
import './cuts.css'

function Stamp({label,value,change}) {
  const [text,setText] = useState(String(ms(value)/1000))
  useEffect(()=>setText(String(ms(value)/1000)),[value])
  return <label>{label}<input type="number" step=".001" min="0" value={text}
    onChange={e=>setText(e.target.value)}
    onKeyDown={e=>{if (e.key==='Enter') e.currentTarget.blur()}}
    onBlur={()=>{
      if (text && Number.isFinite(+text)) change(Math.round(+text*fps))
      setText(String(ms(value)/1000))
    }}/></label>
}

export default function CutPanel({base,source,setSource,data,time,seek,toggle,video,program,children}) {
  const cuts = data.draft.cuts || source.baseline
  const parts = ordered(cuts, source.intro)
  const fromResult = toSource(parts,frames(time))
  const [selected,select] = useState(()=>Math.max(0,parts.findIndex(p=>p.id===fromResult?.id)))
  const index = Math.min(selected,cuts.length-1)
  const part = cuts[index]
  const [range,setRange] = useState(part)
  const [position,setPosition] = useState(fromResult?.frame ?? part.first)
  const [playing,setPlaying] = useState(false)
  const [snap,setSnap] = useState(true)
  const [words,setWords] = useState([])
  const [gaps,setGaps] = useState([])
  const [monitor,setMonitor] = useState('source')
  const [busy,setBusy] = useState(false)
  const [error,setError] = useState('')
  const [proxy,setProxy] = useState(!source.direct)
  const [ready,setReady] = useState(source.direct)
  const [note,setNote] = useState('')
  const control = useRef(null)
  const sourceVideo = useRef()
  const until = useRef(null)
  const previous = useRef(data.draft)
  previous.current = data.draft
  const resultFrame = monitor === 'result'
  const net = cuts.reduce((sum,cut)=>sum+length(cut),0)

  async function reconnect(file) {
    if (!file) return
    setBusy(true)
    setError('')
    try {
      const {upload_id}=await uploadVideo(file)
      const restored=await request(base+'/relink',{upload_id})
      setSource(restored)
      setProxy(!restored.direct)
      setReady(restored.direct)
      program.retry()
    } catch (err) {setError(err.message)}
    finally {setBusy(false)}
  }

  function go(frame) {
    const target = clamp(frame,0,source.frames)
    video.current?.pause()
    sourceVideo.current?.pause()
    setMonitor('source')
    setPosition(target)
    if (sourceVideo.current && ready) sourceVideo.current.currentTime=target/fps
  }
  function play() {
    if (!sourceVideo.current || !ready) return
    setMonitor('source')
    video.current?.pause()
    if (sourceVideo.current.paused) sourceVideo.current.play().catch(()=>setError('Video sumber belum siap.'))
    else sourceVideo.current.pause()
  }
  function switchMonitor(next) {
    video.current?.pause()
    sourceVideo.current?.pause()
    until.current=null
    setMonitor(next)
  }
  function step(delta) {
    if (resultFrame) {
      video.current.pause()
      seek(clamp(ms(frames(time)+delta),0,program.info.duration-1))
    } else go(position+delta)
  }
  useEffect(()=>{
    if (!proxy || !source.available) return
    const controller = new AbortController()
    setReady(false)
    request(base+'/source-proxy',{}, {signal:controller.signal}).then(()=>{
      if (!controller.signal.aborted) setReady(true)
    }).catch(e=>{if (!controller.signal.aborted) setError(e.message)})
    return ()=>controller.abort()
  },[base,proxy,source.available])
  useEffect(()=>{
    const output = video.current
    function activate() {
      sourceVideo.current?.pause()
      setMonitor('result')
    }
    function check() {
      if (until.current != null && output.currentTime >= until.current) {
        output.pause()
        until.current=null
      }
    }
    output.addEventListener('play',activate)
    output.addEventListener('timeupdate',check)
    return ()=>{output.removeEventListener('play',activate);output.removeEventListener('timeupdate',check)}
  },[program.src,video])
  useEffect(()=>{
    setRange(part)
    select(index)
  },[part,index])
  useEffect(()=>{
    if (!playing) return
    let id
    function tick() {
      setPosition(Math.round(sourceVideo.current.currentTime*fps))
      id=requestAnimationFrame(tick)
    }
    tick()
    return ()=>cancelAnimationFrame(id)
  },[playing])
  useEffect(()=>()=>control.current?.abort(),[])

  async function apply(next, copies={}, target=index) {
    if (busy) return
    if (!next.length || next.length>128) {setError('Susunan harus berisi 1 sampai 128 bagian.');return}
    setBusy(true)
    setError('')
    video.current?.pause()
    sourceVideo.current?.pause()
    until.current=null
    const controller = new AbortController()
    control.current = controller
    try {
      const draft = await request(base+'/recut',{draft:data.draft,cuts:next,copies},{signal:controller.signal})
      if (controller.signal.aborted || previous.current !== data.draft) return
      const removed = data.draft.words.length-draft.words.length
      setNote(removed>0 ? removed+' kata keluar dari rentang. Urungkan untuk memulihkan.' : '')
      data.edit(draft)
      const nextIndex = clamp(target,0,next.length-1)
      select(nextIndex)
      go(next[nextIndex].first)
      seek(ms(ordered(next,source.intro)[nextIndex].offset))
    } catch (err) {if (!controller.signal.aborted) setError(err.message)}
    finally {setBusy(false)}
  }
  function mark(side,at=position,drag=false) {
    const value = snap ? snapToWord(at,words,side) : at
    const bound = side==='first' ? clamp(value,0,range.stop-1) : clamp(value,range.first+1,source.frames)
    const changed = {...range,[side]:bound}
    setRange(changed)
    go(bound)
    if (drag) apply(cuts.map((c,i)=>i===index ? changed : c))
  }
  function move(delta) {
    const next=cuts.slice()
    next.splice(index,1)
    next.splice(index+delta,0,part)
    apply(next,{},index+delta)
  }
  function add(first,stop,copy=false,after=index) {
    const next=cuts.slice()
    const id=crypto.randomUUID()
    next.splice(after+1,0,{first,stop,id})
    apply(next,copy ? {[id]:part.id} : {},after+1)
  }
  function remove(first,stop,at=index) {
    try {
      const next=removeRange(cuts,at,first,stop)
      apply(next.cuts,next.copies,first===stop ? at+1 : at)
    } catch(err) {setError(err.message)}
  }
  function split() {
    const at = resultFrame ? parts.findIndex(p=>p.id===fromResult?.id) : index
    if (at<0) {setError('Intro dipertahankan. Pilih bagian utama.');return}
    const here=resultFrame ? fromResult.frame : position
    const boundary=snap ? snapToWord(here,words) : here
    if (boundary<=cuts[at].first || boundary>=cuts[at].stop) {
      setError('Pindahkan playhead ke dalam bagian yang akan dipisah.')
      return
    }
    remove(boundary,boundary,at)
  }
  function join(i) {
    sourceVideo.current?.pause()
    const boundary = parts[i].offset/fps
    seek(Math.max(0,Math.round((boundary-1.2)*1000)))
    until.current=boundary+1.2
    setMonitor('result')
    video.current.play().catch(()=>setError('Hasil belum siap.'))
  }
  useEffect(()=>{
    function key(e) {
      if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey || e.target.closest('input,textarea,select,a,dialog,[contenteditable]')) return
      const actions = {Space:()=>resultFrame ? toggle() : play(),KeyI:()=>mark('first',fromResult && resultFrame ? fromResult.frame : position),
        KeyO:()=>mark('stop',fromResult && resultFrame ? fromResult.frame : position),ArrowLeft:()=>step(-1),ArrowRight:()=>step(1),KeyS:split}
      if (actions[e.code]) {e.preventDefault();actions[e.code]()}
    }
    window.addEventListener('keydown',key)
    return ()=>window.removeEventListener('keydown',key)
  })
  const quiet=gaps.filter(g=>part.first<g.first && part.stop>g.stop)
  return <div className="cut-grid" data-monitor={monitor}>
    <nav className="cut-switch ed-row">
      <button aria-pressed={!resultFrame} onClick={()=>switchMonitor('source')}>Sumber</button>
      <button aria-pressed={resultFrame} onClick={()=>switchMonitor('result')}>Hasil</button>
    </nav>
    <section className="cut-source">
      <div className="cut-label ed-row"><strong>Sumber</strong><small>{clock(ms(position))} / {clock(ms(source.frames))}</small></div>
      <div className="cut-picture">
        {!source.available ? <div className="cut-missing">
          <p>Sumber hilang atau berubah. Gunakan rentang di master.</p>
          {source.relink && <label className="ed-attach">{busy?'Memeriksa berkas…':'Hubungkan video asli'}
            <input type="file" accept="video/*,.mkv,.ts" disabled={busy} onChange={e=>{reconnect(e.target.files[0]);e.target.value=''}}/>
          </label>}
        </div> : !ready ? <p>Menyiapkan video sumber…</p> :
          <video playsInline ref={sourceVideo} aria-label="Video sumber" src={base+'/source'+(proxy?'?proxy=true':'')}
            onLoadedMetadata={e=>{e.currentTarget.currentTime=position/fps}} onClick={play}
            onPlay={()=>{video.current?.pause();setPlaying(true);setMonitor('source')}}
            onPause={()=>setPlaying(false)} onError={()=>{if (!proxy) {setReady(false);setProxy(true)} else setError('Video sumber gagal dimuat.')}}/>}
      </div>
      <div className="ed-row cut-source-controls">
        <button disabled={!source.available || !ready} title={playing?'Jeda sumber':'Putar sumber'} onClick={play}>{playing?<Pause/>:<Play/>}</button>
        <input aria-label="Waktu sumber" type="range" min="0" max={source.frames} value={position} onChange={e=>go(+e.target.value)}/>
      </div>
      <SourceWords base={base} position={position} seek={go} playing={playing} onWindow={setWords}/>
    </section>
    <section className="cut-result" onPointerDown={()=>{sourceVideo.current?.pause();setMonitor('result');until.current=null}}>
      <div className="cut-label ed-row"><strong>Hasil</strong>
        {fromResult ? <button disabled={!source.available} title="Ke frame sumber" onClick={()=>go(fromResult.frame)}>↗ {clock(ms(fromResult.frame))}</button> :
          <small>{time<ms(source.intro)?'Intro · di luar bagian utama':'Akhir'}</small>}</div>
      {children}
    </section>
    <section className="cut-bottom">
      <Waveform base={base} source={source} range={range} position={position} seek={go} onGaps={setGaps}
        commit={(side,value)=>mark(side,value,true)}/>
      <div className="ed-row cut-tools">
        <button title="Mundur satu frame" onClick={()=>step(-1)}><ChevronFirst/></button>
        <button title="Maju satu frame" onClick={()=>step(1)}><ChevronLast/></button>
        <button onClick={()=>mark('first')}>In · I</button><button onClick={()=>mark('stop')}>Out · O</button>
        <button onClick={split} disabled={busy}><Scissors/> Pisah · S</button>
        <button aria-pressed={snap} onClick={()=>setSnap(!snap)}><Magnet/> Snap kata</button>
        <small>Spasi · Putar / jeda</small>
      </div>
    </section>
    <section className="cut-side">
      <div className="cut-label ed-row"><strong>Susunan klip</strong><small>{parts.length} bagian</small></div>
      <div className="cut-duration"><div>Utama<strong>{clock(ms(net))}</strong></div>
        <div>Dengan intro<strong>{clock(ms(net+source.intro))}</strong></div></div>
      <fieldset disabled={busy}>
        {source.intro>0 && <p>Intro tetap · {clock(ms(source.intro))}</p>}
        <div className="cut-list">{cuts.map((c,i)=><div key={c.id}>
          {i>0 && <div className="cut-join">
            <button disabled={program.stale} onClick={()=>join(i)}><Play/> Dengar sambungan</button>
            {cuts[i-1].stop<c.first && <button disabled={!source.available} onClick={()=>add(cuts[i-1].stop,c.first,false,i-1)}>
              Pulihkan {clock(ms(c.first-cuts[i-1].stop))}</button>}
          </div>}
          <button className="cut-item" aria-pressed={i===index} onClick={()=>{select(i);setRange(c);go(c.first);seek(ms(parts[i].offset))}}>
            <b>{String(i+1).padStart(2,'0')}</b><span>{clock(ms(c.first))} → {clock(ms(c.stop))}</span>
            <small>{(length(c)/fps).toFixed(2)} dtk</small>
          </button>
        </div>)}</div>
        <div className="ed-row cut-order">
          <button title="Geser ke atas" disabled={!index} onClick={()=>move(-1)}><ArrowUp/></button>
          <button title="Geser ke bawah" disabled={index===cuts.length-1} onClick={()=>move(1)}><ArrowDown/></button>
          <button onClick={()=>add(part.first,part.stop,true)}><Copy/> Duplikat</button>
          <button title="Buang bagian video" disabled={cuts.length===1} onClick={()=>remove(part.first,part.stop)}><Trash2/></button>
        </div>
        <div className="ed-row cut-fields">
          <Stamp label="In sumber (detik)" value={range.first} change={n=>mark('first',n)}/>
          <Stamp label="Out sumber (detik)" value={range.stop} change={n=>mark('stop',n)}/>
        </div>
        <button className="ed-primary cut-apply" disabled={part.first===range.first && part.stop===range.stop}
          onClick={()=>apply(cuts.map((c,i)=>i===index ? range : c))}>Terapkan batas</button>
        <div className="ed-row cut-extra">
          <button onClick={()=>add(range.first,range.stop)}><Plus/> Tambah</button>
          <button onClick={()=>remove(range.first,range.stop)}>Buang rentang</button>
        </div>
        <div className="cut-quiet"><strong>Silence Trim</strong>
          {!quiet.length && <p>{source.media.audio ? 'Tidak ada jeda terdeteksi di area ini.' : 'Sumber tanpa audio.'}</p>}
          {quiet.map(g=><button key={g.first} onClick={()=>remove(g.first,g.stop)}>
            <Scissors/> Buang jeda {clock(ms(g.first))} · {(length(g)/fps).toFixed(2)} dtk</button>)}
        </div>
      </fieldset>
      {note && <p>{note}</p>}
      {error && <p role="alert">{error}</p>}
    </section>
  </div>
}
