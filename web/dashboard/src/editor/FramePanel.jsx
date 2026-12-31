import { cloneElement, useEffect, useMemo, useRef, useState } from 'react'
import { Copy, RotateCcw, ScanFace } from 'lucide-react'
import GamingControls from '../GamingControls'
import CropMonitor from './CropMonitor'
import { request } from './http'
import { clamp, frames, length, ms, program as ordered } from './cuts'
import { center, changeRatio, initialFraming, parseBox, ratios, upright } from './framing'
import { clock } from './words'
import { sourceRanges } from './sourceClock'
import './framing.css'

function Fields({view,box,size,ratio,update,invalid}) {
  const gaming = view.mode === 'gaming-split'
  const saved = gaming ? view.facecam_roi : box.join(':')
  const percent = String(Math.round((view.top_ratio ?? .35)*100))
  const [text,setText] = useState(saved)
  const [top,setTop] = useState(percent)
  useEffect(()=>setText(saved),[saved])
  useEffect(()=>setTop(percent),[percent])
  const valid = value => (gaming && value==='auto') || parseBox(value,size,gaming ? null : ratio)
  const validTop = value => Number.isInteger(+value) && +value>0 && +value<100
  const problem = !valid(text) || !validTop(top)
  useEffect(()=>{invalid(problem);return ()=>invalid(false)},[problem,invalid])
  function change(value) {
    setText(value)
    if (valid(value)) update(gaming ? {facecam_roi:value,detected:null} : {crop:value},'roi')
  }
  return <>
    {gaming ? <GamingControls editor facecam={text} setFacecam={change} topPercent={top}
      setTopPercent={value=>{setTop(value);if (validTop(value)) update({top_ratio:+value/100},'top')}}
      autoFacecamHeight={view.auto_facecam_height || false}
      setAutoFacecamHeight={value=>{setTop(percent);update({auto_facecam_height:value})}}
      gameCrop={view.game_crop || '1:1'} setGameCrop={value=>update({game_crop:value})}/> :
      <label>Crop (x:y:lebar:tinggi)<input maxLength={27} value={text} onChange={e=>change(e.target.value)}/></label>}
    {problem && <div role="alert">
      {!valid(text) ? 'Kotak belum valid. Periksa batas sumber dan ukuran'+(gaming ? '.' : ' untuk rasio '+ratio+'.') : 'Tinggi harus 1–99%.'}
      <button onClick={()=>{setText(saved);setTop(percent)}}>Batalkan isian</button>
    </div>}
  </>
}

function gamingView(layout) {
  const saved = layout?.facecam_roi
  const roi = Array.isArray(saved) ? saved.join(':') : null
  const auto = layout?.requested_roi === 'auto'
  return {mode:'gaming-split',facecam_roi:auto ? 'auto' : roi || 'auto',detected:auto ? roi : null,
    top_ratio:layout?.top_ratio || layout?.effective_top_ratio || .35,
    auto_facecam_height:layout?.auto_facecam_height || false,game_crop:layout?.game_crop || '1:1'}
}

export default function FramePanel({base,source,initial,data,time,seek,pause,program,children,invalid,video}) {
  const {draft,edit} = data
  const parts = useMemo(()=>ordered(draft.cuts || source.baseline,source.intro),[draft.cuts,source.baseline,source.intro])
  const ranges = useMemo(()=>sourceRanges(parts,draft.composition?.opening,initial.info.parts),
    [parts,draft.composition?.opening,initial.info.parts])
  const now = frames(time)
  const part = parts.find(p=>now<p.offset+length(p)) || parts.at(-1)
  const position = clamp(part.first+now-part.offset,part.first,part.stop-1)
  const [all,setAll] = useState(()=>!Object.keys(draft.framing?.overrides || {}).length)
  const [monitor,setMonitor] = useState('source')
  const [waitingSource,setWaitingSource] = useState(true)
  const [scanning,setScanning] = useState(false)
  const [message,setMessage] = useState('')
  const scan = useRef()
  const original = initial.info
  const baked = original.overlays && !draft.composition?.overlays
  const unavailable = !source.available || baked || (source.media.rotation || 0)%90
  const reset = () => {pause();edit({...draft,framing:null});setMessage('')}
  const cancel = () => {scan.current?.abort();setScanning(false)}
  useEffect(()=>()=>scan.current?.abort(),[draft,part.id])
  useEffect(()=>{setScanning(false);setMessage('')},[part.id,draft])
  if (unavailable) return <div className="frame-unavailable">
    <p>{!source.available ? 'Hubungkan video asli di Potongan untuk mengganti bingkai.' :
      baked ? 'Buka Komposisi → B-roll dan terapkan lapisan terpisah sebelum mengganti bingkai.' :
        'Rotasi sumber tidak didukung. Gunakan video dengan rotasi kelipatan 90°.'}</p>
    {draft.framing && <button onClick={reset}>Pulihkan bingkai asli</button>}{children}
  </div>

  const size = upright(source.media)
  const frame = draft.framing || initialFraming(source,original)
  const {ratio,render_height} = frame
  const view = frame.overrides[part.id] || frame.default
  const layout = program.layouts?.[part.id]
  const gaming = view.mode === 'gaming-split'
  const auto = gaming ? view.facecam_roi === 'auto' : view.mode === 'auto'
  const box = gaming ? parseBox(auto ? view.detected || '' : view.facecam_roi,size) :
    (view.mode === 'manual' ? parseBox(view.crop,size,ratio) : view.mode === 'original' ? null : layout?.game || center(size,ratio))
  const heights = [...new Set([render_height,'source','360','480','720','1080','1440','2160'])]
  const applyAll = all || parts.length === 1
  function save(next,key) {
    pause()
    edit({...draft,framing:next},key)
  }
  function apply(next,key) {
    const changed = applyAll ? {...frame,default:next,overrides:{}} :
      {...frame,overrides:{...frame.overrides,[part.id]:next}}
    save(changed,key)
  }
  function setBox(rect) {
    if (gaming) apply({...view,facecam_roi:rect.join(':'),detected:null})
    else apply({mode:'manual',crop:rect.join(':')})
  }
  function setMode(mode) {
    if (mode === 'gaming-split') apply(gamingView(original.layout))
    else if (mode === 'manual') apply({mode,crop:(!gaming && box ? box : center(size,ratio)).join(':')})
    else apply({mode})
  }
  function manualCamera() {
    setBox(box || [0,0,Math.max(2,Math.round(size[0]*.4)),Math.max(2,Math.round(size[1]*.25))])
  }
  async function detect() {
    pause()
    const controller = new AbortController()
    scan.current = controller
    setScanning(true)
    try {
      const {first,stop,id} = part
      const result = await request(base+'/detect',{cut:{first,stop,id},gaming},{signal:controller.signal})
      if (!controller.signal.aborted) {
        if (result.detected) apply({...view,detected:result.detected})
        else setMessage('Tidak ada wajah yang konsisten. Pilih area manual atau crop tengah.')
      }
    } catch (e) {if (!controller.signal.aborted) setMessage(e.message)}
    finally {if (!controller.signal.aborted) setScanning(false)}
  }
  function go(value) {
    pause()
    seek(ms(value))
  }
  return <div className="cut-grid frame-grid" data-monitor={monitor}>
    <div className="ed-row cut-switch">
      {['source','result'].map((id,i)=><button key={id} aria-pressed={monitor===id}
        onClick={()=>{pause();setMonitor(id)}}>{i ? 'Hasil' : 'Sumber'}</button>)}
    </div>
    <section className="cut-source">
      <div className="cut-label ed-row"><strong>Sumber</strong><small>{size.join(' × ')} px</small></div>
      <CropMonitor {...{base,source,size,box,pause,ranges,video,setWaitingSource}} programSrc={program.src} disabled={scanning}
        game={gaming && layout?.top ? layout.game : null} ratio={gaming ? null : ratio} apply={setBox}/>
      <div className="frame-position">
        <div className="ed-row"><strong>Bagian {parts.indexOf(part)+1} / {parts.length}</strong><small>{clock(ms(position))}</small></div>
        <input type="range" min={part.first} max={part.stop-1} value={position} aria-label="Frame sumber"
          onChange={e=>go(part.offset+Number(e.target.value)-part.first)}/>
        <p>{box ? 'Geser kotak atau tarik sudutnya. Gunakan tombol panah untuk penyesuaian satu piksel.' :
          gaming ? 'Tentukan area kamera untuk membuat dua panel.' : 'Pilih crop manual untuk mengatur area pada sumber.'}</p>
      </div>
    </section>
    <section className="cut-result">
      <div className="cut-label ed-row"><strong>Hasil</strong>
        <small>{program.stale ? 'Menyiapkan…' : program.info.width+' × '+program.info.height+' px'}</small>
      </div>
      {cloneElement(children,{waitingSource})}
    </section>
    <section className="ed-panel frame-settings">
      <h3 className="ed-row">Bingkai<button title="Pulihkan bingkai asli" onClick={reset} disabled={!draft.framing}><RotateCcw/> Asli</button></h3>
      <label>Rasio hasil</label>
      <div className="frame-ratios">
        {ratios.map(r=><button key={r} aria-pressed={ratio===r} onClick={()=>{
          if (ratio!==r || view.mode==='original') save(changeRatio(frame,r,original.split || original.camera_switch))
        }}><i style={{aspectRatio:r.replace(':',' / ')}}/>{r}</button>)}
      </div>
      <label>Resolusi · sisi pendek
        <select value={render_height} onChange={e=>save({...frame,render_height:e.target.value})}>
          {heights.map(h=><option value={h} key={h}>{h==='source' ? 'Tinggi sumber · '+size[1]+' px' : h+' px'}</option>)}
        </select>
      </label>
      {(original.split || original.camera_switch) && <p>Bingkai asli mempertahankan pergantian kamera atau layar terbagi. Memilih crop baru mengganti komposisi itu.</p>}
      {parts.length>1 && <>
        <p>Rasio dan resolusi berlaku untuk seluruh klip. Mengganti rasio mengatur ulang crop manual.</p>
        <label>Bagian aktif
          <select value={part.id} onChange={e=>go(parts.find(p=>p.id===e.target.value).offset)}>
            {parts.map((p,i)=><option key={p.id} value={p.id}>{i+1} · {clock(ms(p.first))} – {clock(ms(p.stop))}</option>)}
          </select>
        </label>
        <div className="ed-row frame-scope">
          <button aria-pressed={!all} onClick={()=>setAll(false)}>Bagian ini</button>
          <button aria-pressed={all} onClick={()=>setAll(true)}>Semua bagian</button>
        </div>
      </>}
      <label>Komposisi
        <select value={view.mode} onChange={e=>setMode(e.target.value)}>
          <option value="original">{original.split ? 'Asli · Split screen' : original.camera_switch ? 'Asli · Camera switch' : 'Bingkai asli'}</option>
          <option value="center">Crop tengah</option>
          <option value="manual">Crop manual</option>
          {(original.detector || view.mode==='auto') && <option value="auto">Wajah otomatis</option>}
          <option value="gaming-split" disabled={ratio!=='9:16'}>Gaming Split · 9:16</option>
        </select>
      </label>
      {gaming && <div className="ed-row frame-scope">
        <button aria-pressed={auto} onClick={()=>apply({...view,facecam_roi:'auto',detected:null})}>Otomatis</button>
        <button aria-pressed={!auto} onClick={manualCamera}>Kamera manual</button>
      </div>}
      {auto && <>
        {view.detected && <p>Deteksi terkunci · {view.detected}</p>}
        {!view.detected && <p>{original.detector ? 'Jalankan deteksi untuk mengunci posisi wajah.' :
          'Detektor lokal tidak tersedia.'} Crop tengah aktif. {gaming && 'Pilih Kamera manual untuk menentukan area.'}</p>}
        {original.detector && <button onClick={scanning ? cancel : detect}><ScanFace/>{scanning ? 'Batalkan deteksi' : 'Deteksi lokal'}</button>}
        {message && <p role="status">{message}</p>}
        <button onClick={()=>apply({mode:'center'})}>Gunakan crop tengah</button>
      </>}
      {(gaming || view.mode==='manual') && <Fields key={part.id+view.mode+ratio}
        {...{view,box,size,ratio,invalid}} update={(patch,key)=>apply({...view,...patch},key)}/>}
      {gaming && layout?.top>0 && <p className="frame-metrics">Kamera {layout.top} px · Gameplay {program.info.height-layout.top} px</p>}
      {gaming && draft.style.position==='custom' && <button onClick={()=>edit({...draft,style:{...draft.style,position:'layout'}})}>Reset posisi subtitle</button>}
      {parts.length>1 && !all && <button onClick={()=>save({...frame,default:view,overrides:{}})}><Copy/> Salin ke semua bagian</button>}
    </section>
  </div>
}
