import { useEffect, useRef, useState } from 'react'
import { AudioLines, Check, Clapperboard, Film, Headphones, RotateCcw } from 'lucide-react'
import { request } from './http'
import { frames, length, ms } from './cuts'
import { clock } from './words'
import { defaults, introFrames } from './composition'
import { AudioControls, HookControls, Layers } from './CompositionControls'
import './composition.css'

const tabs=[['Pembuka',Clapperboard],['B-roll',Film],['Audio',AudioLines]]

export default function CompositionPanel({base,source,initial,data,time,seek,pause,program,video,fonts,setPending,children}) {
  const {draft,edit}=data
  const info=initial.info
  const original=draft.composition || defaults(initial)
  const savedTitle=draft.headline || {text:'',duration:3000,size:100,preset:Object.keys(fonts)[0],position:'top',color:'#FFFFFF'}
  const [choice,setChoice]=useState(null)
  const [newTitle,setTitle]=useState(null)
  const [tab,setTab]=useState('Pembuka')
  const [link,setLink]=useState(false)
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  const [library,setLibrary]=useState({assets:[],tracks:[]})
  const [until,setUntil]=useState(null)
  const scroll=useRef()
  const lock=useRef(false)
  const work=choice || original
  const title=newTitle || savedTitle
  const changed=!!(choice || newTitle || link)
  const head=introFrames(work,initial,library.assets)
  const body=draft.cuts ? draft.cuts.reduce((sum,c)=>sum+length(c),0) : frames(info.duration)-initial.source.intro
  const total=head.total+body
  const locked=info.mixed && work.music==='original'
  useEffect(()=>{
    const controller = new AbortController()
    request(base+'/assets',null,{signal:controller.signal}).then(setLibrary)
      .catch(e=>{if(!controller.signal.aborted)setError(e.message)})
    return ()=>controller.abort()
  },[base])
  useEffect(()=>{
    setPending(changed || busy)
    const warn=e=>{e.preventDefault();e.returnValue=''}
    if (changed) window.addEventListener('beforeunload',warn)
    return ()=>{setPending(false);window.removeEventListener('beforeunload',warn)}
  },[changed,busy,setPending])
  useEffect(()=>{
    if (until!=null && time>=until) {
      video.current?.pause()
      setUntil(null)
    }
  },[time,until,video])
  const update=patch=>{
    const resetMix=info.mixed && patch.music==='original'
    setChoice({...work,...patch,...(resetMix && {voice:'original',script:'',opening:defaults(initial).opening,
      narration:defaults(initial).narration})})
    setError('')
  }
  function clear() {
    setError('')
    setChoice(null)
    setTitle(null)
    setLink(false)
  }
  async function run(action) {
    if (lock.current) return
    lock.current=true
    setBusy(true)
    pause()
    setUntil(null)
    setError('')
    try {await action()} catch (e) {setError(e.message)}
    finally {setBusy(false);lock.current=false}
  }
  function add(asset) {
    setLibrary(lib=>({...lib,assets:[asset,...lib.assets.filter(a=>a.id!==asset.id)]}))
  }
  function upload(file,kind) {
    run(async()=>{
      const form=new FormData()
      form.append('file',file)
      const response=await fetch(base+'/assets?kind='+kind,{method:'POST',body:form})
      const result=await response.json()
      if (!response.ok) throw new Error(result.detail || 'Unggahan gagal.')
      add(result)
    })
  }
  function song(options) {
    run(async()=>{
      const asset=await request(base+'/music',options)
      add(asset)
      update({music:asset.id,music_offset:0})
    })
  }
  function apply(e) {
    e.preventDefault()
    run(async()=>{
      const headline=title.text.trim()?{...title,text:title.text.trim()}:null
      let next={...draft,headline}
      if (choice || link) next=await request(base+'/composition',{draft:next,composition:work,link})
      else await request(base+'/preview-ass',next,{type:'text'})
      edit(next)
      clear()
      seek(0)
    })
  }
  function listen() {
    if (until!==null) {pause();setUntil(null);return}
    const start=time>=program.info.duration-100 ? 0 : time
    seek(start)
    setUntil(Math.min(program.info.duration-30,start+6000))
    video.current.play().catch(()=>setUntil(null))
  }
  const common={initial,info,source,work,update,locked,...library,upload}
  return <div className="mix-layout">
    <div className="mix-monitor">
      <div className="ed-row mix-top">
        <strong>Hasil</strong>
        <button type="button" disabled={program.stale || !program.info.audio || changed} onClick={listen}>
          <Headphones/>{until===null?'Dengar 6 detik':'Hentikan uji'}
        </button>
      </div>
      {children}
      <div className="mix-plan">
        <div className="ed-row"><strong>{changed?'Rencana susunan':'Susunan klip'}</strong><time>{clock(ms(total))}</time></div>
        <div className="mix-sequence">
          {[[head.hook,'Hook'],[head.narration,'Narasi'],[body,'Isi utama']].map(([n,label],i)=>n>0 &&
            <button key={label} style={{flexGrow:n}} disabled={changed || program.stale} title={label+' · '+clock(ms(n))}
              onClick={()=>{pause();seek(ms([0,head.hook,head.total][i]))}}>{label}</button>)}
        </div>
        <p>{changed ? 'Pratinjau masih memakai draf terakhir. Terapkan pengaturan untuk melihat hasil.' :
          'Pilih bagian untuk melompat. Uji audio dimulai di posisi pemutaran.'}</p>
      </div>
    </div>
    <form className="mix-panel" onSubmit={apply}>
      <nav className="ed-row">{tabs.map(([name,Icon])=><button key={name} type="button" aria-pressed={tab===name}
        onClick={()=>{setTab(name);scroll.current.scrollTop=0}}><Icon/>{name}</button>)}</nav>
      <div className="mix-scroll" ref={scroll}>
        <fieldset disabled={busy}>
          {tab==='Pembuka' && <HookControls {...{...common,title,setTitle,fonts,link,setLink}}/>}
          {tab==='B-roll' && <Layers {...{...common,body,total}}/>}
          {tab==='Audio' && <AudioControls {...{...common,song}}/>}
        </fieldset>
      </div>
      <footer>
        {error && <p role="alert">{error}</p>}
        <div className="ed-row">
          <button type="button" disabled={busy || !changed} onClick={clear}><RotateCcw/> Batalkan</button>
          <button className="ed-primary" disabled={!changed || busy}><Check/>{busy?'Memproses…':'Terapkan komposisi'}</button>
        </div>
      </footer>
    </form>
  </div>
}
