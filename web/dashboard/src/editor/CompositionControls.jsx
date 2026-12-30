import { useRef, useState } from 'react'
import { ArrowDown, ArrowUp, GripHorizontal, Plus, Trash2, Upload } from 'lucide-react'
import { frames, length } from './cuts'
import { moveLayer, reorder, stamp } from './composition'

function NumberField({name,value,change,min=0,max=86400,step='any',unit='dtk'}) {
  return <label>{name} {unit && '('+unit+')'}<input aria-label={name} type="number" min={min} max={max} step={step}
    value={value} onChange={e=>change(Number(e.target.value))}/></label>
}

function Actions({list,index,change,minimum=0}) {
  return <div className="ed-row mix-actions">
    <button type="button" title="Naik" disabled={!index} onClick={()=>change(reorder(list,index,-1))}><ArrowUp/></button>
    <button type="button" title="Turun" disabled={index===list.length-1} onClick={()=>change(reorder(list,index,1))}><ArrowDown/></button>
    <button type="button" title="Hapus" disabled={list.length<=minimum}
      onClick={()=>change(list.filter((_,i)=>i!==index))}><Trash2/></button>
  </div>
}

function Range({item,update,max,index}) {
  return <div className="mix-fields">
    <NumberField name={'Mulai '+(index+1)} value={stamp(item.first)} max={stamp(max)} change={v=>update({first:Math.round(v*30)})}/>
    <NumberField name={'Akhir '+(index+1)} value={stamp(item.stop)} max={stamp(max)} change={v=>update({stop:Math.round(v*30)})}/>
  </div>
}

export function HookControls({initial,source,work,update,title,setTitle,fonts,link,setLink,locked}) {
  const op=work.opening
  const actual=initial.info.parts.filter(p=>p.kind==='hook' || p.kind==='hook_v2')
  const set=patch=>update({opening:{...op,...patch}})
  function excerpt(index,mode) {
    const existing=actual[index]
    let first=existing ? frames(existing.start) : Math.min(source.frames-30,source.baseline[0].first+index*60)
    first=Math.max(0,first)
    const stop=existing ? frames(existing.end) : first+(mode==='v1'?90:60)
    return {id:crypto.randomUUID(),first,stop:Math.min(source.frames,mode==='v1'?Math.min(first+300,Math.max(stop,first+30)):stop)}
  }
  function choose(mode) {
    const n=mode==='v2'?Math.max(2,Math.min(6,actual.length)):mode==='v1'?1:0
    set({mode,clips:Array.from({length:n},(_,i)=>excerpt(i,mode)),transition:mode==='v2'?'flash':'none',frames:4})
  }
  return <>
    <h3>Teks pembuka</h3>
    <label>Judul di video<input aria-label="Judul di video" maxLength={120} placeholder="Tulis pembuka singkat…"
      value={title.text} onChange={e=>setTitle({...title,text:e.target.value})}/></label>
    {title.text && <>
      <div className="mix-fields">
        <label>Gaya judul<select value={title.preset} onChange={e=>setTitle({...title,preset:e.target.value})}>
          {Object.keys(fonts).map(p=><option key={p}>{p}</option>)}
        </select></label>
        <label>Posisi judul<select value={title.position} onChange={e=>setTitle({...title,position:e.target.value})}>
          <option value="top">Atas</option><option value="middle">Tengah</option><option value="bottom">Bawah</option>
        </select></label>
        <NumberField name="Durasi judul" min={.1} max={30} value={title.duration/1000} change={v=>setTitle({...title,duration:Math.round(v*1000)})}/>
        <NumberField name="Ukuran judul" min={60} max={160} step={1} unit="%" value={title.size} change={size=>setTitle({...title,size})}/>
      </div>
      <label className="ed-row">Warna judul<input type="color" value={title.color} onChange={e=>setTitle({...title,color:e.target.value})}/></label>
    </>}
    <h3>Cuplikan pembuka</h3>
    {locked && <p>{initial.info.final_mix ? 'Hanya campuran akhir tersedia. Gunakan video sumber untuk menyusun hook baru.' :
      'Pisahkan musik dari campuran asli di Audio untuk mengganti hook.'}</p>}
    <label>Mode hook<select disabled={locked} value={op.mode} onChange={e=>choose(e.target.value)}>
      <option value="original">Asli · {actual.length ? (actual[0].kind==='hook_v2'?'Hook V2':'Hook V1')+' · '+actual.length+' cuplikan' : 'Tanpa hook'}</option>
      <option value="none">Tanpa hook</option>
      <option value="v1" disabled={!source.available || source.frames<30}>Hook V1 · 1–10 detik</option>
      <option value="v2" disabled={!source.available}>Hook V2 · 2–6 cuplikan</option>
    </select></label>
    {op.clips.length>0 && <>
      <p>Gunakan waktu dari video sumber. Transisi diputar setelah setiap cuplikan, termasuk cuplikan terakhir.</p>
      {op.clips.map((c,i)=><div className="mix-card" key={c.id}>
        <div className="ed-row"><strong>Cuplikan {i+1}</strong>
          {op.mode==='v2' && <Actions minimum={2} list={op.clips} index={i} change={clips=>set({clips})}/>}</div>
        <Range item={c} max={source.frames} index={i} update={patch=>set({clips:op.clips.map(p=>p===c?{...p,...patch}:p)})}/>
      </div>)}
      {op.mode==='v2' && <button type="button" disabled={op.clips.length>=6} onClick={()=>set({clips:[...op.clips,excerpt(op.clips.length,'v2')]})}><Plus/> Tambah cuplikan</button>}
      <div className="mix-fields">
        <label>Transisi<select value={op.transition} onChange={e=>set({transition:e.target.value})}>
          <option value="none">Langsung</option><option value="flash">Flash putih</option><option value="glitch">Glitch</option>
        </select></label>
        {op.transition!=='none' && <NumberField name="Panjang transisi" unit="frame" min={1} max={30} step={1} value={op.frames} change={frames=>set({frames})}/>}
      </div>
    </>}
    <label className="ed-switch">Salin koreksi isi ke semua kemunculan<input type="checkbox" checked={link} onChange={e=>setLink(e.target.checked)}/></label>
    <p>Hanya saat diterapkan. Kata pada kemunculan pertama di isi utama menjadi acuan.</p>
  </>
}

function UploadField({kind,upload}) {
  return <label className="mix-upload"><Upload size={16}/>{kind==='audio'?'Unggah audio':'Unggah video sisipan'}
    <input type="file" accept={kind+'/*'} onChange={e=>{const file=e.target.files[0];if(file)upload(file,kind);e.target.value=''}}/>
  </label>
}

function LayerBar({item,max,update}) {
  const state=useRef()
  function begin(e) {
    if (!e.isPrimary) return
    e.currentTarget.setPointerCapture(e.pointerId)
    state.current={start:e.clientX,side:e.target.dataset.side,initial:item,width:e.currentTarget.clientWidth}
  }
  function move(e) {
    if (!state.current || !e.isPrimary) return
    const {initial,side,start,width}=state.current
    update(moveLayer(initial,side,Math.round((e.clientX-start)*max/width),max))
  }
  return <div className="mix-bar" onPointerDown={begin} onPointerMove={move}
    onPointerUp={e=>{move(e);state.current=null}} onPointerCancel={()=>{state.current=null}}>
    <div style={{left:100*item.first/max+'%',width:100*length(item)/max+'%'}}>
      <i data-side="start"/><GripHorizontal size={16}/><i data-side="end"/>
    </div>
  </div>
}

export function Layers({work,update,assets,upload,source,body,total,info}) {
  const videos=assets.filter(a=>a.kind==='video')
  const [selected,select]=useState('')
  const usable=videos.filter(a=>a.available)
  const active=usable.find(a=>a.id===selected) || usable[0]
  const layers=work.overlays || []
  const set=overlays=>update({overlays})
  function add() {
    set([...layers,{id:crypto.randomUUID(),asset:active.id,first:0,stop:Math.min(90,frames(active.duration),body),
      offset:0,muted:true,anchor:'body'}])
  }
  return <>
    <h3>Pustaka video</h3>
    <UploadField kind="video" upload={upload}/>
    {active && <label>Video lokal<select value={active.id} onChange={e=>select(e.target.value)}>
      {usable.map(a=><option key={a.id} value={a.id}>{a.name} · {a.duration/1000} dtk</option>)}
    </select></label>}
    {info.overlays && work.overlays===null ? <>
      <p>Master memuat {info.inserts.length} sisipan. Aktifkan lapisan untuk menyusun ulang B-roll dari sumber bersih.</p>
      {(info.split || info.camera_switch) && <p>Memisahkan B-roll mengganti kamera yang menyatu dengan crop sumber. Atur kembali di Bingkai.</p>}
      <button type="button" disabled={!source.available} onClick={()=>set(info.inserts.map(o=>({...o,id:crypto.randomUUID(),
        asset:o.asset||'',anchor:'source',offset:0,muted:true})))}>Pisahkan B-roll</button>
    </> : <>
      <button type="button" disabled={!active || layers.length>=16} onClick={add}><Plus/> Tambah B-roll</button>
      {info.overlays && <button type="button" onClick={()=>set(null)}>Kembali ke B-roll asli</button>}
    </>}
    {layers.length>0 && <p>Geser bilah untuk memindahkan. Tarik tepi untuk memangkas. Lapisan terakhir tampil paling depan.</p>}
    {layers.map((item,i)=>{
      const asset=usable.find(v=>v.id===item.asset)
      const max=item.anchor==='source'?source.frames:item.anchor==='body'?body:total
      const patch=values=>set(layers.map(v=>v===item?{...item,...values}:v))
      return <div key={item.id} className="mix-card">
        <div className="ed-row"><strong>Sisipan {i+1}</strong><Actions list={layers} index={i} change={set}/></div>
        {!asset && <p role="alert">Aset hilang. Ganti video atau hapus lapisan.</p>}
        <label>Footage {i+1}<select value={item.asset} onChange={e=>patch({asset:e.target.value,offset:0})}>
          {!asset && <option value={item.asset}>Aset tidak tersedia</option>}
          {usable.map(v=><option key={v.id} value={v.id}>{v.name}</option>)}</select></label>
        <label>Ikuti waktu<select value={item.anchor} onChange={e=>patch({anchor:e.target.value})}>
          <option value="body">Isi utama · setelah intro</option>
          <option value="source">Ucapan · waktu sumber</option>
          <option value="program">Hasil · waktu tetap</option>
        </select></label>
        <LayerBar {...{item,max}} update={patch}/>
        <Range {...{item,max}} index={i} update={patch}/>
        <NumberField name="Mulai footage" value={stamp(item.offset)} change={v=>patch({offset:Math.round(v*30)})}/>
        <label className="ed-switch">Senyapkan sisipan<input type="checkbox" checked={item.muted} disabled={!asset?.audio} onChange={e=>patch({muted:e.target.checked})}/></label>
      </div>
    })}
  </>
}

function Level({name,level,change}) {
  const patch=p=>change({...level,...p})
  return <div className="mix-card">
    <label className="ed-switch">Senyapkan {name}<input type="checkbox" checked={level.muted} onChange={e=>patch({muted:e.target.checked})}/></label>
    <label>Volume {name} · {level.volume}%<input type="range" min="0" max="200" value={level.volume} aria-label={'Volume '+name}
      disabled={level.muted} onChange={e=>patch({volume:+e.target.value})}/></label>
    <div className="mix-fields">
      {['fade_in','fade_out'].map((key,i)=><NumberField key={key} name={(i?'Fade akhir ':'Fade awal ')+name} max={60}
        value={level[key]/1000} change={v=>patch({[key]:Math.round(v*1000)})}/>)}
    </div>
  </div>
}

export function AudioControls({work,update,info,assets,tracks,upload,song,locked,source}) {
  const [mood,setMood]=useState('chill')
  const audio=assets.filter(a=>a.available && a.kind==='audio')
  const voice=info.parts.some(p=>p.kind==='voiceover')
  const options=audio.map(a=><option key={a.id} value={a.id}>{a.name} · {a.duration/1000} dtk</option>)
  const lost=id=> !['original','off'].includes(id) && !audio.some(a=>a.id===id)
  const noStems=info.mixed && (info.final_mix || !source.available)
  return <>
    <h3>{locked?'Campuran asli':'Suara sumber'}</h3>
    {!source.media.audio && !locked && <p>Sumber ini tidak memiliki suara.</p>}
    <Level name={locked?'campuran':'sumber'} level={work.source} change={source=>update({source})}/>
    <h3>Musik latar</h3>
    {!noStems && <UploadField kind="audio" upload={upload}/>}
    {locked && <p>Musik sudah menyatu dengan master. {noStems?'Hanya volume campuran tersedia.':'Pilih lagu atau suara tanpa musik untuk mencampur ulang dari sumber.'}</p>}
    {info.song_asset && <p>Lagu yang dipakai saat generasi · {assets.find(a=>a.id===info.song_asset)?.name || 'aset hilang'}</p>}
    {lost(work.music) && <p role="alert">Musik hilang. Pilih lagu lain atau matikan musik.</p>}
    <label>Lagu aktif<select disabled={noStems} value={work.music} onChange={e=>update({music:e.target.value,music_offset:0})}>
      <option value="original">{info.mixed?'Pertahankan campuran asli':'Tanpa musik tambahan'}</option>
      {info.mixed && <option value="off">Suara tanpa musik</option>}
      {lost(work.music) && <option value={work.music}>Lagu tidak tersedia</option>}{options}
    </select></label>
    {!noStems && tracks.length>0 && <>
      <label>Koleksi lokal<select value="" onChange={e=>song({track:e.target.value})}>
        <option value="" disabled>Pilih dari koleksi…</option>
        {tracks.map(t=><option key={t.id} value={t.id}>{t.mood} · {t.name}</option>)}
      </select></label>
      <div className="mix-fields">
        <select aria-label="Suasana" value={mood} onChange={e=>setMood(e.target.value)}>
          {['chill','epic','upbeat','suspense','sad'].map(v=><option key={v}>{v}</option>)}
        </select>
        <button type="button" onClick={()=>song({mood})}>Acak lagu</button>
      </div>
    </>}
    {!['off','original'].includes(work.music) && <>
      <label>Mode musik<select value={work.mode} onChange={e=>update({mode:e.target.value})}>
        <option value="background">Background · stabil</option><option value="ducking">Ducking · redup saat bicara</option>
      </select></label>
      <NumberField name="Mulai lagu" value={work.music_offset/1000} change={v=>update({music_offset:Math.round(v*1000)})}/>
      <Level name="musik" level={work.song} change={song=>update({song})}/>
    </>}
    <h3>Narasi pembuka</h3>
    {lost(work.voice) && <p role="alert">Narasi hilang. Pilih pengganti atau nonaktifkan.</p>}
    <label>Suara narasi<select value={work.voice} disabled={locked} onChange={e=>update({voice:e.target.value,script:''})}>
      <option value="original">{voice?'Narasi asli':'Tanpa narasi'}</option>
      {voice && <option value="off">Nonaktifkan</option>}
      {lost(work.voice) && <option value={work.voice}>Narasi tidak tersedia</option>}{options}
    </select></label>
    {!locked && (work.voice==='original'?voice:work.voice!=='off') && <>
      {work.voice!=='original' && <label>Subtitle narasi · waktu perkiraan
        <textarea rows={3} placeholder="Ketik narasi sesuai rekaman" maxLength={2000} value={work.script} onChange={e=>update({script:e.target.value})}/>
      </label>}
      <Level name="narasi" level={work.narration} change={narration=>update({narration})}/>
    </>}
    <p>Unggah audio lokal untuk musik atau narasi. Rekaman pengganti memakai gambar diam dan jeda akhir 0,5 detik.</p>
  </>
}
