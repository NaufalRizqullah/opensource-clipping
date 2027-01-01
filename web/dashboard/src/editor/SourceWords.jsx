import { useEffect, useRef, useState } from 'react'
import { Search } from 'lucide-react'
import { request } from './http'
import { ms, frames } from './cuts'
import { clock } from './words'

const rowHeight = 34
const count = 100
export default function SourceWords({base,position,seek,playing,onWindow}) {
  const list = useRef()
  const [query,setQuery] = useState('')
  const [page,setPage] = useState({offset:0,total:0,words:[]})
  const [target,setTarget] = useState({at:ms(position)})
  const [follow,setFollow] = useState(true)
  const [failed,setFailed] = useState(false)
  const cursor = ms(position)
  const current = page.words.findIndex(w=>w.start<=cursor && w.end>cursor)
  const first = page.words[0], last=page.words.at(-1)
  useEffect(()=>{
    const control = new AbortController()
    const params = new URLSearchParams({...target,limit:count,q:query})
    const timer = setTimeout(()=>{
      request(base+'/transcript?'+params,null,{signal:control.signal}).then(result=>{
        if (control.signal.aborted) return
        setPage(result)
        setFailed(false)
        onWindow(result.words)
        if (target.at != null && list.current) {
          const index = result.words.findIndex(w => w.end>target.at)
          list.current.scrollTop = Math.max(0,result.offset+Math.max(index,0)-2)*rowHeight
        }
      }).catch(()=>{ if (!control.signal.aborted) setFailed(true) })
    },query ? 180 : 35)
    return ()=>{clearTimeout(timer); control.abort()}
  },[base,query,target,onWindow])
  useEffect(()=>{
    if (!follow || query || !first) return
    if ((cursor < first.start && page.offset>0) ||
      (cursor>=last.end && page.offset+page.words.length<page.total)) {
      setTarget({at:cursor})
    } else if (current>=0 && list.current) {
      const row=(page.offset+current)*rowHeight
      if (row < list.current.scrollTop || row+rowHeight>list.current.scrollTop+list.current.clientHeight)
        list.current.scrollTop=Math.max(0,row-2*rowHeight)
    }
  },[current, follow, playing, Math.floor(position/15)])
  return <section className="cut-words">
    <div className="ed-row">
      <label className="ed-find"><Search size={15}/><input aria-label="Cari transkrip sumber" placeholder="Cari transkrip sumber…"
        value={query} maxLength={160} onChange={e=>{setQuery(e.target.value);setTarget({offset:0});list.current.scrollTop=0}}/></label>
      <button aria-pressed={follow} onClick={()=>{setFollow(!follow);if (!follow) {setQuery('');setTarget({at:cursor})}}}>Ikuti</button>
    </div>
    <div className="cut-scroll" ref={list} onWheel={()=>setFollow(false)} onTouchMove={()=>setFollow(false)}
      onScroll={e=>{
        const row=Math.floor(e.currentTarget.scrollTop/rowHeight)
        if ((row<page.offset || row>page.offset+count-14) && page.total>count) {
          setTarget({offset:Math.max(0,Math.min(page.total-count,row-20))})
        }
      }}>
      {!page.total && <p>{failed ? 'Transkrip belum tersedia.' : query ? 'Kata tidak ditemukan.' : 'Tanpa transkrip. Pilih waktu dengan penggaris atau waveform.'}</p>}
      <div style={{height:page.total*rowHeight,paddingTop:page.offset*rowHeight}}>
        {page.words.map((w,i)=><button key={w.id} className={current===i?'is-active':''}
          onClick={()=>seek(frames(w.start))}><time>{clock(w.start)}</time>
          <span>{w.text}</span>{w.estimated && <small title="Waktu perkiraan">≈</small>}</button>)}
      </div>
    </div>
  </section>
}
