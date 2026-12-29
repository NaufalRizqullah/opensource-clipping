import { useEffect, useMemo, useRef, useState } from 'react'
import { Captions, Combine, Plus, Scissors, Search, Trash2 } from 'lucide-react'
import { clock, insert, merge, split } from './words'

function Timing({name, value, min, max, commit}) {
  const [raw,setRaw] = useState(String(value / 1000))
  useEffect(() => setRaw(String(value/1000)), [value])
  return <label>{name} (detik)<input type="number" step=".001" value={raw} min={min/1000} max={max/1000}
    onChange={e => {
      setRaw(e.target.value)
      if (e.target.value && e.target.validity.valid) commit(Math.round(+e.target.value*1000))
    }} onBlur={() => setRaw(String(value / 1000))}/></label>
}

export default function Transcript({words, change, seek, time, duration, pause}) {
  const [selected, select] = useState(null)
  const [query, search] = useState('')
  const [newText, setNew] = useState('')
  const [error, setError] = useState('')
  const input = useRef()
  const lastIndex = useRef(0)
  const active = words.find(w => time >= w.start && time < w.end)
  const word = words.find(w => w.id === selected) || active || words[Math.min(lastIndex.current,words.length-1)]
  const index = words.indexOf(word)
  const next = words[index+1]
  const results = useMemo(() => words.filter(w => w.text.toLowerCase().includes(query.toLowerCase())), [words, query])
  function run(action) {
    try { setError(''); action() } catch (e) { setError(e.message) }
  }
  function replace(items, count = 1, key) {
    const edited = [...words]
    edited.splice(index,count,...items)
    change(edited, key && word.id + key)
    lastIndex.current = index
    // Retain a deleted ID so undo also restores the selection and its timing controls.
    if (items.length) select(items[0].id)
  }
  function choose(w) {
    pause()
    seek(w.start)
    setError('')
    input.current?.focus()
    input.current?.select()
    select(w.id)
  }
  // Only reconcile a long transcript at word boundaries, not on every video frame.
  const list = useMemo(() => results.map((w,i) => <span key={w.id}>
    {(!i || results[i-1].group !== w.group || query || w.start-results[i-1].end>750) && <small>{clock(w.start)}</small>}
    <button className={(w === active ? 'playing ' : '') + (w === word ? 'chosen' : '')}
      onClick={() => choose(w)}>{w.text}</button>
  </span>), [results, query, active, word])
  return <section className="ed-transcript ed-panel">
    <h3 className="ed-row"><Captions size={19}/> Subtitle <small>{words.length} kata</small></h3>
    <label className="ed-find"><Search size={16}/><input aria-label="Cari kata" placeholder="Cari kata…" value={query}
      onChange={e => search(e.target.value)} onKeyDown={e => {if (e.key === 'Enter' && results.length) choose(results[0])}}/></label>
    <div className="ed-words">
      {list}
      {!results.length && <p>{words.length ? 'Tidak ada kata yang cocok.' : 'Jeda video lalu ketik teks pertama di bawah.'}</p>}
    </div>
    <div className="ed-edit">
      {word && <>
        <div className="ed-row"><strong>Kata terpilih</strong><small>{word.estimated ? 'Waktu perkiraan' : 'Waktu klip'}</small></div>
        <textarea ref={input} aria-label="Teks kata" value={word.text} maxLength={160} rows={2} onFocus={pause}
          onChange={e => replace([{...word,text:e.target.value}],1,'text')}/>
        <div className="ed-row">
          <Timing name="Awal" value={word.start} min={words[index-1]?.end || 0} max={word.end-1}
            commit={start => replace([{...word,start,estimated:false}],1,'start')}/>
          <Timing name="Akhir" value={word.end} min={word.start+1} max={next?.start ?? duration}
            commit={end => replace([{...word,end,estimated:false}],1,'end')}/>
        </div>
        <div className="ed-row">
          <button disabled={word.text.length < 2} onClick={() => run(() => replace(split(word,input.current.selectionStart)))}><Scissors/> Pecah</button>
          <button disabled={!next || next.group !== word.group} onClick={() => run(() => replace([merge(word,next)],2))}><Combine/> Gabung</button>
          <button aria-label="Hapus kata" onClick={() => replace([])}><Trash2/></button>
        </div>
      </>}
      <form className="ed-row" onSubmit={e => {
        e.preventDefault()
        run(() => {
          const at = active?.end ?? time
          const updated = insert(words, at, duration, newText)
          change(updated)
          search('')
          choose(updated.find(w => w.start === at))
          setNew('')
        })
      }}>
        <input aria-label="Tambah teks" placeholder="Tambah teks…" value={newText} onFocus={pause} onChange={e => setNew(e.target.value)}/>
        <button aria-label="Tambah kata" disabled={!newText.trim()}><Plus/></button>
      </form>
      {error && <p role="alert">{error}</p>}
    </div>
  </section>
}
