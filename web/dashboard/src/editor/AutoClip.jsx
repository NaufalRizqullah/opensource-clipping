import { useState } from 'react'
import { useNavigate, useSearchParams, Link } from 'react-router-dom'
import { ArrowRight, Link2, UploadCloud, Sparkles, Film } from 'lucide-react'
import { uploadVideo } from '../api'
import { request } from './http'
import './auto.css'

export default function AutoClip({links}) {
  const navigate = useNavigate()
  const [params] = useSearchParams()
  const from = params.get('from')
  const [mode, setMode] = useState(links || from ? 'url' : 'file')
  const [url, setUrl] = useState(from ? location.origin+'/job/'+from : '')
  const [progress,setProgress] = useState('')
  const [error,setError] = useState('')
  async function submit(e) {
    e.preventDefault()
    const form = new FormData(e.currentTarget)
    setError('')
    try {
      const options = {
        count:Number(form.get('count')), seconds:Number(form.get('seconds')),
        topic:form.get('topic').trim(), ratio:form.get('ratio'), language:form.get('language')
      }
      const srt = form.get('srt')
      if (srt?.size) {
        if (srt.size > 512000) throw new Error('Ukuran SRT maksimal 512 KB.')
        options.srt = await srt.text()
      }
      if (mode==='url') options.url = url.trim()
      else {
        setProgress('Mengunggah video…')
        const data = await uploadVideo(form.get('file'))
        options.upload_id = data.upload_id
      }
      setProgress('Menyiapkan Auto Clip…')
      const {id} = await request('/api/editor/auto',options)
      navigate('/job/'+id)
    } catch(err) {
      setProgress('')
      setError(err.message)
    }
  }
  return <section className="auto-clip fade-in">
    <header><h2>Auto Clip</h2>
      <p>Temukan momen menarik, lalu edit dan ekspor setiap klip secara terpisah.</p>
    </header>
    <form className="card" onSubmit={submit}>
      <fieldset disabled={!!progress}>
        <div className="ac-tabs">
          <button type="button" aria-pressed={mode==='url'} onClick={()=>setMode('url')}><Link2 size={16}/>Link video</button>
          <button type="button" aria-pressed={mode==='file'} onClick={()=>setMode('file')}><UploadCloud size={16}/>File lokal</button>
        </div>
        {mode==='url' ? <label>{links?'Link publik atau link pustaka':'Link video di pustaka'}
          <input type="url" required value={url} onChange={e=>setUrl(e.target.value)} autoComplete="off"
            placeholder={links?'https://www.youtube.com/watch?v=…':location.origin+'/job/…'}/>
          <small>{links?'YouTube, TikTok, Instagram atau MP4 publik melalui HTTPS. Unduhan perlu internet, maksimal 1 GB dan 2 jam. ':''}
            Link halaman video dari pustaka ini bisa diproses tanpa internet.</small>
        </label> : <label>Video lokal<input name="file" type="file" required accept="video/*,.mkv,.webm,.avi,.mov,.ts"/>
          <small>Video hingga 2 GB dan 2 jam. File tetap di perangkat ini.</small></label>}
        <div className="ac-options">
          <label>Maksimal klip<input name="count" type="number" min="1" max="10" defaultValue="3" required/></label>
          <label>Target durasi (detik)<input name="seconds" type="number" min="3" max="120" defaultValue="30" required/></label>
          <label>Rasio hasil<select name="ratio">{['9:16','1:1','16:9','4:5','3:4'].map(v=><option key={v}>{v}</option>)}</select></label>
          <label>Bahasa audio<select name="language"><option value="">Deteksi otomatis</option>
            <option value="id">Indonesia</option><option value="en">Inggris</option><option value="ms">Melayu</option>
          </select></label>
        </div>
        <label>Prioritaskan topik (opsional)<input name="topic" maxLength={160} placeholder="Misalnya, tips memulai bisnis dari rumah"/></label>
        <details><summary>Gunakan subtitle sendiri</summary>
          <label>Subtitle SRT<input name="srt" type="file" accept=".srt"/>
            <small>Jika diisi, waktu SRT mengikuti video sumber dan menggantikan transkripsi otomatis.</small>
          </label>
        </details>
        {error && <p className="offline-warning" role="alert">{error}</p>}
        <div className="ac-run">
          <small>Whisper dan MiniLM berjalan lokal di Docker. Jumlah dan durasi mengikuti isi video.</small>
          <button className="btn btn-primary"><Sparkles size={16}/>{progress || 'Buat klip otomatis'}<ArrowRight size={16}/></button>
        </div>
      </fieldset>
    </form>
    <Link to="/new"><Film size={16}/>Pilih potongan sendiri lewat editor manual</Link>
  </section>
}
