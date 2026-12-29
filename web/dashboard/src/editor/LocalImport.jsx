import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { ArrowRight, FileText, HardDrive, UploadCloud, X } from 'lucide-react'
import { uploadVideo } from '../api'
import { request } from './http'

export default function LocalImport() {
  const [file, setFile] = useState(null)
  const [srt, setSrt] = useState(null)
  const [src, setSrc] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const navigate = useNavigate()
  useEffect(() => {
    if (!file) return
    const url = URL.createObjectURL(file)
    setSrc(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  async function submit(e) {
    e.preventDefault()
    const data = new FormData(e.currentTarget)
    const start = Math.round(Number(data.get('start')) * 1000)
    const end = data.get('end') ? Math.round(Number(data.get('end')) * 1000) : null
    setError('')
    setBusy(true)
    try {
      if (end != null && end <= start) throw new Error('Pilih waktu akhir setelah awal video.')
      if (srt?.size > 512000) throw new Error('Ukuran SRT maksimal 512 KB.')
      let text = ''
      if (srt) {
        try { text = new TextDecoder('utf-8', {fatal: true}).decode(await srt.arrayBuffer()) }
        catch { throw new Error('Gunakan berkas SRT dengan encoding UTF-8.') }
      }
      const {upload_id} = await uploadVideo(file)
      const {id} = await request('/api/editor/imports', {upload_id, start, end, srt: text})
      navigate('/job/' + id)
    } catch (err) {
      setError(err.message)
      setBusy(false)
    }
  }
  return <form className="local-import fade-in" onSubmit={submit}>
    <div className="ed-row ed-tag"><HardDrive size={16} /> Di perangkat ini</div>
    <h2>Buka video lokal</h2>
    <p>Pilih video tanpa teks permanen untuk menambahkan atau memperbaiki subtitle.</p>
    <fieldset disabled={busy}>
      <label className="ed-drop" onDragOver={e => e.preventDefault()}
        onDrop={e => {e.preventDefault(); if (!busy) setFile(e.dataTransfer.files[0])}}>
        {file ? <><video src={src || undefined} preload="metadata" playsInline muted />{file.name} · Ganti video</> :
          <><UploadCloud size={40}/><strong>Tarik video ke sini atau pilih berkas</strong>
            <small>MP4, MOV, MKV, WebM, AVI, FLV, TS · Maks. 2 GB</small></>}
        <input aria-label="Video lokal" type="file" accept=".mp4,.mkv,.avi,.mov,.webm,.flv,.ts"
          onChange={e => setFile(e.target.files[0])} />
      </label>
      <div className="ed-row">
        <label className="ed-attach"><FileText size={18}/>{srt?.name || 'Tambahkan SRT (opsional)'}
          <input aria-label="Subtitle SRT" type="file" accept=".srt" onChange={e => setSrt(e.target.files[0])} />
        </label>
        {srt && <button type="button" className="btn btn-ghost" aria-label="Lepas SRT" onClick={() => setSrt(null)}><X size={16}/></button>}
      </div>
      <p>{srt ? 'Waktu SRT mengikuti sumber. Durasi tiap kata akan diperkirakan.' : 'Tanpa SRT, Anda bisa mengetik subtitle di editor.'}</p>
      <div className="ed-row ed-range">
        <label>Mulai (detik)<input type="number" min="0" step=".001" name="start" defaultValue="0" /></label>
        <label>Akhir (detik)<input type="number" min=".001" step=".001" name="end" placeholder="Sampai selesai" /></label>
      </div>
      {error && <p role="alert">{error}</p>}
      <button className="btn btn-primary" disabled={!file || busy}>{busy ? 'Mengimpor…' : 'Siapkan klip'} <ArrowRight size={16}/></button>
    </fieldset>
  </form>
}
