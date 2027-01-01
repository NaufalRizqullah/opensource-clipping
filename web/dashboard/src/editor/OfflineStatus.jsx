import { AudioLines, Camera, CircleCheck, HardDrive, RefreshCw, Type, Video } from 'lucide-react'
import { Link } from 'react-router-dom'
import './offline.css'

export default function OfflineStatus({config}) {
  const {ready, release, issues, capabilities, music_tracks, free_bytes, fonts, ffmpeg} = config
  const space = (free_bytes / 1024 ** 3).toLocaleString('id-ID', {maximumFractionDigits: 1})
  const rows = [
    ...(capabilities.generation ? [[Video,'Auto Clip','Whisper Base dan MiniLM', 'Model lokal · Link pustaka dan unggahan berfungsi offline']] : []),
    [Video, 'Render video', 'FFmpeg ' + ffmpeg, 'CPU · H.264 dan AAC'],
    [HardDrive, 'Penyimpanan', space + ' GiB tersedia', 'Ruang kosong pada volume editor'],
    [Type, 'Font subtitle', Object.keys(fonts).length + ' preset', Object.keys(fonts).join(' · ')],
    [AudioLines, 'Musik lokal', music_tracks + ' lagu', music_tracks ? 'Pilih di Komposisi → Audio' : 'Unggah audio sendiri di Komposisi'],
    [Camera, 'Kamera', capabilities.detector ? 'Deteksi lokal aktif' : 'Manual', 'Crop manual selalu tersedia dengan video sumber'],
  ]
  return <section className="offline-status fade-in">
    <header>
      <div><h2>Status offline</h2><p>OSC Web · {release}</p></div>
      <button className="btn btn-secondary" onClick={()=>location.reload()}><RefreshCw size={15}/>Periksa lagi</button>
    </header>
    {issues.map(({code,message})=><p role="status" className="offline-warning" key={message}>
      {message} <small>{code}</small>
    </p>)}
    {ready ? <>
      <h3><CircleCheck size={18}/> Editor lokal siap digunakan</h3>
      <p>Impor, pratinjau, dan ekspor berjalan di Docker. Gunakan video lokal dengan subtitle SRT atau tambahkan teks sendiri.</p>
      <dl>{rows.map(([Icon,name,value,note])=><div key={name}>
        <dt><Icon size={18}/>{name}</dt>
        <dd>{value}<small>{note}</small></dd>
      </div>)}</dl>
      {capabilities.generation && <Link to="/auto" className="btn btn-primary">Auto Clip</Link>}
      <Link to="/new" className="btn btn-secondary">Buka video lokal</Link>
    </> : <Link to="/" className="btn btn-secondary">Buka pustaka</Link>}
  </section>
}
