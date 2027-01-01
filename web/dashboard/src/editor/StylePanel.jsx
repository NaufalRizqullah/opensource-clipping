import { SlidersHorizontal } from 'lucide-react'

export default function StylePanel({style, fonts, edit}) {
  function slider(key, name, min, max, suffix = '%') {
    return <label className="ed-slider"><span>{name}</span><strong>{style[key]}{suffix}</strong>
      <input aria-label={name} type="range" min={min} max={max} value={style[key]}
        onChange={e => edit({[key]:+e.target.value},key)}/></label>
  }
  function toggle(key, name) {
    return <label className="ed-switch">{name}<input type="checkbox" checked={style[key]}
      onChange={e => edit({[key]:e.target.checked})}/></label>
  }
  return <section className="ed-style ed-panel">
    <h3 className="ed-row"><SlidersHorizontal size={17}/> Tampilan</h3>
    {toggle('enabled','Tampilkan subtitle')}
    <fieldset disabled={!style.enabled}>
      <div className="ed-presets">
        {Object.keys(fonts).map(key => <button key={key} aria-pressed={style.preset === key}
          onClick={() => edit({preset:key})}>{key[0]+key.slice(1).toLowerCase()}</button>)}
      </div>
      {toggle('karaoke','Karaoke')}
      <div className="ed-row">
        {['color','highlight'].map((key,i) => <label className="ed-color" key={key}>
          <input type="color" value={style[key]} onChange={e => edit({[key]:e.target.value},key)}/>{i ? 'Sorotan' : 'Teks'}</label>)}
      </div>
      {slider('words_per_group','Kata per grup',1,15,'')}
      {slider('size','Ukuran',40,200)}
      {slider('outline','Garis tepi',0,10,'')}
      <div className="ed-row"><strong>Posisi</strong>
        <select aria-label="Posisi" value={style.position} onChange={e => edit({position:e.target.value})}>
          <option value="layout">Otomatis</option><option value="custom">Manual</option>
        </select>
      </div>
      {style.position === 'custom' && <>{slider('x','Horizontal',0,100)}{slider('y','Vertikal',0,100)}</>}
    </fieldset>
  </section>
}
