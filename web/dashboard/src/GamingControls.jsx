export default function GamingControls({facecam, setFacecam, topPercent, setTopPercent, validTop,
  autoFacecamHeight, setAutoFacecamHeight, gameCrop, setGameCrop, editor = false}) {
  return <>
    <div className="form-group">
      <label className="form-label" htmlFor="facecam">{editor ? 'Area kamera (x:y:lebar:tinggi)' : 'Facecam in source pixels (x:y:width:height)'}</label>
      <input id="facecam" className="form-input" placeholder={editor ? 'auto atau 24:480:400:240' : 'auto or 24:480:400:240'}
        pattern="auto|[0-9]+(:[0-9]+){3}" maxLength={27} value={facecam} onChange={e => setFacecam(e.target.value)} />
    </div>
    <div className="form-group">
      <label className="form-label" htmlFor="heightMode">{editor ? 'Tinggi kamera' : 'Facecam height'}</label>
      <select id="heightMode" className="form-select" value={autoFacecamHeight ? 'auto' : 'manual'}
        onChange={e => setAutoFacecamHeight(e.target.value === 'auto')}>
        <option value="manual">{editor ? 'Manual · Persentase layar' : 'Manual · Screen percentage'}</option>
        <option value="auto">{editor ? 'Otomatis · Ikuti kamera' : 'Auto · Match webcam aspect ratio'}</option>
      </select>
    </div>
    <div className="form-group">
      <label className="form-label" htmlFor="topPercent">{editor ? 'Tinggi (%)' : 'Facecam (%)'}</label>
      <input id="topPercent" className="form-input" type="number" min="1" max="99" required disabled={autoFacecamHeight}
        value={topPercent} onChange={e => setTopPercent(e.target.value)} />
      {!editor && <output htmlFor="topPercent heightMode">
        {autoFacecamHeight ? 'Height follows the webcam in each clip. Gameplay fills the rest.'
          : validTop ? `Facecam ${topPercent}% · Gameplay ${100 - topPercent}%` : ''}
      </output>}
    </div>
    <div className="form-group">
      <label className="form-label" htmlFor="gameCrop">{editor ? 'Crop gameplay' : 'Center crop for gameplay'}</label>
      <select id="gameCrop" className="form-select" value={gameCrop} onChange={e => setGameCrop(e.target.value)}>
        <option>1:1</option><option>3:4</option>
      </select>
    </div>
  </>
}
