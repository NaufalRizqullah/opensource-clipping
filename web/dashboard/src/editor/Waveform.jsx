import { useEffect, useRef, useState } from 'react'
import WaveSurfer from 'wavesurfer.js'
import Regions from 'wavesurfer.js/dist/plugins/regions.esm.js'
import { Minus, Plus } from 'lucide-react'
import { request } from './http'
import { clamp, fps, ms } from './cuts'
import { clock } from './words'

// Only draw a bounded window. The source video owns playback and the sole audio clock.
export default function Waveform({base,source,range,position,seek,commit,onGaps}) {
  const host = useRef(null)
  const callbacks = useRef()
  callbacks.current = {commit,seek}
  const total = source.frames
  const [zoom,setZoom] = useState(1)
  const span = Math.ceil(total/zoom)
  const [page,setPage] = useState(0)
  const start = Math.min(total-span,page*span)
  const stop = start+span
  const [warning,setWarning] = useState('')
  const [samples,setSamples] = useState([])
  const [drag,setDrag] = useState(null)
  useEffect(() => {
    if (position < start || position >= stop) setPage(Math.floor(Math.min(total-1,position)/span))
  },[position,zoom])
  useEffect(() => {
    const control = new AbortController()
    setSamples([])
    setWarning('')
    onGaps([])
    if (source.available && source.media.audio) {
      request(base+'/peaks?start='+ms(start)+'&stop='+Math.min(86400000,ms(stop))+'&pixels=900',null,{signal:control.signal})
        .then(data => {
          if (!control.signal.aborted) {
            setSamples(data.peaks.map(v => v/32768))
            onGaps(data.gaps)
          }
        }).catch(e => {if (!control.signal.aborted) setWarning(e.message)})
    }
    return () => control.abort()
  },[base,start,stop,source,onGaps])
  useEffect(() => {
    const regions = Regions.create()
    const wave = WaveSurfer.create({container:host.current,height:56,interact:false,cursorWidth:0,
      duration:span/fps,peaks:[samples.length ? samples : [0,0]],plugins:[regions],
      waveColor:'#9d94db',progressColor:'#9d94db',normalize:true,autoScroll:false})
    const toFrame = sec => clamp(start+Math.round(sec*fps),start,stop)
    wave.on('error', e => setWarning(e.message))
    wave.on('ready', () => {
      const a = Math.max(range.first,start), b = Math.min(range.stop,stop)
      if (a >= b) return
      regions.addRegion({start:(a-start)/fps,end:(b-start)/fps,color:'rgba(139,98,248,.28)',
        drag:false,resize:true,resizeStart:a===range.first,resizeEnd:b===range.stop,minLength:1/fps})
      regions.on('region-update', (region,side) => {
        setDrag(toFrame(side === 'start' ? region.start : region.end))
      })
      regions.on('region-updated', (region,side) => {
        setDrag(null)
        callbacks.current.commit(side === 'start' ? 'first' : 'stop',toFrame(side === 'start' ? region.start : region.end))
      })
    })
    return () => wave.destroy()
  },[samples,start,stop,span,range.first,range.stop])
  const changeZoom = next => {setZoom(next); setPage(Math.floor(position/Math.ceil(total/next)))}
  return <div className="cut-wave">
    <div className="ed-row">
      <strong>Waktu sumber</strong>
      <small>{drag != null ? clock(ms(drag)) : warning || (!source.media.audio ? 'Tanpa audio' : samples.length ? '30 fps' : 'Membaca audio…')}</small>
      <button title="Perkecil waveform" disabled={zoom===1} onClick={() => changeZoom(zoom/2)}><Minus/></button>
      <button title="Perbesar waveform" disabled={span<=30} onClick={() => changeZoom(zoom*2)}><Plus/></button>
    </div>
    <div className="cut-ticks">{[0,.25,.5,.75,1].map(f => <span key={f}>{clock(ms(start+Math.round(span*f)))}</span>)}</div>
    <div className="cut-waveform" onClick={e => {
      if (e.nativeEvent.composedPath().some(el => el.part?.contains('region-handle'))) return
      const rect=e.currentTarget.getBoundingClientRect()
      seek(start+Math.round((e.clientX-rect.left)/rect.width*span))
    }}>
      <div ref={host}/>
      <i style={{left:clamp((position-start)*100/span,0,100)+'%'}}/>
    </div>
    {zoom>1 && <input aria-label="Jendela waveform" type="range" value={page} min="0" max={Math.ceil(total/span)-1} onChange={e => setPage(+e.target.value)}/>}
  </div>
}
