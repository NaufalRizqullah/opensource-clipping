import { useEffect, useRef, useState } from 'react'
import { request } from './http'
import { contained, drag, sourcePoint } from './framing'
import { followProgram } from './sourceClock'

function boxStyle([x,y,w,h],[width,height]) {
  return {left:x/width*100+'%',top:y/height*100+'%',width:w/width*100+'%',height:h/height*100+'%'}
}

export default function CropMonitor({base,source,size,box,game,ratio,apply,pause,disabled,ranges,video,programSrc,setWaitingSource}) {
  const ref = useRef()
  const [area,setArea] = useState(null)
  const [proxy,useProxy] = useState(!source.direct)
  const [ready,setReady] = useState(source.direct)
  const [error,setError] = useState('')
  const [moving,setMoving] = useState(null)
  const start = useRef()
  // Let the result remain usable if the source genuinely fails. Otherwise
  // wait for the first playable source frame, including a freshly built proxy.
  useEffect(()=>{if (error) setWaitingSource(false)},[error,setWaitingSource])
  useEffect(()=>{
    if (!proxy || !source.available) return
    const controller = new AbortController()
    request(base+'/source-proxy',{}, {signal:controller.signal}).then(()=>{
      if (!controller.signal.aborted) setReady(true)
    }).catch(e=>{if (!controller.signal.aborted) setError(e.message)})
    return ()=>controller.abort()
  },[base,source.available,proxy])
  useEffect(()=>{
    const video = ref.current
    if (!video) return
    const resize = () => {
      if (video.videoWidth && video.clientWidth)
        setArea(contained(video.clientWidth,video.clientHeight,video.videoWidth,video.videoHeight))
    }
    const observer = new ResizeObserver(resize)
    observer.observe(video)
    video.addEventListener('loadedmetadata',resize)
    resize()
    return ()=>{observer.disconnect();video.removeEventListener('loadedmetadata',resize)}
  },[ready])
  useEffect(()=>{
    if (!ready || !ref.current || !video.current) return
    return followProgram(video.current,ref.current,ranges,()=>setError('Video sumber tidak dapat diputar.'))
  },[ready,video,programSrc,ranges])
  function point(e) {
    return sourcePoint(e.clientX,e.clientY,e.currentTarget.getBoundingClientRect(),size)
  }
  function begin(e) {
    if (disabled || e.button !== 0 || !e.isPrimary) return
    e.preventDefault()
    pause()
    e.currentTarget.setPointerCapture(e.pointerId)
    const [x,y] = point(e)
    start.current = {x,y,box,corner:e.target.dataset.corner}
  }
  function move(e,finish=false) {
    if (!start.current || !e.isPrimary) return
    const a = start.current, [x,y] = point(e)
    const next = drag(a.box,a.corner,x-a.x,y-a.y,size,ratio)
    if (!finish) return setMoving(next)
    start.current = null
    setMoving(null)
    if (next.join(':') !== a.box.join(':')) apply(next)
  }
  function onKey(e) {
    const dir = {ArrowLeft:[-1,0],ArrowUp:[0,-1],ArrowRight:[1,0],ArrowDown:[0,1]}[e.key]
    if (!dir || disabled) return
    e.preventDefault()
    const [dx,dy] = dir.map(n=>n*(e.shiftKey ? 10 : 1))
    apply(drag(box,e.altKey ? 'se' : null,dx,dy,size,ratio))
  }
  if (error || !ready) return <div className="cut-picture"><p role="status">{error || 'Menyiapkan video sumber…'}</p></div>
  return <div className="cut-picture frame-picture">
    <video ref={ref} src={base+'/source'+(proxy ? '?proxy=true' : '')} muted playsInline preload="auto"
      onCanPlay={()=>setWaitingSource(false)}
      onError={()=>{if (proxy) setError('Video sumber tidak dapat diputar.');else {setWaitingSource(true);setReady(false);useProxy(true)}}}/>
    {area && box && <div className="frame-area" style={area}
      onPointerDown={begin} onPointerMove={e=>move(e)} onPointerUp={e=>move(e,true)}
      onPointerCancel={()=>{start.current=null;setMoving(null)}}>
      {game && <div className="frame-game" style={boxStyle(game,size)}/>}
      <div className="frame-crop" style={boxStyle(moving || box,size)} tabIndex={0}
        role="group" aria-label="Kotak crop" onKeyDown={onKey}>
        {['nw','ne','sw','se'].map(corner=><i key={corner} data-corner={corner}/>)}
      </div>
    </div>}
  </div>
}
