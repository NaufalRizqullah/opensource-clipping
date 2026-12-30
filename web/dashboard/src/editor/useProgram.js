import { useEffect, useRef, useState } from 'react'
import { request } from './http'
import { length, ms } from './cuts'

export default function useProgram(base, draft, initial) {
  const [proxy, setProxy] = useState(null)
  const [error, setError] = useState('')
  const [refresh, setRefresh] = useState(0)
  const {cuts,framing,composition} = draft
  const latest = useRef(null)
  latest.current = cuts || framing || composition ? {cuts,framing,composition} : null
  const key = JSON.stringify(latest.current)
  const info = {...initial.info}
  if (cuts) info.duration = ms((composition?.intro ?? initial.source.intro)+cuts.reduce((n,c)=>n+length(c),0))
  else if (composition) info.duration += ms(composition.intro-initial.source.intro)
  if (proxy?.key === key) Object.assign(info,{width:proxy.width,height:proxy.height,duration:proxy.duration,audio:proxy.audio})
  useEffect(() => {
    setError('')
    if (!latest.current) return
    const controller = new AbortController()
    const timer = setTimeout(async () => {
      try {
        const result = await request(base+'/program', latest.current, {signal:controller.signal})
        if (!controller.signal.aborted && result.id) setProxy({key,...result})
      } catch (err) {
        if (!controller.signal.aborted) setError(err.message)
      }
    }, 220)
    return () => {clearTimeout(timer); controller.abort()}
  }, [base,key,refresh])
  const stale = !!latest.current && proxy?.key !== key
  const src = base+(latest.current && proxy ? '/program/'+proxy.id : '/media/master')
  return {src,info,stale,error,layouts:framing && !stale ? proxy?.layouts : null,retry:()=>setRefresh(n=>n+1)}
}
