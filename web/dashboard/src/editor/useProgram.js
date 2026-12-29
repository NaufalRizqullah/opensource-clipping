import { useEffect, useRef, useState } from 'react'
import { request } from './http'
import { length, ms } from './cuts'

export default function useProgram(base, draft, initial) {
  const [proxy, setProxy] = useState(null)
  const [error, setError] = useState('')
  const [refresh, setRefresh] = useState(0)
  const cuts = draft.cuts
  const key = JSON.stringify(cuts || null)
  const latest = useRef(cuts)
  latest.current = cuts
  const info = cuts ? {...initial.info, duration:ms(initial.source.intro+cuts.reduce((n,c)=>n+length(c),0))} : initial.info
  useEffect(() => {
    setError('')
    if (!latest.current) return
    const controller = new AbortController()
    const timer = setTimeout(async () => {
      try {
        const result = await request(base+'/program', {cuts:latest.current}, {signal:controller.signal})
        if (!controller.signal.aborted && result.id) setProxy({key,id:result.id})
      } catch (err) {
        if (!controller.signal.aborted) setError(err.message)
      }
    }, 220)
    return () => {clearTimeout(timer); controller.abort()}
  }, [base,key,refresh])
  const stale = !!cuts && proxy?.key !== key
  const src = base+(cuts && proxy ? '/program/'+proxy.id : '/media/master')
  return {src,info,stale,error,retry:()=>setRefresh(n=>n+1)}
}
