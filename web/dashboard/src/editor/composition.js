import { clamp, frames, length, ms } from './cuts.js'

export const level = (volume=100) => ({volume,muted:false,fade_in:0,fade_out:0})

export function defaults(initial) {
  return {intro:initial.source.intro,opening:{mode:'original',clips:[],transition:'none',frames:4},
    overlays:null,source:level(),music:'original',song:level(initial.info.music_volume ?? 25),
    mode:initial.info.music_mode || 'ducking',music_offset:0,voice:'original',narration:level(),script:''}
}

export function reorder(list,index,direction) {
  const next=list.slice()
  next.splice(index+direction,0,...next.splice(index,1))
  return next
}

export function moveLayer(layer,side,delta,max) {
  if (side==='start') {
    const first=clamp(layer.first+delta,Math.max(0,layer.first-layer.offset),layer.stop-1)
    return {...layer,first,offset:layer.offset+first-layer.first}
  }
  if (side==='end') return {...layer,stop:clamp(layer.stop+delta,layer.first+1,max)}
  const first=clamp(layer.first+delta,0,Math.max(0,max-length(layer)))
  return {...layer,first,stop:first+length(layer)}
}

export function introFrames(work,initial,assets) {
  const parts=initial.info.parts
  const vo=parts.find(p=>p.kind==='voiceover')
  const {opening,voice}=work
  const original=vo ? frames(vo.offset) : initial.source.intro
  const hook=opening.mode==='original' ? original :
    opening.clips.reduce((n,c)=>n+length(c)+(opening.transition==='none'?0:opening.frames),0)
  const track=assets.find(a=>a.id===voice)
  const narration=voice==='original' ? initial.source.intro-original :
    track ? Math.ceil(track.duration*30/1000)+15 : 0
  return {hook,narration,total:hook+narration}
}

export function stamp(n) {
  return ms(n)/1000
}
