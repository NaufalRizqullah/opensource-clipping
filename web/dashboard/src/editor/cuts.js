export const fps = 30
export const ms = frame => Math.round(1000*frame/fps)
export const frames = time => Math.round(time*fps/1000)
export const length = c => c.stop-c.first
export const clamp = (n,min,max) => Math.min(max,Math.max(min,n))

export function program(cuts, intro) {
  let offset = intro
  return cuts.map(cut => {
    const part = {...cut, offset}
    offset += length(cut)
    return part
  })
}

export function toSource(parts, frame) {
  const part = parts.find(p => frame >= p.offset && frame < p.offset+length(p))
  return part && {id:part.id, frame:part.first+frame-part.offset}
}

export function snapToWord(value, words, edge) {
  let nearest = value, distance = 7
  for (const word of words) {
    const boundaries = edge === 'first' ? [word.start] : edge === 'stop' ? [word.end] : [word.start,word.end]
    for (const time of boundaries) {
      const difference = Math.abs(frames(time)-value)
      if (difference < distance) {distance = difference; nearest = frames(time)}
    }
  }
  return nearest
}

export function removeRange(cuts, selected, first, stop) {
  const part = cuts[selected]
  if (first < part.first || stop > part.stop || stop < first) throw new Error('Pilih rentang di dalam bagian aktif.')
  const next = cuts.slice()
  const copies = {}
  const keep = []
  if (first > part.first) keep.push({...part,stop:first})
  if (stop < part.stop) {
    const id = keep.length ? crypto.randomUUID() : part.id
    if (id !== part.id) copies[id] = part.id
    keep.push({...part,first:stop,id})
  }
  next.splice(selected,1,...keep)
  if (!next.length) throw new Error('Sisakan minimal satu bagian.')
  return {cuts:next,copies}
}
