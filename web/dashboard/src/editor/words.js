export const clock = ms => String(Math.floor(ms / 60000)).padStart(2,'0') + ':' +
  (ms % 60000 / 1000).toFixed(3).padStart(6,'0')

export function insert(words, at, duration, text) {
  const index = words.findIndex(word => word.end > at)
  const next = index === -1 ? duration : words[index].start
  if (next <= at) throw new Error('Pilih waktu kosong untuk menambah kata.')
  const end = Math.min(at + 1800, next)
  const tokens = text.trim().split(/\s+/)
  if (!text.trim() || end - at < tokens.length || tokens.some(t => t.length > 160))
    throw new Error('Periksa panjang teks dan ruang waktu.')
  const group = crypto.randomUUID()
  const result = [...words]
  result.splice(index === -1 ? words.length : index, 0, ...tokens.map((token, i) => ({
    id: crypto.randomUUID(), text: token, group, estimated: tokens.length > 1,
    start: at + Math.floor((end-at)*i/tokens.length), end: at + Math.floor((end-at)*(i+1)/tokens.length)
  })))
  return result
}

export function split(word, cursor) {
  const chars = Array.from(word.text)
  const point = cursor > 0 && cursor < word.text.length ? Array.from(word.text.slice(0,cursor)).length : Math.floor(chars.length/2)
  const first = chars.slice(0, point).join('').trim()
  const second = chars.slice(point).join('').trim()
  if (!first || !second || word.end-word.start < 2) throw new Error('Pilih titik di dalam kata.')
  const middle = word.start + Math.floor((word.end-word.start)/2)
  return [{...word,text:first,end:middle,estimated:true},
    {...word,id:crypto.randomUUID(),text:second,start:middle,estimated:true}]
}

export function merge(word, next) {
  const text = word.text + next.text
  if (text.length > 160) throw new Error('Gabungan terlalu panjang.')
  return {...word, text, end:next.end, estimated:word.estimated || next.estimated}
}
