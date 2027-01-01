// Only the static Dialogue subset emitted by web/api/editor/captions.py.
// Keep the server's karaoke windows, line breaks, positions and title overlap
// rules even when the browser cannot start the libass worker.
function milliseconds(value) {
  const [h,m,s] = value.split(':').map(Number)
  return Math.round((h*3600 + m*60 + s)*1000)
}

export function readCues(ass) {
  const width = Number(ass.match(/^PlayResX: (\d+)/m)?.[1])
  const height = Number(ass.match(/^PlayResY: (\d+)/m)?.[1])
  const style = ass.match(/^Style: (.*)$/m)?.[1].split(',')
  if (!width || !height || !style) return []
  const cues = []
  for (const line of ass.split('\n')) {
    if (!line.startsWith('Dialogue: ')) continue
    const fields = line.split(',')
    const [layer,start,end] = fields
    const body = fields.slice(9).join(',')
    const position = body.match(/\\pos\((\d+),(\d+)\)/)
    if (!position) continue
    const size = body.match(/\\fs(\d+)/)?.[1] ?? style[2]
    const border = body.match(/\\bord([\d.]+)/)?.[1] ?? style[16]
    const parts = []
    for (const match of body.matchAll(/\{[^{}]*?\\c&H([\da-f]{2})([\da-f]{2})([\da-f]{2})&\}((?:\\\{|[^{])*)/gi)) {
      const [,b,g,r,text] = match
      parts.push({color:'#'+r+g+b, text:text.replaceAll('\\N','\n').replace(/\\([{}])/g,'$1')})
    }
    cues.push({start:milliseconds(start), end:milliseconds(end), parts, style:{
      left:100*position[1]/width+'%', top:100*position[2]/height+'%', zIndex:Number(layer.slice(10)),
      fontSize:100*size/width+'cqw', WebkitTextStroke:200*border/width+'cqw black'
    }})
  }
  return cues
}

export function TextCues({cues,time}) {
  return cues.filter(c => c.start <= time && time < c.end).map((cue,i) =>
    <div className="ed-cue" key={i} style={cue.style}>
      {cue.parts.map(({text,color},j) => <span key={j} style={{color}}>{text}</span>)}
    </div>)
}
