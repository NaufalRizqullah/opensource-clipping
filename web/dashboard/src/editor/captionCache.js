import { fps } from './cuts.js'

// The exporter samples half-open ASS events on the 30 fps program clock.
// A title can cross several word boundaries, including gaps between words.
export function captionWindows(cues) {
  const edges = new Map()
  for (const {start,end} of cues) {
    const first = Math.ceil(start*fps/1000), stop = Math.ceil(end*fps/1000)
    if (stop <= first) continue
    edges.set(first,(edges.get(first) || 0)+1)
    edges.set(stop,(edges.get(stop) || 0)-1)
  }
  const windows = []
  let count = 0, first = 0
  for (const stop of [...edges.keys()].sort((a,b)=>a-b)) {
    if (count) windows.push({first,stop})
    count += edges.get(stop)
    first = stop
  }
  return windows
}

export function upcoming(windows, frame) {
  let lo = 0, hi = windows.length
  while (lo < hi) {
    const mid = (lo+hi) >>> 1
    if (windows[mid].stop <= frame) lo = mid+1
    else hi = mid
  }
  return lo
}

async function decode({blob,left,top,w,h,width,height}, first) {
  const img = new Image()
  img.alt = ''
  img.className = 'ed-glyphs'
  img.dataset.frame = first
  Object.assign(img.style, {
    left:100*left/width+'%', top:100*top/height+'%', width:100*w/width+'%', height:100*h/height+'%'
  })
  img.src = URL.createObjectURL(blob)
  try {
    await img.decode()
    return img
  } catch (error) {
    URL.revokeObjectURL(img.src)
    throw error
  }
}

// One cache per track, shared by play, pause and seeks. No React render,
// worker round trip, PNG encoding or image decoding on a cached frame.
export function cacheCaptions({video, layer, windows, renderer, onReady, onError}) {
  const cache = new Map()
  let frame, index, callback, busy = false, closed = false, ready = false
  const ahead = 12
  const limit = 32*1024*1024
  let bytes = 0
  function release(i,img) {
    if (img) {
      bytes -= img.naturalWidth*img.naturalHeight*4
      URL.revokeObjectURL(img.src)
    }
    cache.delete(i)
  }
  function show() {
    const img = windows[index]?.first <= frame && cache.get(index)
    if (img) {
      if (layer.firstChild !== img) layer.replaceChildren(img)
    } else if (layer.firstChild) layer.replaceChildren()
  }
  function missing() {
    // Prime the start again before replaying a long clip.
    const start = video.ended ? 0 : index
    for (let i=start; i<Math.min(start+ahead,windows.length); i++) {
      if (!cache.has(i)) return i
    }
    return -1
  }
  async function fill() {
    if (busy || closed) return
    busy = true
    try {
      while (!closed) {
        const i = missing()
        if (!ready && (i < 0 || i >= index+4 || bytes >= limit)) {
          ready = true
          onReady()
        }
        if (i < 0 || (bytes >= limit && i > index+1)) break
        const {first} = windows[i]
        const result = await renderer.captionAt(first/fps)
        if (closed) break
        const img = result ? await decode(result,first) : null
        if (closed || i !== missing()) {
          if (img) URL.revokeObjectURL(img.src)
          continue
        }
        cache.set(i,img)
        if (img) bytes += img.naturalWidth*img.naturalHeight*4
        if (i === index) show()
      }
    } catch (error) {
      if (!closed) onError(error)
    } finally { busy = false }
  }
  function update(next) {
    frame = next
    const i = upcoming(windows,frame)
    if (i !== index || video.ended) {
      index = i
      const start = video.ended ? 0 : index
      // Short clips retain decoded images across replay and scrubbing.
      if (windows.length > ahead || bytes >= limit) {
        for (const [key,img] of cache) {
          if (key !== index && (key < start-1 || key >= start+ahead || bytes >= limit && key < start))
            release(key,img)
        }
      }
      fill()
    }
    show()
  }
  function present(_,metadata) {
    if (closed) return
    update(Math.round(metadata.mediaTime*fps))
    callback = video.requestVideoFrameCallback(present)
  }
  const seek = () => update(Math.floor(video.currentTime*fps+1e-5))
  video.addEventListener('seeked',seek)
  video.addEventListener('ended',seek)
  callback = video.requestVideoFrameCallback(present)
  seek()
  return () => {
    closed = true
    video.cancelVideoFrameCallback(callback)
    video.removeEventListener('seeked',seek)
    video.removeEventListener('ended',seek)
    layer.replaceChildren()
    for (const [key,img] of cache) release(key,img)
  }
}
