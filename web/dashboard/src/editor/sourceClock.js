import { clamp, fps, frames, length } from './cuts.js'

// Inserted hooks refer to source footage. A flash or voiceover has no
// corresponding source frames, so leave the source parked during that gap.
export function sourceRanges(parts, opening, original) {
  if (!parts[0].offset) return parts
  const hooks = []
  if (!opening || opening.mode === 'original') {
    for (const [i,p] of original.entries()) {
      if (p.kind === 'main' || p.kind === 'voiceover') break
      if (!['hook','hook_v2'].includes(p.kind)) continue
      const first = frames(p.start), offset = frames(p.offset)
      const end = original[i+1] ? frames(original[i+1].offset) : parts[0].offset
      hooks.push({first,offset,stop:first+end-offset})
    }
  } else {
    let offset = 0
    for (const clip of opening.clips) {
      hooks.push({...clip,offset})
      offset += length(clip)+(opening.transition === 'none' ? 0 : opening.frames)
    }
  }
  return [...hooks,...parts]
}

export function sourceTime(ranges, seconds) {
  const frame = Math.floor(seconds*fps+1e-5)
  const p = ranges.find(part=>frame>=part.offset && frame<part.offset+length(part))
  if (!p) return null
  return seconds+(p.first-p.offset)/fps
}

// Hasil is the only audio and transport clock. Let the muted decoder play
// continuously. Seeking every frame can starve the decoder on long GOPs.
export function followProgram(output, source, ranges, onError) {
  let playing = !output.paused && output.readyState >= 3
  let closed = false, tick = 0, adjustAt = 0
  source.muted = true
  function sync() {
    if (!source.readyState || output.seeking) return
    const target = sourceTime(ranges,output.currentTime)
    const running = playing && !output.paused && target !== null
    if (!running) source.pause()
    if (target === null && !output.ended) return
    const end = (ranges.at(-1).stop-1)/fps
    const seconds = clamp(output.ended ? end : target,0,source.duration)
    const delta = seconds-source.currentTime
    if (!running) {
      if (Math.abs(delta) > .001) source.currentTime = seconds
      return
    }
    // Reposition on discontinuities, not on the ordinary jitter between two
    // decoders. Throttle speed adjustments to avoid resetting Chrome's clock.
    const now = performance.now()
    if (Math.abs(delta) > .10 && !source.seeking) {
      source.currentTime = seconds
      source.playbackRate = output.playbackRate
      adjustAt = now+250
    } else if (now >= adjustAt) {
      const correction = Math.abs(delta) > .025 ? .05*Math.sign(delta) : 0
      const rate = output.playbackRate*(1+correction)
      if (source.playbackRate !== rate) source.playbackRate = rate
      adjustAt = now+250
    }
    if (source.paused) source.play().catch(error=>{
      if (!closed && error.name !== 'AbortError') onError()
    })
  }
  function update() {
    sync()
    tick = requestAnimationFrame(update)
  }
  function start() {
    playing = true
    adjustAt = 0
    cancelAnimationFrame(tick)
    update()
  }
  function stop() {
    playing = false
    cancelAnimationFrame(tick)
    source.pause()
    sync()
  }
  const events = {playing:start, pause:stop, ended:stop, waiting:stop, seeking:stop, seeked:sync,
    ratechange:()=>{adjustAt=0; sync()}}
  for (const [name,fn] of Object.entries(events)) output.addEventListener(name,fn)
  source.addEventListener('loadedmetadata',sync)
  if (playing) start()
  else sync()
  return () => {
    closed = true
    cancelAnimationFrame(tick)
    source.pause()
    source.removeEventListener('loadedmetadata',sync)
    for (const [name,fn] of Object.entries(events)) output.removeEventListener(name,fn)
  }
}
