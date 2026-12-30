import { clamp } from './cuts.js'

export const ratios = ['9:16','16:9','1:1','3:4','4:5']
export const aspect = ratio => {
  const [w,h] = ratio.split(':').map(Number)
  return w/h
}

// The browser and FFmpeg autorotate before display. All persisted pixels are upright.
export function upright({width,height,rotation}) {
  return rotation % 180 ? [height,width] : [width,height]
}

export function contained(width,height,videoWidth,videoHeight) {
  const scale = Math.min(width/videoWidth,height/videoHeight)
  const w = videoWidth*scale, h = videoHeight*scale
  return {left:(width-w)/2,top:(height-h)/2,width:w,height:h}
}

export function sourcePoint(x,y,display,[w,h]) {
  return [Math.round(clamp((x-display.left)/display.width,0,1)*w),
    Math.round(clamp((y-display.top)/display.height,0,1)*h)]
}

export function center([w,h],ratio) {
  const width = Math.min(w,Math.round(h*aspect(ratio)))
  const height = Math.min(h,Math.round(w/aspect(ratio)))
  return [Math.floor((w-width)/2),Math.floor((h-height)/2),width,height]
}

export function drag([x,y,w,h],corner,dx,dy,[width,height],ratio) {
  if (!corner) return [clamp(x+dx,0,width-w),clamp(y+dy,0,height-h),w,h]
  const left = corner.includes('w'), top = corner.includes('n')
  const ax = left ? x+w : x, ay = top ? y+h : y
  const maxW = left ? ax : width-ax, maxH = top ? ay : height-ay
  let nextW = clamp(w+(left ? -dx : dx),2,maxW)
  let nextH = clamp(h+(top ? -dy : dy),2,maxH)
  if (ratio) {
    const r = aspect(ratio)
    const minW = Math.ceil(Math.max(16,16*r))
    nextW = clamp(Math.abs(dx)>Math.abs(dy)*r ? nextW : Math.round(nextH*r),minW,Math.min(maxW,Math.round(maxH*r)))
    nextH = Math.min(maxH,Math.round(nextW/r))
  }
  return [left ? ax-nextW : ax,top ? ay-nextH : ay,nextW,nextH]
}

export function parseBox(value,[w,h],ratio) {
  if (!/^\d{1,6}(:\d{1,6}){3}$/.test(value)) return null
  const [x,y,width,height] = value.split(':').map(Number)
  if (x+width>w || y+height>h || Math.min(width,height)<(ratio ? 16 : 2)) return null
  if (ratio && Math.abs(width-height*aspect(ratio)) > Math.max(1,aspect(ratio))+.00001) return null
  return [x,y,width,height]
}

export function initialFraming(source,info) {
  const [source_width,source_height] = upright(source.media)
  const delta = name => Math.abs(aspect(name)-info.width/info.height)
  const ratio = ratios.includes(info.layout?.ratio) ? info.layout.ratio : ratios.reduce((a,b)=>delta(a)<delta(b) ? a : b)
  const render_height = info.layout?.render_height || String(Math.max(16,Math.min(info.width,info.height)))
  return {ratio,render_height,source_width,source_height,default:{mode:'original'},overrides:{}}
}

export function changeRatio(frame,ratio,preserveCamera=false) {
  const adapt = view => {
    if (view.mode === 'manual') return {mode:'manual',crop:center([frame.source_width,frame.source_height],ratio).join(':')}
    if (view.mode === 'gaming-split' || (view.mode === 'original' && !preserveCamera)) return {mode:'center'}
    return view
  }
  return {...frame,ratio,default:adapt(frame.default),
    overrides:Object.fromEntries(Object.entries(frame.overrides).map(([key,v])=>[key,adapt(v)]))}
}
