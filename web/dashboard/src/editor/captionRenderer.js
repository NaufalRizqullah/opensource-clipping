import { Canvas2DRenderer } from 'jassub/dist/worker/renderers/2d-renderer.js'

// Each worker call returns its own cropped bitmap, including simultaneous
// title and karaoke text. The video never enters the canvas or PNG encoder.
export class CaptionRenderer extends Canvas2DRenderer {
  constructor({width, height}) {
    const canvas = new OffscreenCanvas(width, height)
    canvas.getContext('2d', {alpha:true, desynchronized:false, willReadFrequently:true})
    super(canvas)
    this.resizeCanvas(width, height)
  }

  resizeCanvas(width, height) {
    this.width = width
    this.height = height
  }

  async render(images, heap) {
    const {width, height} = this
    let left = width, top = height, right = 0, bottom = 0
    for (const {dst_x:x, dst_y:y, w, h} of images) {
      left = Math.min(left, x)
      top = Math.min(top, y)
      right = Math.max(right, x+w)
      bottom = Math.max(bottom, y+h)
    }
    left = Math.max(0,left)
    top = Math.max(0,top)
    const w = Math.min(width,right)-left, h = Math.min(height,bottom)-top
    if (w <= 0 || h <= 0) return null
    super.resizeCanvas(w,h)
    super.render(images.map(img => ({...img, dst_x:img.dst_x-left, dst_y:img.dst_y-top})), heap)
    const blob = await this.canvas.convertToBlob()
    return {blob,left,top,w,h,width,height}
  }
}
