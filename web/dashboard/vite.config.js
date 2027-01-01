import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// JASSUB 2.5.41 has no renderer option. Keep the libass worker and font
// loading, but request each static subtitle in advance. Fail the build
// on an incompatible upgrade instead of silently bringing back a video plane.
function subtitleImages() {
  return {
    name: 'subtitle-images',
    enforce: 'pre',
    transform(code, id) {
      if (!/\/jassub\/dist\/worker\/worker\.js(?:\?|$)/.test(id)) return
      const original = 'WebGL2Renderer.isSupported(ctrl) ?? WebGL1Renderer.isSupported(ctrl) ?? new Canvas2DRenderer(ctrl)'
      const renderer = 'export class ASSRenderer {'
      if (!code.includes(original) || !code.includes(renderer))
        this.error('Check JASSUB renderer integration after upgrading jassub')
      return "import { CaptionRenderer } from '/src/editor/captionRenderer.js'\n" +
        code.replace(original, 'new CaptionRenderer(ctrl)').replace(renderer, renderer + `
          captionAt(time) {
            const view = this._wasm.rawRender(time, 1)
            return view ? this._gpurender.render(readImages(view), self.HEAPU8RAW) : null
          }
        `)
    },
  }
}

export default defineConfig({
  plugins: [react(), subtitleImages()],
  worker: { format: 'es', plugins: () => [subtitleImages()] },
  optimizeDeps: { exclude: ['jassub'], include: ['jassub > throughput'] },
  server: {
    host: '0.0.0.0',
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://backend:8000',
        changeOrigin: true,
      },
    },
    watch: {
      usePolling: true,
    },
  },
})
