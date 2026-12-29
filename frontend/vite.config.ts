import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { defineConfig } from 'vite'

const apiTarget = process.env.VITE_DEV_PROXY_TARGET || 'http://127.0.0.1:8000'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    proxy: {
      '/health': { target: apiTarget, changeOrigin: true },
      '/predict': { target: apiTarget, changeOrigin: true },
      '/predict-3d': { target: apiTarget, changeOrigin: true },
      '/analyses': { target: apiTarget, changeOrigin: true },
      '/api/v1': { target: apiTarget, changeOrigin: true },
    },
  },
})
