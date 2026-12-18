import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    // Bind loopback by default so the dev server is never network-exposed
    // unless explicitly opted in via VITE_DEV_HOST (mitigates CVE-2026-140097 class).
    host: process.env.VITE_DEV_HOST || '127.0.0.1',
    port: 5173,
    proxy: {
      '/api': {
        target: process.env.VITE_API_PROXY_TARGET || 'https://ifieryarrows-copper-mind.hf.space',
        changeOrigin: true,
        secure: false,
      },
    },
  },
  build: {
    manifest: true,
    outDir: 'dist',
    sourcemap: false,
  },
})
