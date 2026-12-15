import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '')
  const base = (env.VITE_API_BASE || '/api').replace(/\/$/, '')
  if (!/^\/[\w/-]+$/.test(base) || base.includes('//')) {
    throw new Error('VITE_API_BASE must be a same-origin path such as /api.')
  }
  return {
    plugins: [react(), tailwindcss()],
    server: {
      proxy: {
        [base + '/']: {
          target: env.API_PROXY_TARGET || 'http://127.0.0.1:8000',
          changeOrigin: true,
          rewrite: path => path.slice(base.length),
        },
      },
    },
    test: { environment: 'jsdom', setupFiles: ['./tests/setup.js'] },
  }
})
