import { readFileSync } from 'node:fs'
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

const projectConfig = JSON.parse(
  readFileSync(new URL('../config/project.json', import.meta.url), 'utf8')
)

export default defineConfig({
  plugins: [react()],
  server: {
    host: projectConfig.frontend.host,
    port: projectConfig.frontend.port,
    strictPort: true,
    proxy: {
      '/api': {
        target: `http://${projectConfig.frontend.local_api_host}:${projectConfig.backend.port}`,
        changeOrigin: true,
      },
    },
  },
  preview: {
    host: projectConfig.frontend.host,
    port: projectConfig.frontend.preview_port,
    strictPort: true,
  },
})
