import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Backend: Lin's FastAPI service in WSL2 on 127.0.0.1:8000.
// The dev/preview proxy forwards /api there; SSE responses must stream
// unbuffered, so we strip Accept-Encoding (gzip can batch small chunks)
// and mark responses no-cache / no-transform for intermediary buffers.
const apiProxy = {
  target: 'http://127.0.0.1:8000',
  changeOrigin: true,
  configure: (proxy: {
    on: (event: string, handler: (...args: never[]) => void) => void;
  }) => {
    proxy.on('proxyReq', ((proxyReq: { removeHeader: (name: string) => void }) => {
      proxyReq.removeHeader('accept-encoding');
    }) as never);
    proxy.on('proxyRes', ((proxyRes: { headers: Record<string, string> }) => {
      proxyRes.headers['cache-control'] = 'no-cache, no-transform';
      proxyRes.headers['x-accel-buffering'] = 'no';
    }) as never);
  },
};

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': apiProxy,
    },
  },
  preview: {
    port: 4173,
    proxy: {
      '/api': apiProxy,
    },
  },
});
