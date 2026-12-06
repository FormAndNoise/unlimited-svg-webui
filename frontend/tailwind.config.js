/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        app: '#0F1115',
        panel: '#161920',
        elevated: '#1E222B',
        subtle: '#2A303C',
        accent: '#3B82F6',
        ok: '#10B981',
        warn: '#F59E0B',
        danger: '#EF4444',
      },
    },
  },
  plugins: [],
};
