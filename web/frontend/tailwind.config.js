/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,jsx}",
  ],
  theme: {
    extend: {
      colors: {
        navy: '#1a2f4a',
        charcoal: '#2d3e50',
        dark: '#0f1419',
        gold: '#c9a961',
        'light-bg': '#f8f9fa',
        'border-light': '#e0e4e8',
      },
      fontFamily: {
        inter: ['Inter', 'system-ui', 'sans-serif'],
      },
      spacing: {
        '128': '32rem',
        '144': '36rem',
      },
      boxShadow: {
        'sm-premium': '0 2px 8px rgba(0, 0, 0, 0.08)',
        'md-premium': '0 4px 16px rgba(0, 0, 0, 0.12)',
        'lg-premium': '0 8px 24px rgba(0, 0, 0, 0.16)',
        'xl-premium': '0 12px 32px rgba(0, 0, 0, 0.20)',
      },
      borderRadius: {
        'premium': '12px',
        'premium-lg': '16px',
      },
      maxWidth: {
        'container': '1400px',
      },
    },
  },
  plugins: [],
}

