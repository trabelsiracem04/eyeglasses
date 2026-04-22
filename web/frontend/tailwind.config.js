/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,jsx}",
  ],
  theme: {
    extend: {
      colors: {
        'bg-primary': '#FAF7F2',
        'bg-secondary': '#F2EDE4',
        'bg-dark': '#1C1410',
        'bg-dark-hover': '#2A1F18',
        accent: '#8B5E3C',
        'accent-hover': '#7A5234',
        'accent-light': '#C4956A',
        'text-primary': '#1C1410',
        'text-secondary': '#6B5744',
        'text-muted': '#A08070',
        'text-on-dark': '#FAF7F2',
        border: '#E0D5C8',
        'border-strong': '#B8A89A',
      },
      fontFamily: {
        cormorant: ['Cormorant Garamond', 'serif'],
        jost: ['Jost', 'sans-serif'],
        sans: ['Jost', 'system-ui', 'sans-serif'],
      },
      boxShadow: {
        'sm-warm': '0 1px 3px rgba(28,20,16,0.06)',
        'md-warm': '0 4px 16px rgba(28,20,16,0.10)',
        'lg-warm': '0 8px 32px rgba(28,20,16,0.14)',
      },
      borderRadius: {
        premium: '4px',
        'premium-lg': '4px',
      },
      maxWidth: {
        container: '1280px',
      },
    },
  },
  plugins: [],
}
