/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  corePlugins: {
    // Disable Preflight so Tailwind base resets don't override the existing
    // dark-theme design system (CSS custom properties in index.css).
    preflight: false,
  },
  theme: {
    extend: {},
  },
  plugins: [],
}
