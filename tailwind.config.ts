import type { Config } from "tailwindcss";

const config: Config = {
  darkMode: "class",
  content: [
    "./app/**/*.{ts,tsx}",
    "./components/**/*.{ts,tsx}",
    "./lib/**/*.{ts,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        bg: "#0b1020",
        panel: "#121835",
        panel2: "#1a2147",
        ink: "#e8ecff",
        muted: "#8b95c9",
        accent: "#7c5cff",
        accent2: "#22d3ee",
        good: "#4ade80",
        warn: "#facc15",
        bad: "#f87171",
      },
      fontFamily: {
        sans: ["ui-sans-serif", "system-ui", "-apple-system", "Segoe UI", "Roboto", "Inter", "Arial"],
        mono: ["ui-monospace", "SFMono-Regular", "Menlo", "monospace"],
      },
      boxShadow: {
        glow: "0 0 0 1px rgba(124,92,255,0.35), 0 8px 30px rgba(124,92,255,0.15)",
      },
    },
  },
  plugins: [],
};
export default config;
