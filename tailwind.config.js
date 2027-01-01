/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      // Not Tailwind steps: without these, border-white/12 drew a light grey line.
      opacity: { 8: "0.08", 12: "0.12" },
      // 2026-07-26 (audit LEAN-10): the pre-monochrome-redesign glass/hud
      // token set (colors.glass.*, hud.primary/muted, backdropBlur.glass,
      // borderRadius.hud, fade-in/slide-up) had zero usages left — the
      // .glass-panel/.glass-button styling lives in plain CSS classes in
      // src/styles/globals.css instead. Only hud.secondary and
      // animate-pulse-dot are still live; everything else is deleted rather
      // than left to describe a design system that no longer exists.
      colors: {
        hud: {
          // Driven at runtime by HUD.tsx (see secondaryInk); the literal is
          // the full-opacity value and the fallback if the var is unset.
          secondary: "var(--hud-secondary, #9CA3AF)",
        },
        // 2026-07-27 (owner request): the monochrome redesign (audit UI-06)
        // read as too flat/dull, so a single subtle accent pair was added on
        // top of it — a warm cream/gold (sampled from the app icon,
        // src-tauri/icons/128x128.png) for a couple of main headings only,
        // and a muted sage green for the "ready" state. Deliberately NOT a
        // saturated/bright yellow or green; both are dialed down to stay
        // inside the existing quiet-luxury palette, not compete with it.
        accent: {
          warm: "#E3D6A0",
          ready: "#8FBF9F",
          // Muted, desaturated problem states for the single-line system
          // status. Deliberately dusty rather than signal-red/amber so a
          // warning never shouts across a meeting room.
          warn: "#D8C07A",
          alert: "#D08C82",
        },
      },
      // Motion tokens live in src/styles/globals.css (:root); these expose
      // them to utilities as `duration-enter`, `ease-exit`, and so on.
      transitionDuration: {
        enter: "var(--dur-enter)",
        exit: "var(--dur-exit)",
        press: "var(--dur-press)",
      },
      transitionTimingFunction: {
        enter: "var(--ease-enter)",
        exit: "var(--ease-exit)",
        press: "var(--ease-press)",
      },
      animation: {
        "pulse-dot": "pulse-dot 2s ease-in-out infinite",
      },
      keyframes: {
        "pulse-dot": {
          "0%, 100%": { opacity: "1" },
          "50%": { opacity: "0.4" },
        },
      },
    },
  },
  plugins: [],
};
