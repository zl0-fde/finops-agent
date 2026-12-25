/// <reference types="vitest/config" />
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// In development the UI runs on :5173 and forwards API calls to the API on :8000,
// so the browser sees one origin, as it does in production (the API serves the build).
const api = process.env.FINOPS_API_URL ?? "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      "/v1": api,
      "/demo": api,
      "/healthz": api,
    },
  },
  build: { outDir: "dist", sourcemap: false },
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: ["./src/setupTests.ts"],
    // The browser tests in e2e/ run with Playwright (npm run e2e), not vitest.
    include: ["src/**/*.test.{ts,tsx}"],
  },
});
