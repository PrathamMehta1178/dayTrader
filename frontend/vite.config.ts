/// <reference types="vitest/config" />
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The FastAPI backend (`uv run daytrader serve`) listens on 127.0.0.1:8000.
const API = process.env.DAYTRADER_API ?? "http://127.0.0.1:8000";

const proxy = {
  "/api": { target: API, changeOrigin: true },
  "/ws": { target: API.replace(/^http/, "ws"), ws: true, changeOrigin: true },
};

export default defineConfig({
  plugins: [react()],
  server: { port: 5173, strictPort: true, proxy },
  preview: { port: 4173, proxy },
  test: {
    environment: "jsdom",
    setupFiles: ["./src/test/setup.ts"],
    css: false,
    restoreMocks: true,
  },
});
