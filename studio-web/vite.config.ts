import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  build: {
    outDir: "../src/bigsmall_harness/studio/static",
    emptyOutDir: true,
  },
  server: {
    proxy: {
      "/api": "http://127.0.0.1:7860",
      "/ws": { target: "ws://127.0.0.1:7860", ws: true },
    },
  },
});
