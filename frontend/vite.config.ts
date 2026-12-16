import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig, loadEnv } from "vite";

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  return {
    plugins: [react(), tailwindcss()],
    // Dev only: the browser always calls same-origin /api; Vite forwards it to the local Python server.
    server: { port: 5173, proxy: { "/api": env.API_PROXY_TARGET || "http://127.0.0.1:8000" } },
    optimizeDeps: { exclude: ["onnxruntime-web"] },
  };
});
