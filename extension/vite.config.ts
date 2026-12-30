import { defineConfig } from "vite";
import { copyFileSync, mkdirSync, readdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { buildSync } from "esbuild";
import { define, writeChromeTexts } from "./texts.mjs";

const root = dirname(fileURLToPath(import.meta.url));

export default defineConfig({
  define,
  plugins: [{
    name: "copy-manifest",
    closeBundle() {
      copyFileSync(resolve(root, "manifest.json"), resolve(root, "dist/manifest.json"));
      mkdirSync(resolve(root, "dist/icons"), { recursive: true });
      // One by one: cpSync ends the whole build without a word when the path has Korean letters.
      for (const icon of readdirSync(resolve(root, "icons"))) copyFileSync(resolve(root, "icons", icon), resolve(root, "dist/icons", icon));
      buildSync({
        entryPoints: [resolve(root, "src/content/index.ts")],
        outfile: resolve(root, "dist/content.js"),
        bundle: true,
        format: "iife",
        platform: "browser",
        target: "chrome120",
        minify: true,
        define,
      });
      writeChromeTexts(resolve(root, "dist"));
    }
  }],
  build: {
    outDir: "dist",
    emptyOutDir: true,
    target: "chrome120",
    rollupOptions: {
      input: {
        popup: resolve(root, "popup.html"),
        options: resolve(root, "options.html"),
        background: resolve(root, "src/background/index.ts")
      },
      output: {
        entryFileNames: "[name].js",
        chunkFileNames: "shared-[hash].js",
        assetFileNames: "assets/[name][extname]"
      }
    }
  }
});
