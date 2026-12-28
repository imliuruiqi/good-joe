import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "vite";
import { viteSingleFile } from "vite-plugin-singlefile";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, "..");
const outTargetDir = path.resolve(rootDir, "..", "src", "iris", "trace");

const entries = [
  { input: "report.html", output: "_report_template.html" },
  { input: "index.html", output: "_index_template.html" },
];

for (const entry of entries) {
  const tmpOut = path.resolve(rootDir, "dist", entry.input.replace(/\.html$/, ""));
  await build({
    root: rootDir,
    logLevel: "warn",
    plugins: [viteSingleFile()],
    build: {
      outDir: tmpOut,
      emptyOutDir: true,
      minify: false,
      cssMinify: false,
      assetsInlineLimit: 100_000_000,
      rollupOptions: {
        input: path.resolve(rootDir, entry.input),
      },
    },
  });

  const builtFile = path.resolve(tmpOut, entry.input);
  const destFile = path.resolve(outTargetDir, entry.output);
  const html = fs.readFileSync(builtFile, "utf-8");

  if (html.includes("http://") || html.includes("https://")) {
    throw new Error(
      `Built ${entry.output} contains an external http(s):// URL — offline invariant violated!`,
    );
  }

  fs.writeFileSync(destFile, html, "utf-8");
  console.log(`Built ${entry.output} (${(Buffer.byteLength(html, "utf-8") / 1024).toFixed(1)} KB)`);
}
