import esbuild from "esbuild";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const scriptDir = dirname(fileURLToPath(import.meta.url));
const projectRoot = resolve(scriptDir, "..");
const entryFile = resolve(projectRoot, "src/frontend/static/app/noprepp-entry.js");
const outputFile = resolve(projectRoot, "src/frontend/static/app/noprepp-app.bundle.js");

await esbuild.build({
  entryPoints: [entryFile],
  bundle: true,
  format: "iife",
  platform: "browser",
  outfile: outputFile,
  loader: {
    ".js": "js",
    ".jsx": "jsx",
  },
  define: {
    "process.env.NODE_ENV": "\"production\"",
  },
  jsx: "transform",
  jsxFactory: "React.createElement",
  jsxFragment: "React.Fragment",
  sourcemap: true,
  target: ["es2020"],
  logLevel: "info",
});
