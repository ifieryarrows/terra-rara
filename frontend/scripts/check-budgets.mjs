import { readFile } from 'node:fs/promises';
import { gzipSync } from 'node:zlib';

const manifest = JSON.parse(await readFile('dist/.vite/manifest.json', 'utf8'));
const entryKey = Object.keys(manifest).find(key => manifest[key].isEntry);
if (!entryKey) throw new Error('No production entry in build manifest');
function closure(key, found = new Set()) {
  if (found.has(key)) return found;
  found.add(key);
  for (const imported of manifest[key]?.imports || []) closure(imported, found);
  return found;
}
async function sizes(keys) {
  const js = new Set(), css = new Set();
  for (const key of keys) { js.add(manifest[key].file); for (const file of manifest[key].css || []) css.add(file); }
  const sum = async files => (await Promise.all([...files].map(async file => gzipSync(await readFile('dist/' + file)).length))).reduce((a, b) => a + b, 0);
  return { jsGzipBytes: await sum(js), cssGzipBytes: await sum(css) };
}
const initial = await sizes(closure(entryKey));
const overviewKey = Object.keys(manifest).find(key => manifest[key].name === 'OverviewPage');
if (!overviewKey) throw new Error('No Overview route in build manifest');
const appShellKey = manifest['src/layouts/AppShell.tsx']
  ? 'src/layouts/AppShell.tsx'
  : Object.keys(manifest).find(key => manifest[key].name === 'AppShell');
if (!appShellKey) throw new Error('No AppShell route in build manifest');
const dashboard = await sizes(new Set([...closure(entryKey), ...closure(overviewKey), ...closure(appShellKey)]));
// Sanity guardrails in gzip bytes (not creative straightjackets). Aligned with
// modern SaaS/editorial landings (150-300 KB JS, 15-40 KB CSS) and rich financial
// dashboards (300-600 KB JS). Dynamic lazy chunks (e.g. WebGL/3D, news, heatmap)
// are excluded from initialJS.
const LIMITS = { initialJS: 250000, css: 35000, dashboardJS: 450000 };
const headroom = {
  initialJS: LIMITS.initialJS - initial.jsGzipBytes,
  css: LIMITS.css - initial.cssGzipBytes,
  dashboardJS: LIMITS.dashboardJS - dashboard.jsGzipBytes,
};
console.log(JSON.stringify({ initial, dashboardBeforeNewsAndHeatmap: dashboard, limits: LIMITS, headroomBytes: headroom }, null, 2));
const exceeded = Object.entries(headroom).filter(([, bytes]) => bytes < 0);
if (exceeded.length) {
  for (const [name, bytes] of exceeded) console.error(`Budget exceeded: ${name} is ${-bytes} gzip bytes above its ${LIMITS[name]} byte limit`);
  process.exitCode = 1;
}
const html = await readFile('dist/index.html', 'utf8');
if (!/<h1\b/i.test(html) || !html.includes('href="/dashboard"')) throw new Error('Critical landing HTML/CTA missing');
const workspace = await readFile('dist/workspace.html', 'utf8');
const workspaceBody = workspace.match(/<body\b[^>]*>([\s\S]*?)<\/body>/i)?.[1];
if (!workspaceBody) throw new Error('Workspace shell body missing');
if (/<h1\b/i.test(workspaceBody)) throw new Error('Workspace shell includes prerendered landing content');
