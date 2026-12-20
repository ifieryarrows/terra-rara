# CopperMind Frontend Engineering Guide

This guide defines the **guardrails and motion architecture** for Terra Rara / CopperMind (`frontend/`). Executable tokens in `frontend/src/design/` remain authoritative; historical audits live in `docs/reports/` and `docs/implementation/`.

## 1. Creative Freedom vs. Hard Guardrails

Visual layout, landing narrative, section sequencing, component hierarchy, and aesthetic direction are **free to evolve** during redesigns. This document protects only what must never break: **financial data integrity**, **60 Hz motion feel**, **progressive visual performance**, **routing/prerender contracts**, and **accessibility**.

## 2. Financial Data Integrity (Non-Negotiable)

- Never replace missing values with `0`, fabricate live quotes/timestamps, or blend 5D weekly metrics with T+1 daily diagnostics under an unlabeled aggregate.
- Always display explicit dates (**UTC** for market dates), units, and horizon labels (`5D`, `20D`, `60D`, `120D`). Distinguish forecast dispersion/volatility badges (e.g. former "LOW RISK") from investment safety or model-quality warnings.
- Never repair crossed or incomplete quantile intervals (`q10`–`q90`) into a synthetic filled band; keep underlying published values inspectable in accessible disclosure/tables.
- Demo or preview fixtures on the landing page must be visibly labeled illustrative. The landing route must not poll live financial endpoints, run training, or trigger commentary generation.

## 3. Typography, Surfaces & Visual System (Balanced Defaults)

- Keep **Figtree** (self-hosted variable WOFF2, `font-display: swap`) as the crisp baseline UI, table, and body typeface with **`tabular-nums` mandatory** (`tnum`) on all financial figures. Pair it with **Source Serif 4** (self-hosted variable `opsz` WOFF2, weight `400–500`, `font-optical-sizing: auto`) exclusively for editorial display headlines (`>= 20px`) and clean **monospace** (`--cm-font-mono`) for ticker symbols, UTC dates, shortcuts, and checkpoint/JSON telemetry.
- Keep financial tables, charts, and dense metric panels on **high-contrast, opaque/clean reading surfaces** (no distracting effects behind tabular numbers). Expressive atmosphere, gradients, textures, and depth belong in hero/editorial bands and container framing.
- Consume semantic CSS tokens (`frontend/src/design/`) and chart tokens instead of scattering raw hex values. Always pair directional colors (`positive` / `negative`) with explicit signs or labels.

## 4. Motion Architecture (Preserved Core)

- Drive high-frequency scroll motion from native scroll via **`MotionValue`** (`scrollYProgress`); high-frequency progress must **never** enter React state.
- Keep UI transitions crisp (**160–240 ms**), prefer **`transform` / `opacity`** over layout properties (no animated `width` bars), and apply **immediate numeric updates** (no blur or re-key flicker obscuring live prices).
- Wrap the app in `MotionConfig reducedMotion="user"` and preserve clean static/readable layouts under `prefers-reduced-motion`, `Save-Data`, or small viewports.
- Gesture scroll steppers (`cinematic-scroll.ts`) are **optional**, not mandatory. If used, they must bypass zoom, horizontal gestures, modified keys, and focused controls.

## 5. Progressive Visuals & Optional 3D / WebGL / Shaders

Rich visual and animation libraries (**WebGL, Three.js, shaders, Rive, GSAP, Lenis**, etc.) are **allowed** under clean progressive-enhancement rules:

- Load strictly via **dynamic `import()`** (lazy chunk) after critical content paints — never in the static initial entry bundle.
- Capability-gate heavy GPU/3D scenes (capable desktop viewport + WebGL available + `!prefers-reduced-motion` + `!saveData`), falling back cleanly to a lightweight static/CSS/SVG presentation on mobile, low-power, or WebGL context-loss devices.
- Cap DPR (`<= 1.5–2`), pause loops when `document.hidden`, dispose GPU/observer/rAF resources on route exit, and never block financial charts or data views on scene readiness.

## 6. Routing, Prerendering & Accessibility

- Preserve route URLs: `/` (landing), `/dashboard` (overview), `/models`, `/validation`, `/system`, `/overview` (redirect alias), and `/?symbol=...` (forwards to `/dashboard` with query/hash intact).
- Lazy-load workspace pages, keep `QueryClient` outside route boundaries, keep Vite's prerender cache isolated (`node_modules/.vite-prerender`) from dev `.vite`, and maintain separate `dist/index.html` (prerendered landing) + `dist/workspace.html` (clean SPA shell).
- Preserve semantic landmarks (`main`, `nav`, `header`, `footer`), heading hierarchy, visible focus, keyboard navigation, Escape/focus restoration in modals/drawers, and keyboard-accessible chart tables.

## 7. Delivery Budgets & Verification

Budgets act as sanity guardrails — not creative straightjackets:

| Metric | Limit (gzip) | Scope |
| --- | :---: | --- |
| `initialJS` | **250 KB** | Static landing entry closure (lazy 3D/drawer/heatmap chunks excluded) |
| `css` | **35 KB** | Shared static stylesheet closure |
| `dashboardJS` | **450 KB** | Entry + `AppShell` + `OverviewPage` before lazy news/heatmap chunks |

Verify frontend changes from `frontend/`:

```bash
npm test && npm run lint && npm run build && npm run check:budgets
```
