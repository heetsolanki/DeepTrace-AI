# DeepTrace AI screening workspace

React, JavaScript, Vite and Tailwind CSS power a single-page image and video screening workspace. The default FastAPI model is EfficientNet-B0 Experiment 9. The browser sends one file on explicit submission. It holds previews and results in memory.

## Local development on Windows

Use Node.js 24 LTS with npm and the repository's configured Python environment. Start at the repository root in two PowerShell terminals.

Terminal 1 starts the API:

```powershell
.\venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Terminal 2 starts the workspace:

```powershell
Set-Location .\frontend
npm.cmd ci
npm.cmd run dev
```

Open the URL printed by Vite. The status control checks model availability and supports a manual recheck. For a demo, verify the loaded model via the proxied status endpoint:

```powershell
Invoke-RestMethod http://localhost:5173/api/status
```

## Configuration and build

Defaults work without an environment file. For a custom path or port, copy `.env.example` to `.env.local` and restart Vite. `VITE_API_BASE` is a public same-origin prefix, default `/api`. `API_PROXY_TARGET` points Vite at FastAPI, default `http://127.0.0.1:8000`. Requests to `/api/status`, `/api/predict/image` and `/api/predict/video` reach FastAPI with the prefix stripped.

```powershell
npm.cmd test
npm.cmd run build
npm.cmd run preview
```

The production build is in `dist/`. A static deployment must route the API prefix to FastAPI before its SPA fallback, strip the prefix, allow multipart overhead above the 100 MiB video limit, and allow time for video requests. Keep the Python service and its model configuration server-side. Tailwind 4 uses the Vite plugin and the CSS import. [Official installation instructions](https://tailwindcss.com/docs/installation/using-vite)

## Tests and limitations

Vitest and React Testing Library exercise file rules, multipart requests, error parsing, availability, cancellation, stale responses, retry and result rendering with API fixtures. From the repository root, run the Python regression suite with `.\venv\Scripts\python.exe -m pytest tests/ -q`.

Image uploads accept JPEG, PNG or WebP up to 10 MiB and 20 million decoded pixels. Video uploads accept MP4/M4V, MOV, AVI, WebM or MKV up to 100 MiB and 60 seconds. A browser can lack playback support for a video the server can decode. The API checks the submitted file and determines its duration. The server admits two video requests per process.

Scores are uncalibrated. Image results distinguish full-image and largest-face views. Video decisions use sampled face scores and may be inconclusive. Coverage measures usable face frames. The service reports no percent completion. Stop waiting aborts the browser request; server processing may continue. [Backend contract](../docs/phase5a_frontend_api_plan.md)
