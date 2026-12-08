# Deployment and browser tests

## Render

This repo is set up for Render with `render.yaml`.

- **Build command**: `pip install -r requirements.txt`
- **Start command**: `gunicorn pages.app:server --bind 0.0.0.0:$PORT`

In the Render dashboard, create a new **Web Service** from this repo. Render will detect `render.yaml` automatically (or you can paste the build/start commands manually).

The Render blueprint uses `/health/ready` for deployment health checks and declares
the production environment and Python runtime. `/version` also reports the public
environment label, commit SHA when supplied by the host, and deployment timestamp.
Security and privacy reporting guidance is available in `SECURITY.md` and
`PRIVACY.md`. The PayPal SDK loads only when the donation page is opened.
The web process also applies a request-size ceiling, request identifiers, and a
small per-process submission limit for robustness and evolution callbacks. This is
an initial public-preview safeguard; a shared Redis-backed limiter and background
worker remain required before increasing public experiment workloads.

CI also runs Playwright smoke tests against a real Gunicorn-hosted Dash process in
desktop and mobile Chromium viewports. The suite covers public routes, Learn page
interaction, the 60-strategy landscape, primary experiment modes, service health,
and response security headers. Failure screenshots, video, traces, and the HTML
report are retained as workflow artifacts.

To run the browser suite locally after installing Node.js:

```bash
npm install --ignore-scripts
npx playwright install chromium
npm run test:e2e
```

Playwright starts a one-worker Gunicorn process automatically unless
`E2E_BASE_URL` points to an existing staging deployment.
