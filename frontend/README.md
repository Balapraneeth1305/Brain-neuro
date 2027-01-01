# NeuroTwin-3D frontend

This Vite + React frontend is part of the full NeuroTwin-3D stack. For local setup, API keys, history storage, privacy, and Vercel deployment, see the [project README](../README.md).

Run locally from this directory:

```powershell
Copy-Item .env.example .env.local
npm install
npm run dev
```

For the automated local Vite proxy integration check:

```powershell
node tests/localProxyIntegration.test.ts
```
