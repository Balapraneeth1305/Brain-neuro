import assert from 'node:assert/strict'
import { spawn, type ChildProcess } from 'node:child_process'
import net from 'node:net'

async function findFreePort(): Promise<number> {
  return await new Promise((resolve, reject) => {
    const server = net.createServer()
    server.on('error', reject)
    server.listen(0, '127.0.0.1', () => {
      const address = server.address()
      if (!address || typeof address === 'string') {
        server.close()
        reject(new Error('Could not allocate a local port.'))
        return
      }
      server.close(() => resolve(address.port))
    })
  })
}

async function waitForUrl(url: string, timeoutMs = 30_000): Promise<void> {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    try {
      const response = await fetch(url)
      if (response.ok || response.status === 503) return
    } catch {
      // Server may still be starting.
    }
    await new Promise((resolve) => setTimeout(resolve, 200))
  }
  throw new Error(`Timed out waiting for ${url}`)
}

function stopProcess(process: ChildProcess): Promise<void> {
  if (process.exitCode !== null) return Promise.resolve()
  return new Promise((resolve) => {
    process.once('exit', () => resolve())
    process.kill('SIGTERM')
  })
}

async function main() {
  const backendPort = await findFreePort()
  const vitePort = await findFreePort()
  const backendUrl = `http://127.0.0.1:${backendPort}`
  const viteUrl = `http://127.0.0.1:${vitePort}`

  const backend = spawn(
    process.execPath,
    [
      '-e',
      `const http=require('node:http');
       http.createServer((req,res)=>{
         res.setHeader('content-type','application/json');
         if(req.url==='${'/health'}'){
           res.statusCode=503;
           res.end(JSON.stringify({
             status:'degraded',
             database:'not_configured',
             device:'cpu',
             model_version:'test',
             model_3d_available:false,
             models_3d:{
               tumor_3d:{available:false,unavailable_reason:'test tumour checkpoint missing'},
               anatomy_3d:{available:false,unavailable_reason:'test anatomy checkpoint missing'}
             },
             modalities:['T1','T1ce','T2','FLAIR'],
             regions:['Necrotic core','Edema','Enhancing']
           }));
         } else {
           res.statusCode=404;
           res.end(JSON.stringify({detail:'not found'}));
         }
       }).listen(${backendPort},'127.0.0.1');`,
    ],
    { stdio: 'ignore' },
  )

  await waitForUrl(`${backendUrl}/health`)

  const vite = spawn(
    process.execPath,
    [
      'node_modules/vite/bin/vite.js',
      '--host',
      '127.0.0.1',
      '--port',
      String(vitePort),
      '--strictPort',
    ],
    {
      cwd: new URL('..', import.meta.url),
      env: {
        ...process.env,
        VITE_DEV_PROXY_TARGET: backendUrl,
        VITE_API_URL: '',
      },
      stdio: 'ignore',
    },
  )

  try {
    await waitForUrl(`${viteUrl}/health`)
    const response = await fetch(`${viteUrl}/health`)
    assert.equal(response.status, 503)
    const health = await response.json() as {
      status: string
      database: string
      model_3d_available: boolean
      models_3d: {
        tumor_3d: { available: boolean }
        anatomy_3d: { available: boolean }
      }
    }
    assert.equal(health.status, 'degraded')
    assert.equal(health.database, 'not_configured')
    assert.equal(health.model_3d_available, false)
    assert.equal(health.models_3d.tumor_3d.available, false)
    assert.equal(health.models_3d.anatomy_3d.available, false)
  } finally {
    await stopProcess(vite)
    await stopProcess(backend)
  }
}

await main()
