import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { PatientBrainViewer3D } from '../components/PatientBrainViewer3D'
import type { SceneManifest, SceneStructure } from '../api/client'

const base = '/research-example'

async function loadMesh(structure: SceneStructure, signal: AbortSignal) {
  const response = await fetch(`${base}/${encodeURIComponent(structure.mesh_file)}`, { signal })
  if (!response.ok) throw new Error('Example mesh could not be loaded.')
  return response.arrayBuffer()
}

export function ResearchExamplePage() {
  const [manifest, setManifest] = useState<SceneManifest | null>(null)
  const [error, setError] = useState(false)
  useEffect(() => {
    const controller = new AbortController()
    fetch(`${base}/scene_manifest.json`, { signal: controller.signal })
      .then(response => {
        if (!response.ok) throw new Error('Example unavailable')
        return response.json() as Promise<SceneManifest>
      })
      .then(setManifest)
      .catch(() => { if (!controller.signal.aborted) setError(true) })
    return () => controller.abort()
  }, [])
  return (
    <div className="page-narrow">
      <div className="page-heading">
        <span className="eyebrow">PUBLIC RESEARCH EXAMPLE</span>
        <h1>Brain and tumour visualization</h1>
        <p>MSD BRATS_370. The translucent brain surface is an approximate atlas alignment.
          Coloured regions are model predictions of tumour tissue, not histological diagnoses.</p>
      </div>
      {error ? <p>Example assets are unavailable. Generate them locally with make_research_example.py.</p>
        : manifest ? <PatientBrainViewer3D manifest={manifest} loadMeshBuffer={loadMesh} />
          : <p>Loading research example…</p>}
      <Link className="button button-secondary" to="/twin/upload">Back to upload</Link>
    </div>
  )
}
