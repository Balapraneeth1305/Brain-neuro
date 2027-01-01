import { useEffect, useRef, useState } from 'react'
import { fetchArtifactArrayBuffer, getApiErrorMessage } from '../api/client'
import {
  getSessionMriFiles,
  parseNiftiBuffer,
  parseNiftiFile,
  PreviewUnavailableError,
  type ParsedNiftiVolume,
} from '../utils/niftiReader'

interface NiftiSliceViewerProps {
  analysisId: string
  tumorMaskUrl?: string
  anatomyMaskUrl?: string
}

type Plane = 'axial' | 'coronal' | 'sagittal'

const TUMOR_RGB: Record<number, [number, number, number]> = {
  1: [30, 144, 255],   // NCR/NET
  2: [245, 183, 0],    // Edema
  4: [225, 29, 72],    // Enhancing
}

function anatomyColor(labelId: number): [number, number, number] {
  const hue = (labelId * 47) % 360
  const s = 0.55
  const l = 0.58
  const c = (1 - Math.abs(2 * l - 1)) * s
  const x = c * (1 - Math.abs(((hue / 60) % 2) - 1))
  const m = l - c / 2
  let r = 0, g = 0, b = 0
  if (hue < 60) { r = c; g = x }
  else if (hue < 120) { r = x; g = c }
  else if (hue < 180) { g = c; b = x }
  else if (hue < 240) { g = x; b = c }
  else if (hue < 300) { r = x; b = c }
  else { r = c; b = x }
  return [Math.round((r + m) * 255), Math.round((g + m) * 255), Math.round((b + m) * 255)]
}

function PlaneCanvas({
  plane,
  sliceIndex,
  mri,
  tumorMask,
  anatomyMask,
  showTumor,
  showAnatomy,
  maskOpacity,
}: {
  plane: Plane
  sliceIndex: number
  mri: ParsedNiftiVolume | null
  tumorMask: ParsedNiftiVolume | null
  anatomyMask: ParsedNiftiVolume | null
  showTumor: boolean
  showAnatomy: boolean
  maskOpacity: number
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const refVol = mri ?? tumorMask ?? anatomyMask

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || !refVol) return
    const [nx, ny, nz] = refVol.dims
    let width = nx
    let height = ny
    if (plane === 'coronal') { width = nx; height = nz }
    else if (plane === 'sagittal') { width = ny; height = nz }

    canvas.width = width
    canvas.height = height
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    const img = ctx.createImageData(width, height)
    const out = img.data
    const range = Math.max(1e-6, (mri?.max ?? 1) - (mri?.min ?? 0))

    for (let v = 0; v < height; v += 1) {
      // Flip vertical so Superior sits at top of coronal/sagittal views.
      const srcV = height - 1 - v
      for (let u = 0; u < width; u += 1) {
        let x = 0, y = 0, z = 0
        if (plane === 'axial') { x = u; y = srcV; z = sliceIndex }
        else if (plane === 'coronal') { x = u; y = sliceIndex; z = srcV }
        else { x = sliceIndex; y = u; z = srcV }

        const idx = x + y * nx + z * nx * ny
        const px = (v * width + u) * 4

        let r = 16, g = 24, b = 40
        if (mri && idx < mri.data.length) {
          const norm = Math.max(0, Math.min(1, (mri.data[idx] - mri.min) / range))
          const gray = Math.round(norm * 255)
          r = gray; g = gray; b = gray
        }

        if (showAnatomy && anatomyMask && idx < anatomyMask.data.length) {
          const lbl = Math.round(anatomyMask.data[idx])
          if (lbl > 0) {
            const [cr, cg, cb] = anatomyColor(lbl)
            const a = maskOpacity * 0.65
            r = Math.round(r * (1 - a) + cr * a)
            g = Math.round(g * (1 - a) + cg * a)
            b = Math.round(b * (1 - a) + cb * a)
          }
        }

        if (showTumor && tumorMask && idx < tumorMask.data.length) {
          const lbl = Math.round(tumorMask.data[idx])
          const rgb = TUMOR_RGB[lbl]
          if (rgb) {
            const a = maskOpacity
            r = Math.round(r * (1 - a) + rgb[0] * a)
            g = Math.round(g * (1 - a) + rgb[1] * a)
            b = Math.round(b * (1 - a) + rgb[2] * a)
          }
        }

        out[px] = r
        out[px + 1] = g
        out[px + 2] = b
        out[px + 3] = 255
      }
    }
    ctx.putImageData(img, 0, 0)
  }, [plane, sliceIndex, mri, tumorMask, anatomyMask, showTumor, showAnatomy, maskOpacity, refVol])

  if (!refVol) return null
  const [sx, sy, sz] = refVol.spacing
  const aspect =
    plane === 'axial'
      ? `${refVol.dims[0] * sx} / ${refVol.dims[1] * sy}`
      : plane === 'coronal'
        ? `${refVol.dims[0] * sx} / ${refVol.dims[2] * sz}`
        : `${refVol.dims[1] * sy} / ${refVol.dims[2] * sz}`

  return (
    <canvas
      ref={canvasRef}
      style={{
        width: '100%',
        aspectRatio: aspect,
        imageRendering: 'pixelated',
        background: '#0f172a',
        borderRadius: '10px',
        display: 'block',
      }}
    />
  )
}

export function NiftiSliceViewer({ analysisId, tumorMaskUrl, anatomyMaskUrl }: NiftiSliceViewerProps) {
  const [mri, setMri] = useState<ParsedNiftiVolume | null>(null)
  const [tumorMask, setTumorMask] = useState<ParsedNiftiVolume | null>(null)
  const [anatomyMask, setAnatomyMask] = useState<ParsedNiftiVolume | null>(null)
  const [modalityName, setModalityName] = useState<string>('')
  const requestKey = JSON.stringify([analysisId, tumorMaskUrl, anatomyMaskUrl])
  const [completedRequest, setCompletedRequest] = useState<string | null>(null)
  const loading = completedRequest !== requestKey
  const [error, setError] = useState<string | null>(null)

  const [showTumor, setShowTumor] = useState(true)
  const [showAnatomy, setShowAnatomy] = useState(true)
  const [maskOpacity, setMaskOpacity] = useState(0.62)
  const [slices, setSlices] = useState<{ axial: number; coronal: number; sagittal: number }>({
    axial: 0, coronal: 0, sagittal: 0,
  })

  useEffect(() => {
    const controller = new AbortController()
    let active = true

    async function load() {
      const localFiles = getSessionMriFiles(analysisId)
      const preferredOrder = ['T1ce', 'FLAIR', 'T1', 'T2'] as const
      let loadedMri: ParsedNiftiVolume | null = null
      let loadedName = ''
      if (localFiles) {
        for (const key of preferredOrder) {
          const f = localFiles[key]
          if (f) {
            try {
              loadedMri = await parseNiftiFile(f)
              loadedName = key
              break
            } catch {
              // Fallback to next available modality
            }
          }
        }
      }

      let loadedTumor: ParsedNiftiVolume | null = null
      let loadedAnatomy: ParsedNiftiVolume | null = null
      if (tumorMaskUrl) {
        const buf = await fetchArtifactArrayBuffer(tumorMaskUrl, controller.signal)
        loadedTumor = await parseNiftiBuffer(buf)
      }
      if (anatomyMaskUrl) {
        const buf = await fetchArtifactArrayBuffer(anatomyMaskUrl, controller.signal)
        loadedAnatomy = await parseNiftiBuffer(buf)
      }

      if (loadedMri) {
        const refMask = loadedTumor ?? loadedAnatomy
        if (
          refMask &&
          (loadedMri.dims[0] !== refMask.dims[0] ||
            loadedMri.dims[1] !== refMask.dims[1] ||
            loadedMri.dims[2] !== refMask.dims[2])
        ) {
          // Never overlay a mask onto an incompatible local MRI grid.
          loadedMri = null
          loadedName = ''
        }
      }

      if (!active) return
      setError(null)
      setMri(loadedMri)
      setModalityName(loadedName)
      setTumorMask(loadedTumor)
      setAnatomyMask(loadedAnatomy)

      const ref = loadedMri ?? loadedTumor ?? loadedAnatomy
      if (ref) {
        setSlices({
          sagittal: Math.floor(ref.dims[0] / 2),
          coronal: Math.floor(ref.dims[1] / 2),
          axial: Math.floor(ref.dims[2] / 2),
        })
      }
    }

    load()
      .catch((err) => {
        if (active && !controller.signal.aborted) {
          setError(
            err instanceof PreviewUnavailableError
              ? err.message
              : getApiErrorMessage(err),
          )
        }
      })
      .finally(() => {
        if (active) setCompletedRequest(requestKey)
      })

    return () => {
      active = false
      controller.abort()
    }
  }, [analysisId, tumorMaskUrl, anatomyMaskUrl, requestKey])

  const refVol = mri ?? tumorMask ?? anatomyMask

  return (
    <div className="twin-slice-viewer">
      <div className="twin-slice-controls">
        <span className="twin-slice-source">
          {modalityName ? `Local ${modalityName} MRI + backend mask` : 'Generated mask cross-sections (raw MRI purged after analysis)'}
        </span>
        <div className="twin-slice-toggles">
          {tumorMask && (
            <label><input type="checkbox" checked={showTumor} onChange={(e) => setShowTumor(e.target.checked)} /> Tumour</label>
          )}
          {anatomyMask && (
            <label><input type="checkbox" checked={showAnatomy} onChange={(e) => setShowAnatomy(e.target.checked)} /> Anatomy</label>
          )}
          <label>
            Overlay
            <input type="range" min={0.15} max={1} step={0.05} value={maskOpacity} onChange={(e) => setMaskOpacity(Number(e.target.value))} />
          </label>
        </div>
      </div>

      {loading && <div className="twin-empty-state">Decoding patient NIfTI slices…</div>}
      {!loading && error && <div className="twin-empty-state twin-error">{error}</div>}
      {!loading && !error && !refVol && (
        <div className="twin-empty-state">No NIfTI slice volume available for this analysis.</div>
      )}

      {!loading && !error && refVol && (
        <div className="twin-plane-grid">
          {(['axial', 'coronal', 'sagittal'] as const).map((plane) => {
            const maxIdx = plane === 'sagittal' ? refVol.dims[0] - 1 : plane === 'coronal' ? refVol.dims[1] - 1 : refVol.dims[2] - 1
            return (
              <div key={plane} className="twin-plane-card">
                <div className="twin-plane-head">
                  <strong>{plane[0].toUpperCase() + plane.slice(1)}</strong>
                  <span>{slices[plane]} / {maxIdx}</span>
                </div>
                <PlaneCanvas
                  plane={plane}
                  sliceIndex={slices[plane]}
                  mri={mri}
                  tumorMask={tumorMask}
                  anatomyMask={anatomyMask}
                  showTumor={showTumor}
                  showAnatomy={showAnatomy}
                  maskOpacity={maskOpacity}
                />
                <input
                  type="range"
                  min={0}
                  max={maxIdx}
                  value={slices[plane]}
                  aria-label={`${plane} slice index`}
                  onChange={(e) => setSlices((prev) => ({ ...prev, [plane]: Number(e.target.value) }))}
                />
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}
