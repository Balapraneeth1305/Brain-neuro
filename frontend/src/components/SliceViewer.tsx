import { useEffect, useRef, useState } from 'react'
import { Layers2, ScanEye } from 'lucide-react'
import type { PredictionSlice } from '../api/client'

const regionDefinitions = [
  { name: 'Necrotic core', color: [30, 144, 255] },
  { name: 'Edema', color: [255, 200, 0] },
  { name: 'Enhancing', color: [200, 30, 58] },
] as const

type RegionName = (typeof regionDefinitions)[number]['name']

interface SliceViewerProps {
  slices: PredictionSlice[]
  onSliceChange?: (slice: PredictionSlice) => void
}

function loadImage(src: string) {
  return new Promise<HTMLImageElement>((resolve, reject) => {
    const image = new Image()
    image.onload = () => resolve(image)
    image.onerror = () => reject(new Error('Could not render the slice image.'))
    image.src = src
  })
}

export function SliceViewer({ slices, onSliceChange }: SliceViewerProps) {
  const [selectedIndex, setSelectedIndex] = useState(0)
  const [modality, setModality] = useState('T1')
  const [showMask, setShowMask] = useState(true)
  const [showHeatmap, setShowHeatmap] = useState(false)
  const [opacity, setOpacity] = useState(0.65)
  const [regions, setRegions] = useState<Record<RegionName, boolean>>({
    'Necrotic core': true,
    Edema: true,
    Enhancing: true,
  })
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const slice = slices[selectedIndex]

  useEffect(() => {
    let active = true
    async function renderSlice() {
      const canvas = canvasRef.current
      if (!canvas || !slice) return
      try {
        const [base, mask, heatmap] = await Promise.all([
          loadImage(slice.images[modality] || ''),
          showMask ? loadImage(slice.mask_overlay) : Promise.resolve(null),
          showHeatmap ? loadImage(slice.heatmap) : Promise.resolve(null),
        ])
        if (!active) return
        canvas.width = base.naturalWidth || 240
        canvas.height = base.naturalHeight || 240
        const context = canvas.getContext('2d')
        if (!context) return
        context.clearRect(0, 0, canvas.width, canvas.height)
        context.drawImage(base, 0, 0, canvas.width, canvas.height)

        if (mask) {
          const layer = document.createElement('canvas')
          layer.width = canvas.width
          layer.height = canvas.height
          const layerContext = layer.getContext('2d', { willReadFrequently: true })
          if (layerContext) {
            layerContext.drawImage(mask, 0, 0, layer.width, layer.height)
            const pixels = layerContext.getImageData(0, 0, layer.width, layer.height)
            for (let offset = 0; offset < pixels.data.length; offset += 4) {
              const [red, green, blue] = pixels.data.slice(offset, offset + 3)
              const region = regionDefinitions.find(({ color }) =>
                Math.abs(red - color[0]) < 8 &&
                Math.abs(green - color[1]) < 8 &&
                Math.abs(blue - color[2]) < 8,
              )
              if (!region || !regions[region.name]) pixels.data[offset + 3] = 0
              else pixels.data[offset + 3] = Math.round(pixels.data[offset + 3] * opacity)
            }
            layerContext.putImageData(pixels, 0, 0)
            context.drawImage(layer, 0, 0)
          }
        }

        if (heatmap) {
          context.globalAlpha = opacity
          context.drawImage(heatmap, 0, 0, canvas.width, canvas.height)
          context.globalAlpha = 1
        }
      } catch {
        const context = canvasRef.current?.getContext('2d')
        if (context && canvasRef.current) {
          context.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height)
        }
      }
    }
    void renderSlice()
    return () => { active = false }
  }, [slice, modality, showMask, showHeatmap, opacity, regions])

  if (!slice) return <div className="empty-panel">No slice images were returned by the API.</div>

  return (
    <section className="slice-viewer">
      <div className="slice-toolbar">
        <div className="modality-tabs" role="tablist" aria-label="MRI modality">
          {['T1', 'T1ce', 'T2', 'FLAIR'].map((item) => (
            <button type="button" role="tab" aria-selected={modality === item} className={modality === item ? 'selected' : ''} key={item} onClick={() => setModality(item)} title={item === 'T1ce' ? 'T1 contrast enhanced' : item}>{item}</button>
          ))}
        </div>
        <div className="slice-index">Slice <strong>{slice.slice_index}</strong><span> · {selectedIndex + 1} of {slices.length}</span></div>
      </div>

      <div className="slice-canvas-wrap">
        <canvas ref={canvasRef} aria-label={`${modality} slice ${slice.slice_index} with segmentation overlays`} />
        <span className="canvas-modality">{modality}</span>
        <span className="canvas-size">240 × 240</span>
        {slice.tumor_pixels === 0 && <span className="no-tumor-badge">No segmented tumor on this slice</span>}
      </div>

      <div className="slice-slider-row">
        <span>{slices[0]?.slice_index}</span>
        <input aria-label="Select MRI slice" type="range" min="0" max={Math.max(0, slices.length - 1)} value={selectedIndex} onChange={(event) => {
          const nextIndex = Number(event.target.value)
          setSelectedIndex(nextIndex)
          if (slices[nextIndex]) onSliceChange?.(slices[nextIndex])
        }} />
        <span>{slices[slices.length - 1]?.slice_index}</span>
      </div>

      <div className="overlay-controls">
        <label className="toggle-row"><input type="checkbox" checked={showMask} onChange={(event) => setShowMask(event.target.checked)} /><Layers2 size={16} /> Tumor mask</label>
        <label className="toggle-row"><input type="checkbox" checked={showHeatmap} onChange={(event) => setShowHeatmap(event.target.checked)} /><ScanEye size={16} /> XAI heatmap</label>
        <label className="opacity-control">Opacity <input aria-label="Overlay opacity" type="range" min="0.15" max="1" step="0.05" value={opacity} onChange={(event) => setOpacity(Number(event.target.value))} /></label>
      </div>

      <div className="region-toggles">
        {regionDefinitions.map(({ name, color }) => (
          <label key={name} className="region-toggle">
            <input type="checkbox" checked={regions[name]} disabled={!showMask} onChange={(event) => setRegions((current) => ({ ...current, [name]: event.target.checked }))} />
            <span className="region-swatch" style={{ backgroundColor: `rgb(${color.join(',')})` }} />
            {name}
          </label>
        ))}
      </div>
    </section>
  )
}
