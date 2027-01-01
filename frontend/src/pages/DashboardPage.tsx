import { useMemo, useState } from 'react'
import { ArrowDownToLine, CircleHelp, FilePlus2, Layers3, Rotate3D } from 'lucide-react'
import { Link } from 'react-router-dom'
import { BrainViewer3D } from '../components/BrainViewer3D'
import { ResultsPanel } from '../components/ResultsPanel'
import { SliceViewer } from '../components/SliceViewer'
import { useAnalysisStore } from '../store/analysisStore'

export function DashboardPage() {
  const result = useAnalysisStore((state) => state.result)
  const fileNames = useAnalysisStore((state) => state.fileNames)
  const [currentSliceIndex, setCurrentSliceIndex] = useState(0)
  const slices = useMemo(() => result ? [...result.slices].sort((a, b) => a.slice_index - b.slice_index) : [], [result])

  if (!result) {
    return (
      <div className="page-narrow">
        <section className="empty-workspace-card">
          <Layers3 size={30} />
          <h1>No active 2D workstation scan</h1>
          <p>Upload consecutive <code>.h5</code> slices to inspect 2D overlays, or launch the 3D NIfTI Digital Twin pipeline for patient-specific anatomical and tumour meshes.</p>
          <div className="empty-workspace-actions">
            <Link className="button button-primary" to="/twin/upload"><Rotate3D size={17} /> Open 3D NIfTI Twin</Link>
            <Link className="button button-secondary" to="/upload"><FilePlus2 size={17} /> Upload 2D H5 slices</Link>
            <Link className="button button-secondary" to="/twin/history">3D History</Link>
          </div>
        </section>
      </div>
    )
  }
  const currentSlice = slices[Math.min(currentSliceIndex, Math.max(0, slices.length - 1))]
  const firstSlice = slices[0]?.slice_index
  const lastSlice = slices[slices.length - 1]?.slice_index

  return (
    <div className="dashboard-page">
      <div className="dashboard-heading">
        <div>
          <span className="eyebrow">ANALYSIS WORKSTATION</span>
          <h1>3D Digital Twin</h1>
          <p>{result.slice_count} slices analyzed · {fileNames.length ? fileNames[0] : 'MRI scan'}{fileNames.length > 1 ? ` + ${fileNames.length - 1} more` : ''}</p>
        </div>
        <div className="dashboard-actions">
          <Link className="button button-secondary" to="/upload"><FilePlus2 size={17} /> New analysis</Link>
          <Link className="button button-primary" to="/report"><ArrowDownToLine size={17} /> View report</Link>
        </div>
      </div>

      <div className="workstation-summary">
        <div><span className="summary-icon"><Layers3 size={17} /></span><span><strong>{result.slice_count}</strong><small>scanned slices</small></span></div>
        <div><span className="summary-icon crimson-icon"><Rotate3D size={17} /></span><span><strong>{result.physical_measurements_available
          ? `${result.volume_cm3?.toFixed(3) ?? 'Unavailable'}${result.volume_cm3 !== null ? ' cm³' : ''}`
          : `${result.tumor_pixel_count.toLocaleString()} pixels`}</strong><small>{result.physical_measurements_available ? 'segmented volume' : 'physical volume unavailable'}</small></span></div>
        <div><span className={`summary-status ${result.tumor_detected ? 'is-detected' : ''}`} /><span><strong>{result.tumor_detected ? 'Regions detected' : 'No regions detected'}</strong><small>segmentation result</small></span></div>
        {result.tumor_centroid !== null && <div><span className="summary-icon"><CircleHelp size={17} /></span><span><strong>{result.tumor_centroid.map((value) => Math.round(value)).join(', ')}</strong><small>pixel centroid · x, y, slice</small></span></div>}
      </div>

      {result.slice_count < 40 && (
        <div className="short-scan-notice"><CircleHelp size={17} /> This analysis contains {result.slice_count} slices. Upload 40+ consecutive slices for a more meaningful 3D view.</div>
      )}

      <div className="workstation-grid">
        <section className="workstation-panel scan-panel">
          <div className="workstation-panel-heading">
            <div><span className="panel-step">01</span><div><h2>Scan slices</h2><p>Browse modality and overlays</p></div></div>
            <span className="help-tip" title="T1ce means T1-weighted MRI with contrast enhancement; FLAIR suppresses fluid signal."><CircleHelp size={17} /></span>
          </div>
          {slices.length ? <SliceViewer slices={slices} onSliceChange={(slice) => setCurrentSliceIndex(slices.indexOf(slice))} /> : <div className="empty-panel">No slice images were returned.</div>}
          <div className="slice-range-caption">Slice range: {firstSlice ?? '—'} to {lastSlice ?? '—'}</div>
        </section>

        <section className="workstation-panel twin-panel">
          <div className="workstation-panel-heading">
            <div><span className="panel-step">02</span><div><h2>3D Digital Twin</h2><p>Drag to rotate · scroll to zoom</p></div></div>
            <span className="help-tip" title="Tumor coordinates are returned by the segmentation API and shown as a point cloud."><CircleHelp size={17} /></span>
          </div>
          <BrainViewer3D points={result.tumor_points} volume={result.volume_cm3} confidence={result.confidence} />
          <div className="twin-legend"><span><i className="legend-dot brain-dot" /> Brain surface</span><span><i className="legend-dot crimson" /> Segmented tumor points</span></div>
        </section>

        <section className="workstation-panel result-panel-wrap">
          <div className="workstation-panel-heading">
            <div><span className="panel-step">03</span><div><h2>AI results</h2><p>Segmentation summary</p></div></div>
          </div>
          <ResultsPanel result={result} currentSlice={currentSlice} />
        </section>
      </div>
      <p className="dashboard-disclaimer">Segmentation estimates are for research and educational use. They are not a diagnosis.</p>
    </div>
  )
}
