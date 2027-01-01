import { useMemo, useState } from 'react'
import { ArrowLeft, Download, FileText } from 'lucide-react'
import { Link } from 'react-router-dom'
import { useAnalysisStore } from '../store/analysisStore'

export function ReportPage() {
  const result = useAnalysisStore((state) => state.result)
  const fileNames = useAnalysisStore((state) => state.fileNames)
  const analyzedAt = useAnalysisStore((state) => state.analyzedAt)
  const sceneSnapshot = useAnalysisStore((state) => state.sceneSnapshot)
  const [patientId, setPatientId] = useState('')
  const slices = useMemo(() => result ? [...result.slices].sort((a, b) => a.slice_index - b.slice_index) : [], [result])
  const keySlice = slices.reduce((best, current) => current.tumor_pixels > (best?.tumor_pixels ?? -1) ? current : best, slices[0])

  if (!result) {
    return (
      <div className="page-narrow">
        <section className="empty-workspace-card">
          <FileText size={30} />
          <h1>No active 2D analysis report</h1>
          <p>Run a 2D HDF5 scan analysis to print its summary here, or open a saved 3D volumetric report from 3D History.</p>
          <div className="empty-workspace-actions">
            <Link className="button button-primary" to="/twin/history">View 3D reports</Link>
            <Link className="button button-secondary" to="/upload">Upload 2D H5 slices</Link>
          </div>
        </section>
      </div>
    )
  }

  return (
    <div className="report-page">
      <div className="report-toolbar no-print">
        <Link to="/dashboard" className="text-link"><ArrowLeft size={17} /> Back to workstation</Link>
        <button type="button" className="button button-primary" onClick={() => window.print()}><Download size={17} /> Download PDF</button>
      </div>
      <article className="print-report">
        <header className="report-header">
          <div className="report-brand"><span className="brand-mark"><FileText size={22} /></span><div><strong>NeuroTwin-3D</strong><small>Explainable brain tumor digital twin</small></div></div>
          <div className="report-tag">RESEARCH ANALYSIS</div>
        </header>

        <div className="report-title">
          <div><span className="eyebrow">MRI SEGMENTATION SUMMARY</span><h1>Scan analysis report</h1><p>Generated {analyzedAt ? new Date(analyzedAt).toLocaleString() : '—'}</p></div>
          <div className={`report-status ${result.tumor_detected ? 'detected' : ''}`}><span />{result.tumor_detected ? 'Regions segmented' : 'No regions segmented'}</div>
        </div>

        <section className="report-info-grid">
          <label>Patient / case ID<input className="report-input no-print" placeholder="Enter an optional de-identified ID" value={patientId} onChange={(event) => setPatientId(event.target.value)} /><span className="print-only">{patientId || 'Not provided'}</span></label>
          <div><span>Scan files</span><strong>{fileNames.length || result.slice_count} H5 slices</strong></div>
          <div><span>Slice range</span><strong>{slices[0]?.slice_index ?? '—'} – {slices[slices.length - 1]?.slice_index ?? '—'}</strong></div>
          <div><span>Model output</span><strong>Segmentation only</strong></div>
        </section>

        <section className="report-section">
          <h2>Estimated region volumes</h2>
          <table className="report-table">
            <thead><tr><th>Region</th><th>Volume</th>{result.dice_vs_ground_truth !== null && <th>Dice score</th>}</tr></thead>
            <tbody>
              {result.regions.map((region) => (
                <tr key={region}><td><span className={`region-swatch report-swatch ${region === 'Necrotic core' ? 'blue' : region === 'Edema' ? 'yellow' : 'crimson'}`} />{region}</td>
                  <td>{result.physical_measurements_available
                    ? `${(result.volume_breakdown_cm3?.[region] ?? 0).toFixed(3)} cm³`
                    : `${(result.tumor_pixel_breakdown?.[region] ?? 0).toLocaleString()} pixels`}</td>
                  {result.dice_vs_ground_truth !== null && <td>{result.dice_vs_ground_truth[region] === undefined ? '—' : `${(result.dice_vs_ground_truth[region] * 100).toFixed(1)}%`}</td>}
                </tr>
              ))}
              <tr className="total-row">
                <td>{result.physical_measurements_available ? 'Total volume' : 'Total segmented pixels'}</td>
                <td>{result.physical_measurements_available
                  ? `${result.volume_cm3?.toFixed(3) ?? 'Unavailable'}${result.volume_cm3 !== null ? ' cm³' : ''}`
                  : result.tumor_pixel_count.toLocaleString()}</td>
                {result.dice_vs_ground_truth !== null && <td>—</td>}
              </tr>
            </tbody>
          </table>
        </section>

        {!result.physical_measurements_available && (
          <p className="muted-copy">Physical volume unavailable: {result.physical_measurements_reason}</p>
        )}

        <section className="report-metrics">
          {result.confidence !== null && <div><span>Mean segmentation confidence</span><strong>{(result.confidence * 100).toFixed(1)}%</strong><small>Probability within predicted tumor region</small></div>}
          {result.tumor_centroid !== null && <div><span>Tumor centroid</span><strong>{result.tumor_centroid.map((value) => Math.round(value)).join(', ')}</strong><small>x, y, slice coordinates</small></div>}
          <div><span>Slices analyzed</span><strong>{result.slice_count}</strong><small>HDF5 input slices</small></div>
        </section>

        <div className="report-visual-grid">
          {keySlice && <section className="report-visual-card"><h2>Key slice · {keySlice.slice_index}</h2><div className="report-slice-image"><img src={keySlice.images.T1} alt="T1 MRI slice" /><img src={keySlice.mask_overlay} alt="Segmentation mask overlay" /></div><p>T1 slice with returned segmentation overlay; {keySlice.tumor_pixels.toLocaleString()} predicted tumor pixels.</p></section>}
          <section className="report-visual-card"><h2>3D digital twin snapshot</h2>{sceneSnapshot ? <img className="report-scene-image" src={sceneSnapshot} alt="3D brain scene snapshot" /> : <div className="snapshot-placeholder">Open the workstation to capture the 3D view, then return to this report.</div>}<p>Illustration is based on the tumor coordinates returned by the model.</p></section>
        </div>

        <section className="report-disclaimer"><strong>Important</strong><p>This report presents automated segmentation estimates for research and education. It is not a diagnosis or a substitute for review by a qualified clinician. Verify all findings against the original images and clinical context.</p></section>
        <footer className="report-footer"><span>NeuroTwin-3D · Decision-support tool for research and education</span><span>{analyzedAt ? new Date(analyzedAt).toLocaleDateString() : ''}</span></footer>
      </article>
    </div>
  )
}
