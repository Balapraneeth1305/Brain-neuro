import { useEffect, useState } from 'react'
import { AlertCircle, ArrowLeft, Download, FileText, LoaderCircle } from 'lucide-react'
import { Link, useParams } from 'react-router-dom'
import {
  getApiErrorMessage,
  getVolumetricResults,
  type AnatomyResultsPayload,
  type TumorMetricsReport,
  type TumorResultsPayload,
  type VolumetricAnalysisResults,
} from '../api/client'

export function TwinReportPage() {
  const { analysisId = '' } = useParams<{ analysisId: string }>()
  return <TwinReport key={analysisId} analysisId={analysisId} />
}

function TwinReport({ analysisId }: { analysisId: string }) {
  const [results, setResults] = useState<VolumetricAnalysisResults | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let active = true
    getVolumetricResults(analysisId)
      .then((data) => {
        if (active) setResults(data)
      })
      .catch((err) => {
        if (active) setError(getApiErrorMessage(err))
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [analysisId])

  if (loading) {
    return (
      <div className="page-narrow twin-loading-state">
        <LoaderCircle size={26} className="spin" />
        <p>Loading patient report…</p>
      </div>
    )
  }

  if (error || !results) {
    return (
      <div className="page-narrow">
        <div className="error-banner" role="alert">
          <AlertCircle size={19} />
          <div><strong>Report unavailable</strong><p>{error || 'Analysis has not completed.'}</p></div>
          <Link className="button button-secondary" to={`/twin/analyses/${analysisId}`}>Back to analysis</Link>
        </div>
      </div>
    )
  }

  if (results.status !== 'completed') {
    return (
      <div className="page-narrow">
        <div className="short-scan-notice" role="status">
          <LoaderCircle size={18} className="spin" />
          <div>
            <strong>Analysis is still {results.status}</strong>
            <p style={{ margin: '4px 0 0' }}>The full report will be available once segmentation finishes.</p>
          </div>
          <Link className="button button-secondary" to={`/twin/analyses/${analysisId}`}>View status</Link>
        </div>
      </div>
    )
  }

  const tumor = (results.tumor_results ?? null) as TumorResultsPayload | null
  const anatomy = (results.anatomy_results ?? null) as AnatomyResultsPayload | null
  const ich = results.ich_results
  const metrics = (results.metrics_vs_ground_truth ?? null) as TumorMetricsReport | null
  const anatomyEntries = Object.entries(anatomy?.structures ?? {}).sort((a, b) => b[1].volume_mm3 - a[1].volume_mm3)

  return (
    <div className="report-page">
      <div className="report-toolbar no-print">
        <Link to={`/twin/analyses/${analysisId}`} className="text-link"><ArrowLeft size={17} /> Back to 3D workstation</Link>
        <button type="button" className="button button-primary" onClick={() => window.print()}><Download size={17} /> Print / Save PDF</button>
      </div>

      <article className="print-report">
        <header className="report-header">
          <div className="report-brand">
            <span className="brand-mark"><FileText size={22} /></span>
            <div><strong>NeuroTwin-3D</strong><small>Patient-specific 3D MRI segmentation report</small></div>
          </div>
          <div className="report-tag">RESEARCH ANALYSIS</div>
        </header>

        <div className="report-title">
          <div>
            <span className="eyebrow">VOLUMETRIC 3D REPORT</span>
            <h1>{results.patient_ref ? `Case ${results.patient_ref}` : '3D Brain Segmentation Report'}</h1>
            <p>Analysis ID: {results.analysis_id} · Completed {results.completed_at ? new Date(results.completed_at).toLocaleString() : '—'}</p>
          </div>
          <div className={`report-status ${tumor?.tumor_detected ? 'detected' : ''}`}>
            <span />
            {results.status.toUpperCase()}
          </div>
        </div>

        <section className="report-info-grid">
          <div><span>Task</span><strong>{results.task}</strong></div>
          <div><span>Dimensions</span><strong>{results.geometry.shape_xyz?.join(' × ') ?? '—'}</strong></div>
          <div><span>Voxel spacing</span><strong>{results.geometry.voxel_spacing_mm ? `${results.geometry.voxel_spacing_mm.map((v) => v.toFixed(2)).join(' × ')} mm` : '—'}</strong></div>
          <div><span>Orientation</span><strong>{results.geometry.axis_codes?.join('') ?? '—'}</strong></div>
        </section>

        <section className="report-info-grid">
          <div><span>Modalities used</span><strong>{results.modalities_provided.join(', ') || '—'}</strong></div>
          <div><span>Missing modalities</span><strong>{results.modalities_missing.join(', ') || 'None'}</strong></div>
          <div><span>Voxel volume</span><strong>{results.geometry.voxel_volume_mm3 ? `${results.geometry.voxel_volume_mm3.toFixed(4)} mm³` : '—'}</strong></div>
          <div><span>Model version(s)</span><strong>{Object.values(results.model_versions).join(', ') || '—'}</strong></div>
        </section>

        {ich && (
          <section className="report-section">
            <h2>CT haemorrhage measurements</h2>
            <p>Predicted volume {ich.volume_cm3.toFixed(3)} cm³ ({ich.volume_mm3.toFixed(1)} mm³)</p>
            <p>Segmented voxels {ich.voxel_count.toLocaleString()}</p>
          </section>
        )}

        {tumor && (
          <section className="report-section">
            <h2>Tumour volume measurements</h2>
            <p>
              Tumour subtype {tumor.tumor_subtype ?? 'not determined by this segmentation model'}. Regions below are
              predicted tissue compartments from imaging appearance only, not histological tumour diagnoses.
            </p>
            <p>
              Disjoint tissue components (NCR/NET, edema, enhancing) are mutually exclusive and sum to the whole-tumour volume.
              Hierarchical BraTS regions (WT, TC, ET) overlap: ET is contained in TC, and TC is contained in WT.
            </p>
            <table className="report-table">
              <thead><tr><th>Region</th><th>Volume (cm³)</th><th>Volume (mm³)</th></tr></thead>
              <tbody>
                {Object.entries(tumor.disjoint_volumes_cm3 ?? {}).map(([name, val]) => (
                  <tr key={name}>
                    <td>{name} (disjoint)</td>
                    <td>{val.toFixed(3)} cm³</td>
                    <td>{(tumor.disjoint_volumes_mm3?.[name] ?? 0).toFixed(1)} mm³</td>
                  </tr>
                ))}
                <tr className="total-row">
                  <td>Whole tumour (WT, hierarchical)</td>
                  <td>{tumor.total_volume_cm3.toFixed(3)} cm³</td>
                  <td>{(tumor.hierarchical_volumes_mm3?.WT ?? 0).toFixed(1)} mm³</td>
                </tr>
                <tr>
                  <td>Tumour core (TC, hierarchical)</td>
                  <td>{(tumor.hierarchical_volumes_cm3?.TC ?? 0).toFixed(3)} cm³</td>
                  <td>{(tumor.hierarchical_volumes_mm3?.TC ?? 0).toFixed(1)} mm³</td>
                </tr>
                <tr>
                  <td>Enhancing tumour (ET, hierarchical)</td>
                  <td>{(tumor.hierarchical_volumes_cm3?.ET ?? 0).toFixed(3)} cm³</td>
                  <td>{(tumor.hierarchical_volumes_mm3?.ET ?? 0).toFixed(1)} mm³</td>
                </tr>
              </tbody>
            </table>
            {tumor.centroid_world_mm && (
              <p className="muted-copy">Whole-tumour RAS centroid: {tumor.centroid_world_mm.map((v) => v.toFixed(2)).join(', ')} mm</p>
            )}
            {(tumor.postprocessing || tumor.preprocessing) && (
              <p className="muted-copy">
                Processing: {tumor.preprocessing?.normalization ? String(tumor.preprocessing.normalization) : 'standard preprocessing'}
                {tumor.preprocessing?.skull_stripping ? `; brain masking: ${String(tumor.preprocessing.skull_stripping)}` : ''}
                {tumor.postprocessing?.thresholds ? `; thresholds: ${JSON.stringify(tumor.postprocessing.thresholds)}` : ''}.
                Ground-truth metrics apply the same settings.
              </p>
            )}
          </section>
        )}

        {metrics && (
          <section className="report-section">
            <h2>Metrics vs supplied ground truth</h2>
            <table className="report-table">
              <thead><tr><th>Region</th><th>Dice</th><th>IoU</th><th>HD95 (mm)</th><th>Abs. vol. error (cm³)</th></tr></thead>
              <tbody>
                {Object.entries(metrics.regions).map(([region, m]) => (
                  <tr key={region}>
                    <td>{region}</td>
                    <td>{m ? m.dice.toFixed(4) : '—'}</td>
                    <td>{m ? m.iou.toFixed(4) : '—'}</td>
                    <td>{m && m.hd95_mm !== null ? m.hd95_mm.toFixed(2) : '—'}</td>
                    <td>{m && m.absolute_volume_error_cm3 !== null ? m.absolute_volume_error_cm3.toFixed(3) : '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        )}

        {anatomy && anatomyEntries.length > 0 && (
          <section className="report-section">
            <h2>Anatomical structure measurements ({anatomy.detected_structure_count} regions)</h2>
            <table className="report-table">
              <thead><tr><th>Structure (ID)</th><th>Volume (cm³)</th><th>Voxels</th><th>RAS centroid (mm)</th></tr></thead>
              <tbody>
                {anatomyEntries.map(([id, s]) => (
                  <tr key={id}>
                    <td>{s.name} ({id})</td>
                    <td>{(s.volume_mm3 / 1000).toFixed(3)}</td>
                    <td>{s.voxel_count.toLocaleString()}</td>
                    <td>{s.centroid_mm.map((v) => v.toFixed(1)).join(', ')}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        )}

        {results.warnings.length > 0 && (
          <section className="report-disclaimer">
            <strong>Warnings</strong>
            <p>{results.warnings.join(' ')}</p>
          </section>
        )}

        <section className="report-disclaimer">
          <strong>Important</strong>
          <p>{results.clinical_status}</p>
        </section>
      </article>
    </div>
  )
}
