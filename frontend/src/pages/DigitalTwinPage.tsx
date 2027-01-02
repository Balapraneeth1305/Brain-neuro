import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  AlertCircle,
  CheckCircle2,
  Download,
  FilePlus2,
  FileText,
  Layers3,
  LoaderCircle,
  RefreshCw,
  Rotate3D,
} from 'lucide-react'
import { Link, useParams } from 'react-router-dom'
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import {
  downloadArtifactBlob,
  getApiErrorMessage,
  getVolumetricAnalysis,
  getVolumetricResults,
  runVolumetricAnalysis,
  type AnatomyResultsPayload,
  type TumorMetricsReport,
  type TumorResultsPayload,
  type VolumetricAnalysisResults,
  type VolumetricAnalysisSummary,
  type VolumetricTask,
} from '../api/client'
import { NiftiSliceViewer } from '../components/NiftiSliceViewer'
import { PatientBrainViewer3D } from '../components/PatientBrainViewer3D'

const STEPS: { key: string; label: string }[] = [
  { key: 'uploaded', label: 'Uploaded & validated' },
  { key: 'queued', label: 'Queued' },
  { key: 'processing', label: 'Running 3D inference' },
  { key: 'completed', label: 'Completed' },
]

const REGION_BAR_COLORS: Record<string, string> = {
  'Necrotic core': '#1e90ff',
  Edema: '#f5b700',
  Enhancing: '#e11d48',
}

export function DigitalTwinPage() {
  const { analysisId = '' } = useParams<{ analysisId: string }>()
  return <DigitalTwin key={analysisId} analysisId={analysisId} />
}

function DigitalTwin({ analysisId }: { analysisId: string }) {
  const [summary, setSummary] = useState<VolumetricAnalysisSummary | null>(null)
  const [results, setResults] = useState<VolumetricAnalysisResults | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [downloading, setDownloading] = useState<string | null>(null)
  const [restarting, setRestarting] = useState(false)
  const [structQuery, setStructQuery] = useState('')

  const fetchStatus = useCallback(async () => {
    if (!analysisId) return
    try {
      const data = await getVolumetricAnalysis(analysisId)
      setSummary(data)
      setError(null)
      if (data.status === 'completed') {
        const full = await getVolumetricResults(analysisId)
        setResults(full)
      }
    } catch (err) {
      setError(getApiErrorMessage(err))
    } finally {
      setLoading(false)
    }
  }, [analysisId])

  useEffect(() => {
    void fetchStatus()
  }, [fetchStatus])

  // Poll while queued or processing; stop automatically on terminal states.
  useEffect(() => {
    if (!summary || (summary.status !== 'queued' && summary.status !== 'processing')) return
    const timer = window.setInterval(() => {
      void fetchStatus()
    }, 2500)
    return () => window.clearInterval(timer)
  }, [summary, fetchStatus])

  const tumorResults = (results?.tumor_results ?? null) as TumorResultsPayload | null
  const anatomyResults = (results?.anatomy_results ?? null) as AnatomyResultsPayload | null
  const ichResults = results?.ich_results
  const metrics = (results?.metrics_vs_ground_truth ?? null) as TumorMetricsReport | null

  const tumorChartData = useMemo(() => {
    if (!tumorResults?.disjoint_volumes_cm3) return []
    return Object.entries(tumorResults.disjoint_volumes_cm3).map(([region, volume]) => ({
      region,
      volume: Number(volume),
      color: REGION_BAR_COLORS[region] ?? '#1e4fa3',
    }))
  }, [tumorResults])

  const anatomyRows = useMemo(() => {
    const structs = anatomyResults?.structures ?? {}
    const q = structQuery.trim().toLowerCase()
    return Object.entries(structs)
      .filter(([id, item]) => !q || item.name.toLowerCase().includes(q) || id.includes(q))
      .sort((a, b) => b[1].volume_mm3 - a[1].volume_mm3)
  }, [anatomyResults, structQuery])

  async function handleDownload(artifactKey: string, url: string) {
    setDownloading(artifactKey)
    setError(null)
    try {
      const blob = await downloadArtifactBlob(url)
      const objectUrl = URL.createObjectURL(blob)
      const link = document.createElement('a')
      link.href = objectUrl
      link.download = url.split('/').pop() || `${artifactKey}.bin`
      document.body.appendChild(link)
      link.click()
      link.remove()
      URL.revokeObjectURL(objectUrl)
    } catch (err) {
      setError(getApiErrorMessage(err))
    } finally {
      setDownloading(null)
    }
  }

  async function handleStart(task: VolumetricTask) {
    if (!analysisId) return
    setRestarting(true)
    setError(null)
    try {
      await runVolumetricAnalysis(analysisId, task)
      await fetchStatus()
    } catch (err) {
      setError(getApiErrorMessage(err))
    } finally {
      setRestarting(false)
    }
  }

  if (loading && !summary) {
    return (
      <div className="page-narrow twin-loading-state">
        <LoaderCircle size={28} className="spin" />
        <p>Loading volumetric analysis…</p>
      </div>
    )
  }

  if (error && !summary) {
    return (
      <div className="page-narrow">
        <div className="error-banner" role="alert">
          <AlertCircle size={20} />
          <div><strong>Could not load analysis</strong><p>{error}</p></div>
          <button type="button" className="button button-secondary" onClick={() => void fetchStatus()}>
            <RefreshCw size={15} /> Retry
          </button>
        </div>
      </div>
    )
  }

  if (!summary) return null

  const activeStepIndex = summary.status === 'failed'
    ? 2
    : Math.max(0, STEPS.findIndex((s) => s.key === summary.status))

  return (
    <div className="dashboard-page twin-workstation-page">
      <div className="dashboard-heading">
        <div>
          <span className="eyebrow">PATIENT-SPECIFIC 3D DIGITAL TWIN</span>
          <h1>{summary.patient_ref ? `Case ${summary.patient_ref}` : 'Volumetric Analysis'}</h1>
          <p>
            Task: <strong>{summary.task}</strong> · Modalities: {summary.modalities_provided.join(', ') || '—'}
            {summary.modalities_missing.length > 0 && ` (missing: ${summary.modalities_missing.join(', ')})`}
          </p>
        </div>
        <div className="dashboard-actions">
          <Link className="button button-secondary" to="/twin/upload"><FilePlus2 size={16} /> New 3D upload</Link>
          {summary.status === 'completed' && (
            <Link className="button button-primary" to={`/twin/analyses/${summary.analysis_id}/report`}>
              <FileText size={16} /> View report
            </Link>
          )}
        </div>
      </div>

      {/* Status stepper */}
      <div className="twin-status-card" role="status">
        <div className="twin-stepper">
          {STEPS.map((step, index) => {
            const done = summary.status === 'completed' || index < activeStepIndex
            const current = summary.status !== 'completed' && summary.status !== 'failed' && index === activeStepIndex
            const failed = summary.status === 'failed' && index === activeStepIndex
            return (
              <div
                key={step.key}
                className={`twin-step ${done ? 'done' : ''} ${current ? 'current' : ''} ${failed ? 'failed' : ''}`}
              >
                <span className="twin-step-dot">
                  {done ? <CheckCircle2 size={14} /> : current ? <LoaderCircle size={14} className="spin" /> : failed ? <AlertCircle size={14} /> : index + 1}
                </span>
                <span>{failed ? 'Failed' : step.label}</span>
              </div>
            )
          })}
        </div>

        {summary.status === 'uploaded' && (
          <div className="twin-status-actions">
            <p>Scans are validated and ready. Start segmentation:</p>
            <button type="button" className="button button-primary" disabled={restarting} onClick={() => void handleStart(summary.task)}>
              Run {summary.task} segmentation
            </button>
          </div>
        )}

        {summary.status === 'failed' && (
          <div className="error-banner" role="alert">
            <AlertCircle size={19} />
            <div><strong>Segmentation failed</strong><p>{summary.error_message || 'An unexpected error occurred on the backend.'}</p></div>
            <Link className="button button-secondary" to="/twin/upload">Upload again</Link>
          </div>
        )}
      </div>

      {error && (
        <div className="error-banner" role="alert">
          <AlertCircle size={19} />
          <div><strong>Request warning</strong><p>{error}</p></div>
        </div>
      )}

      {summary.warnings.length > 0 && (
        <div className="short-scan-notice" role="status">
          <AlertCircle size={17} /> {summary.warnings.join(' ')}
        </div>
      )}

      {(summary.status === 'queued' || summary.status === 'processing') && (
        <div className="twin-loading-state" role="status">
          <LoaderCircle size={24} className="spin" />
          <div>
            <strong>{summary.status === 'queued' ? 'Waiting for 3D inference' : 'Generating patient-specific reconstruction'}</strong>
            <p>{summary.status === 'queued'
              ? 'The analysis is durable in the backend queue. Results appear automatically when processing completes.'
              : 'The current scan is being segmented and source-space meshes are being generated.'}</p>
          </div>
        </div>
      )}

      {/* Summary metrics strip */}
      <div className="workstation-summary">
        <div>
          <span className="summary-icon"><Layers3 size={17} /></span>
          <span>
            <strong>{summary.geometry.shape_xyz ? summary.geometry.shape_xyz.join(' × ') : '—'}</strong>
            <small>voxel dimensions</small>
          </span>
        </div>
        <div>
          <span className="summary-icon"><Rotate3D size={17} /></span>
          <span>
            <strong>{summary.geometry.voxel_spacing_mm ? `${summary.geometry.voxel_spacing_mm.map((v) => v.toFixed(2)).join(' × ')} mm` : '—'}</strong>
            <small>spacing · {summary.geometry.axis_codes?.join('') ?? '—'}</small>
          </span>
        </div>
        {tumorResults && (
          <div>
            <span className={`summary-status ${tumorResults.tumor_detected ? 'is-detected' : ''}`} />
            <span>
              <strong>{tumorResults.total_volume_cm3.toFixed(3)} cm³</strong>
              <small>whole tumour (WT)</small>
            </span>
          </div>
        )}
        {anatomyResults && (
          <div>
            <span className="summary-icon"><CheckCircle2 size={17} /></span>
            <span>
              <strong>{anatomyResults.detected_structure_count}</strong>
              <small>anatomical structures</small>
            </span>
          </div>
        )}
      </div>

      {summary.status === 'completed' && results && (
        <>
        {ichResults && <p>CT haemorrhage volume <strong>{ichResults.volume_cm3.toFixed(3)} cm³</strong></p>}
        {!tumorResults && !anatomyResults && !ichResults && (
            <div className="twin-loading-state" role="status">
              <AlertCircle size={22} />
              <div>
                <strong>No segmentation results were generated</strong>
                <p>The current analysis completed, but it contains neither tumour nor anatomy results. No patient mesh is available.</p>
              </div>
            </div>
          )}
          {/* Interactive patient-specific 3D viewer */}
        {(tumorResults || anatomyResults || ichResults) && (
            <section className="workstation-panel twin-3d-section">
              <div className="workstation-panel-heading">
                <div>
                  <span className="panel-step">01</span>
                  <div>
                    <h2>Patient-Specific 3D Reconstruction</h2>
                    <p>Extracted from this analysis’s uploaded-scan masks in RAS millimeters · drag to rotate, scroll to zoom, right-drag to pan</p>
                  </div>
                </div>
              </div>
              <PatientBrainViewer3D analysisId={summary.analysis_id} />
            </section>
          )}
          {tumorResults && (
            <p className="muted-copy">
              Tumour subtype {tumorResults.tumor_subtype ?? 'not determined by this segmentation model'}.
              Coloured regions show predicted tissue compartments from imaging appearance only; they are not
              histological tumour diagnoses and require expert review.
            </p>
          )}

          {/* Orthogonal MRI / mask slice viewer */}
          {summary.task !== 'ich' && <section className="workstation-panel twin-slice-section">
            <div className="workstation-panel-heading">
              <div>
                <span className="panel-step">02</span>
                <div>
                  <h2>Orthogonal MRI &amp; Mask Slices</h2>
                  <p>Axial, coronal, and sagittal views preserving voxel aspect ratios</p>
                </div>
              </div>
            </div>
            <NiftiSliceViewer
              analysisId={summary.analysis_id}
              tumorMaskUrl={results.artifacts.tumor_mask}
              anatomyMaskUrl={results.artifacts.anatomy_mask}
            />
          </section>}

          {/* Measurements grid */}
          <div className="twin-measurements-grid">
            {tumorResults && (
              <section className="workstation-panel">
                <div className="workstation-panel-heading">
                  <div><span className="panel-step">03</span><div><h2>Tumour Volume Measurements</h2><p>Exact physical volumes from affine voxel spacing</p></div></div>
                </div>
                {tumorResults.hierarchical_volumes_cm3 && (
                  <>
                    <p className="muted-copy">
                      Hierarchical BraTS regions (overlapping): WT contains TC, and TC contains ET. ET is included in both TC and WT.
                    </p>
                    <div className="twin-kpi-row">
                      {(['WT', 'TC', 'ET'] as const).map((key) => (
                        <div key={key} className="twin-kpi-box">
                          <span>{key === 'WT' ? 'Whole Tumour (WT)' : key === 'TC' ? 'Tumour Core (TC)' : 'Enhancing (ET)'}</span>
                          <strong>{(tumorResults.hierarchical_volumes_cm3?.[key] ?? 0).toFixed(3)} cm³</strong>
                          <small>{(tumorResults.hierarchical_volumes_mm3?.[key] ?? 0).toFixed(1)} mm³</small>
                        </div>
                      ))}
                    </div>
                  </>
                )}
                {tumorChartData.length > 0 && (
                  <div style={{ width: '100%', height: '210px', marginTop: '14px' }}>
                    <p className="muted-copy">Disjoint tissue components (mutually exclusive voxels; total equals WT):</p>
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={tumorChartData} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
                        <CartesianGrid stroke="#e8eef6" vertical={false} />
                        <XAxis dataKey="region" tick={{ fill: '#475569', fontSize: 12 }} axisLine={false} tickLine={false} />
                        <YAxis width={55} tick={{ fill: '#64748b', fontSize: 11 }} axisLine={false} tickLine={false} />
                        <Tooltip formatter={(value) => [`${Number(value).toFixed(3)} cm³`, 'Volume']} />
                        <Bar dataKey="volume" radius={[6, 6, 0, 0]} maxBarSize={64}>
                          {tumorChartData.map((entry) => (
                            <Cell key={entry.region} fill={entry.color} />
                          ))}
                        </Bar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                )}
                {(tumorResults.threshold !== undefined || tumorResults.postprocessing) && (
                  <p className="muted-copy">
                    Inference settings: thresholds{' '}
                    {tumorResults.postprocessing?.thresholds
                      ? Object.entries(tumorResults.postprocessing.thresholds as Record<string, number>)
                          .map(([region, value]) => `${region} ≥ ${Number(value).toFixed(2)}`)
                          .join(', ')
                      : tumorResults.threshold !== undefined
                        ? Number(tumorResults.threshold).toFixed(2)
                        : 'n/a'}
                    {tumorResults.preprocessing?.skull_stripping
                      ? ` · brain masking: ${String(tumorResults.preprocessing.skull_stripping)}`
                      : ''}
                    . Ground-truth metrics below include the same post-processing.
                  </p>
                )}
                {metrics && (
                  <div className="twin-subtable-wrap">
                    <h3>Validation vs ground truth</h3>
                    <table className="report-table">
                      <thead><tr><th>Region</th><th>Dice</th><th>IoU</th><th>HD95 (mm)</th><th>Vol. err (cm³)</th></tr></thead>
                      <tbody>
                        {Object.entries(metrics.regions).map(([name, m]) => (
                          <tr key={name}>
                            <td>{name}</td>
                            <td>{m ? m.dice.toFixed(4) : '—'}</td>
                            <td>{m ? m.iou.toFixed(4) : '—'}</td>
                            <td>{m && m.hd95_mm !== null ? m.hd95_mm.toFixed(2) : '—'}</td>
                            <td>{m && m.absolute_volume_error_cm3 !== null ? m.absolute_volume_error_cm3.toFixed(3) : '—'}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </section>
            )}

            {anatomyResults && (
              <section className="workstation-panel">
                <div className="workstation-panel-heading">
                  <div>
                    <span className="panel-step">{tumorResults ? '04' : '03'}</span>
                    <div>
                      <h2>Anatomical Region Measurements</h2>
                      <p>Total segmented: {(anatomyResults.total_segmented_volume_cm3 ?? 0).toFixed(3)} cm³</p>
                    </div>
                  </div>
                </div>
                <input
                  type="text"
                  className="twin-search-input"
                  placeholder="Filter anatomical region…"
                  value={structQuery}
                  onChange={(e) => setStructQuery(e.target.value)}
                />
                <div className="twin-scroll-table">
                  <table className="report-table">
                    <thead><tr><th>Structure</th><th>Volume (cm³)</th><th>Voxels</th><th>RAS Centroid (mm)</th></tr></thead>
                    <tbody>
                      {anatomyRows.map(([id, item]) => (
                        <tr key={id}>
                          <td>{item.name} <small className="muted-copy">({id})</small></td>
                          <td>{(item.volume_mm3 / 1000).toFixed(3)}</td>
                          <td>{item.voxel_count.toLocaleString()}</td>
                          <td>{item.centroid_mm.map((v) => v.toFixed(1)).join(', ')}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            )}
          </div>

          {/* Artifacts download bar */}
          <section className="workstation-panel twin-artifacts-panel">
            <strong>Download generated masks &amp; scene assets</strong>
            <div className="twin-artifacts-list">
              {Object.entries(results.artifacts)
                .filter(([key]) => !key.startsWith('mesh_'))
                .map(([key, url]) => (
                  <button
                    key={key}
                    type="button"
                    className="button button-secondary"
                    disabled={downloading === key}
                    onClick={() => void handleDownload(key, url)}
                  >
                    <Download size={15} /> {key.replace(/_/g, ' ')}
                  </button>
                ))}
            </div>
          </section>

          <p className="dashboard-disclaimer">{results.clinical_status}</p>
        </>
      )}
    </div>
  )
}
