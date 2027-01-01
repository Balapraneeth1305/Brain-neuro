import { useEffect, useState } from 'react'
import { AlertCircle, Clock3, ExternalLink, FilePlus2, FileText, Trash2 } from 'lucide-react'
import { Link } from 'react-router-dom'
import {
  deleteVolumetricAnalysis,
  getApiErrorMessage,
  getVolumetricHistory,
  type VolumetricAnalysisSummary,
  type VolumetricStatus,
  type VolumetricTask,
} from '../api/client'

const PAGE_SIZE = 20

export function TwinHistoryPage() {
  const [items, setItems] = useState<VolumetricAnalysisSummary[]>([])
  const [total, setTotal] = useState(0)
  const [page, setPage] = useState(1)
  const [taskFilter, setTaskFilter] = useState<VolumetricTask | ''>('')
  const [statusFilter, setStatusFilter] = useState<VolumetricStatus | ''>('')
  const [deletingId, setDeletingId] = useState<string | null>(null)
  const [error, setError] = useState('')
  const [reloadKey, setReloadKey] = useState(0)
  const requestKey = JSON.stringify([page, taskFilter, statusFilter, reloadKey])
  const [completedRequest, setCompletedRequest] = useState<string | null>(null)
  const loading = completedRequest !== requestKey

  useEffect(() => {
    let active = true
    getVolumetricHistory(
      page,
      PAGE_SIZE,
      taskFilter || undefined,
      statusFilter || undefined,
    )
      .then((res) => {
        if (!active) return
        setError('')
        setItems((prev) => (page === 1 ? res.items : [...prev, ...res.items]))
        setTotal(res.total)
      })
      .catch((err) => {
        if (active) setError(getApiErrorMessage(err))
      })
      .finally(() => {
        if (active) setCompletedRequest(requestKey)
      })
    return () => {
      active = false
    }
  }, [page, taskFilter, statusFilter, requestKey])

  async function handleDelete(item: VolumetricAnalysisSummary) {
    if (!window.confirm('Delete this 3D analysis and its generated mask artifacts?')) return
    setDeletingId(item.analysis_id)
    setError('')
    try {
      await deleteVolumetricAnalysis(item.analysis_id)
      setPage(1)
      setReloadKey((k) => k + 1)
    } catch (err) {
      setError(getApiErrorMessage(err))
    } finally {
      setDeletingId(null)
    }
  }

  return (
    <div className="history-page page-narrow">
      <div className="dashboard-heading">
        <div>
          <span className="eyebrow">3D DIGITAL TWIN · HISTORY</span>
          <h1>Volumetric analysis history</h1>
          <p>De-identified 3D NIfTI segmentation jobs saved by this API key.</p>
        </div>
        <Link className="button button-primary" to="/twin/upload"><FilePlus2 size={16} /> New 3D scan</Link>
      </div>

      <div className="twin-history-filters">
        <select
          aria-label="Filter by task"
          value={taskFilter}
          onChange={(e) => { setPage(1); setTaskFilter(e.target.value as VolumetricTask | '') }}
        >
          <option value="">All tasks</option>
          <option value="tumor">Tumour</option>
          <option value="anatomy">Anatomy</option>
          <option value="both">Both</option>
          <option value="ich">CT haemorrhage</option>
        </select>
        <select
          aria-label="Filter by status"
          value={statusFilter}
          onChange={(e) => { setPage(1); setStatusFilter(e.target.value as VolumetricStatus | '') }}
        >
          <option value="">All statuses</option>
          <option value="completed">Completed</option>
          <option value="processing">Processing</option>
          <option value="queued">Queued</option>
          <option value="uploaded">Uploaded</option>
          <option value="failed">Failed</option>
        </select>
        <span className="muted-copy">{total} total</span>
      </div>

      {error && !loading && (
        <div className="error-banner" role="alert">
          <AlertCircle size={19} />
          <div><strong>Could not load history</strong><p>{error}</p></div>
          <button type="button" className="button button-secondary" onClick={() => setReloadKey((k) => k + 1)}>Retry</button>
        </div>
      )}

      {!loading && !error && items.length === 0 && (
        <div className="history-empty">
          <Clock3 size={28} />
          <strong>No 3D analyses found</strong>
          <p>Upload a NIfTI MRI volume to generate your first patient-specific Digital Twin.</p>
        </div>
      )}

      <div className="history-list">
        {items.map((item) => (
          <article key={item.analysis_id} className="history-item">
            <div className="history-item-main">
              <div className="history-date">
                <strong>{item.patient_ref || item.analysis_id.slice(0, 8)}</strong>
                <small>
                  {item.created_at ? new Date(item.created_at).toLocaleString() : '—'} · {item.task} · {item.modalities_provided.join(', ')}
                </small>
              </div>
              <div className="history-metric">
                <span>Tumour (WT)</span>
                <strong>{item.tumor_volume_cm3 !== null ? `${item.tumor_volume_cm3.toFixed(3)} cm³` : '—'}</strong>
              </div>
              <div className="history-metric">
                <span>Anatomy</span>
                <strong>{item.detected_structure_count !== null ? `${item.detected_structure_count} regions` : '—'}</strong>
              </div>
              <span className={`history-outcome ${item.status === 'completed' ? 'detected' : ''}`}>
                {item.status}
              </span>
            </div>
            <div className="history-item-actions">
              <Link className="button button-secondary" to={`/twin/analyses/${item.analysis_id}`}>
                <ExternalLink size={15} /> Open
              </Link>
              {item.status === 'completed' && (
                <Link className="button button-secondary" to={`/twin/analyses/${item.analysis_id}/report`}>
                  <FileText size={15} /> Report
                </Link>
              )}
              <button
                type="button"
                className="icon-button delete-analysis-button"
                aria-label={`Delete analysis ${item.analysis_id}`}
                disabled={deletingId === item.analysis_id}
                onClick={() => void handleDelete(item)}
              >
                <Trash2 size={17} />
              </button>
            </div>
          </article>
        ))}
      </div>

      {loading && <p className="history-loading">Loading volumetric history…</p>}
      {!loading && items.length < total && (
        <button type="button" className="button button-secondary load-history-button" onClick={() => setPage((p) => p + 1)}>
          Load more
        </button>
      )}
    </div>
  )
}
