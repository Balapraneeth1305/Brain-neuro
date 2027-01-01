import { useEffect, useMemo, useState } from 'react'
import { AlertCircle, BarChart3, Clock3, Trash2 } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { deleteAnalysis, getAnalyses, getApiErrorMessage } from '../api/client'
import type { AnalysisSummary } from '../api/client'

const PAGE_SIZE = 25

export function HistoryPage() {
  const [analyses, setAnalyses] = useState<AnalysisSummary[]>([])
  const [total, setTotal] = useState(0)
  const [page, setPage] = useState(1)
  const [reloadKey, setReloadKey] = useState(0)
  const [loading, setLoading] = useState(true)
  const [deletingId, setDeletingId] = useState<string | null>(null)
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [error, setError] = useState('')

  useEffect(() => {
    let active = true
    getAnalyses(page, PAGE_SIZE)
      .then((response) => {
        if (!active) return
        setAnalyses((current) => page === 1 ? response.items : [...current, ...response.items])
        setTotal(response.total)
      })
      .catch((requestError: unknown) => {
        if (active) setError(getApiErrorMessage(requestError))
      })
      .finally(() => {
        if (active) setLoading(false)
      })
    return () => {
      active = false
    }
  }, [page, reloadKey])

  const selectedIndex = analyses.findIndex((analysis) => analysis.id === selectedId)
  const selected = selectedIndex >= 0 ? analyses[selectedIndex] : null
  const previous = selectedIndex >= 0 ? analyses[selectedIndex + 1] ?? null : null
  const comparison = useMemo(() => {
    if (!selected || !previous ||
      !selected.physical_measurements_available ||
      !previous.physical_measurements_available ||
      selected.volume_cm3 === null ||
      previous.volume_cm3 === null) return []
    return [
      { scan: 'Previous scan', volume: previous.volume_cm3 },
      { scan: 'Selected scan', volume: selected.volume_cm3 },
    ]
  }, [previous, selected])

  function retryHistory() {
    setLoading(true)
    setError('')
    setAnalyses([])
    setTotal(0)
    setSelectedId(null)
    setPage(1)
    setReloadKey((key) => key + 1)
  }

  async function removeAnalysis(analysis: AnalysisSummary) {
    if (!window.confirm('Delete this saved analysis? This cannot be undone.')) return
    setDeletingId(analysis.id)
    setError('')
    try {
      await deleteAnalysis(analysis.id)
      setTotal((current) => Math.max(0, current - 1))
      setLoading(true)
      setAnalyses([])
      setSelectedId(null)
      setPage(1)
      setReloadKey((key) => key + 1)
    } catch (requestError) {
      setError(getApiErrorMessage(requestError))
    } finally {
      setDeletingId(null)
    }
  }

  return (
    <div className="history-page page-narrow">
      <div className="page-heading">
        <span className="eyebrow">SAVED RESULTS</span>
        <h1>Analysis history</h1>
        <p>Review de-identified measurements saved by this API key. Image data is not stored in history.</p>
      </div>

      {error && (
        <div className="error-banner" role="alert">
          <AlertCircle size={19} />
          <div><strong>History request failed</strong><p>{error}</p></div>
          <button type="button" className="button button-secondary" onClick={retryHistory}>Retry</button>
        </div>
      )}

      {selected && previous &&
        selected.physical_measurements_available &&
        previous.physical_measurements_available &&
        selected.volume_cm3 !== null &&
        previous.volume_cm3 !== null && (
        <section className="history-compare result-card" aria-label="Volume comparison with previous scan">
          <div className="panel-title-row">
            <div><span className="eyebrow">LONGITUDINAL VIEW</span><h2><BarChart3 size={19} /> Volume comparison</h2></div>
            <button type="button" className="icon-button" aria-label="Close comparison" onClick={() => setSelectedId(null)}>×</button>
          </div>
          <div className="comparison-meta">
            <span>Previous: {new Date(previous.created_at).toLocaleDateString()}</span>
            <span>Selected: {new Date(selected.created_at).toLocaleDateString()}</span>
            <strong className={selected.volume_cm3 >= previous.volume_cm3 ? 'volume-increase' : 'volume-decrease'}>
              {selected.volume_cm3 - previous.volume_cm3 >= 0 ? '+' : ''}
              {(selected.volume_cm3 - previous.volume_cm3).toFixed(3)} cm³
            </strong>
          </div>
          <div className="history-chart">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={comparison} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
                <CartesianGrid stroke="#e8eef6" vertical={false} />
                <XAxis dataKey="scan" tick={{ fill: '#64748b', fontSize: 12 }} axisLine={false} tickLine={false} />
                <YAxis width={55} tick={{ fill: '#64748b', fontSize: 11 }} axisLine={false} tickLine={false} />
                <Tooltip formatter={(value) => [`${Number(value).toFixed(3)} cm³`, 'Total volume']} />
                <Bar dataKey="volume" name="Total volume" fill="#1e4fa3" radius={[5, 5, 0, 0]} maxBarSize={72} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <p className="muted-copy">Volume change is a measurement comparison, not a clinical interpretation.</p>
        </section>
      )}

      <div className="history-list-heading">
        <div><Clock3 size={19} /><h2>Past analyses</h2></div>
        <span>{total} saved</span>
      </div>

      {analyses.length === 0 && !loading && !error && (
        <div className="history-empty"><Clock3 size={28} /><strong>No saved analyses yet</strong><p>Completed predictions will appear here.</p></div>
      )}
      {analyses.length === 0 && !loading && error && (
        <div className="history-empty"><Clock3 size={28} /><strong>History unavailable while offline</strong><p>Start the FastAPI backend and connect an API key to view saved analyses.</p></div>
      )}

      <div className="history-list">
        {analyses.map((analysis, index) => {
          const canCompare = index < analyses.length - 1
          const canLoadOlder = index === analyses.length - 1 && analyses.length < total
          const isSelected = selectedId === analysis.id
          return (
            <article className={`history-item ${isSelected ? 'selected' : ''}`} key={analysis.id}>
              <div className="history-item-main">
                <div className="history-date">
                  <strong>{new Date(analysis.created_at).toLocaleString()}</strong>
                  <small>{analysis.slice_count} slices · Model {analysis.model_version}</small>
                </div>
                <div className="history-metric">
                  <span>{analysis.physical_measurements_available ? 'Total volume' : 'Segmented pixels'}</span>
                  <strong>{analysis.physical_measurements_available
                    ? `${analysis.volume_cm3?.toFixed(3) ?? 'Unavailable'}${analysis.volume_cm3 !== null ? ' cm³' : ''}`
                    : `${analysis.tumor_pixel_count?.toLocaleString() ?? 'Unavailable'} pixels`}</strong>
                </div>
                <div className="history-metric">
                  <span>Confidence</span><strong>{analysis.confidence === null ? '—' : `${(analysis.confidence * 100).toFixed(1)}%`}</strong>
                </div>
                <span className={`history-outcome ${analysis.tumor_detected ? 'detected' : ''}`}>
                  {analysis.tumor_detected ? 'Regions segmented' : 'No regions'}
                </span>
              </div>
              <div className="history-item-actions">
                <button
                  type="button"
                  className="button button-secondary history-compare-button"
                  disabled={loading || (!canCompare && !canLoadOlder)}
                  onClick={() => {
                    if (canCompare) setSelectedId(isSelected ? null : analysis.id)
                    else if (canLoadOlder) {
                      setLoading(true)
                      setError('')
                      setPage((current) => current + 1)
                    }
                  }}
                  title={canLoadOlder ? 'Load older scans to compare' : undefined}
                >
                  {canCompare ? 'Compare with previous scan' : canLoadOlder ? 'Load older scans to compare' : 'No previous scan'}
                </button>
                <button
                  type="button"
                  className="icon-button delete-analysis-button"
                  aria-label={`Delete analysis from ${new Date(analysis.created_at).toLocaleString()}`}
                  disabled={deletingId === analysis.id}
                  onClick={() => void removeAnalysis(analysis)}
                >
                  <Trash2 size={17} />
                </button>
              </div>
            </article>
          )
        })}
      </div>

      {loading && <p className="history-loading">Loading saved analyses…</p>}
      {!loading && analyses.length < total && (
        <button type="button" className="button button-secondary load-history-button" onClick={() => {
          setLoading(true)
          setError('')
          setPage((current) => current + 1)
        }}>
          Load older analyses
        </button>
      )}
    </div>
  )
}
