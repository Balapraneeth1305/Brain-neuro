import { Cell, Pie, PieChart, PolarAngleAxis, RadialBar, RadialBarChart, ResponsiveContainer, Tooltip } from 'recharts'
import { Activity, CircleHelp, Info } from 'lucide-react'
import type { PredictionResponse, PredictionSlice } from '../api/client'

const regionPalette: Record<string, string> = {
  'Necrotic core': '#1e90ff',
  Edema: '#f0b429',
  Enhancing: '#c81e3a',
}

export function ConfidenceRing({ value }: { value: number }) {
  return (
    <div className="confidence-chart" role="img" aria-label={`Mean segmentation confidence ${(value * 100).toFixed(1)} percent`}>
      <ResponsiveContainer width="100%" height="100%">
        <RadialBarChart data={[{ value: Math.max(0, Math.min(1, value)) * 100 }]} startAngle={90} endAngle={-270} innerRadius="76%" outerRadius="100%">
          <PolarAngleAxis type="number" domain={[0, 100]} tick={false} />
          <RadialBar dataKey="value" cornerRadius={12} fill="#1e4fa3" background={{ fill: '#eaf0f8' }} />
        </RadialBarChart>
      </ResponsiveContainer>
      <div className="ring-value">{(value * 100).toFixed(1)}<small>%</small></div>
    </div>
  )
}

export function VolumeDonut({ breakdown }: { breakdown: Record<string, number> }) {
  const data = Object.entries(breakdown).map(([name, value]) => ({ name, value: Math.max(0, value) }))
  const hasVolume = data.some((entry) => entry.value > 0)
  return (
    <div className="volume-donut">
      <ResponsiveContainer width="100%" height="100%">
        <PieChart>
          <Pie data={hasVolume ? data : [{ name: 'No volume', value: 1 }]} dataKey="value" nameKey="name" innerRadius="66%" outerRadius="92%" paddingAngle={3} stroke="none">
            {(hasVolume ? data : [{ name: 'No volume', value: 1 }]).map((entry) => <Cell key={entry.name} fill={hasVolume ? regionPalette[entry.name] || '#94a3b8' : '#e5ebf3'} />)}
          </Pie>
          <Tooltip formatter={(value) => [`${Number(value).toFixed(3)} cm³`, 'Volume']} />
        </PieChart>
      </ResponsiveContainer>
      <div className="donut-center"><strong>Volume</strong><small>by region</small></div>
    </div>
  )
}

export function ExplainabilityCard({ slice }: { slice?: PredictionSlice }) {
  return (
    <section className="result-card explain-card">
      <div className="panel-title-row"><div><span className="eyebrow">MODEL ATTENTION</span><h3>Explainability</h3></div><span className="help-tip" title="This heatmap visualizes the model's segmentation probabilities. It is not a clinical explanation."><CircleHelp size={17} /></span></div>
      {slice ? <img className="explain-image" src={slice.heatmap} alt={`Model probability heatmap for slice ${slice.slice_index}`} /> : <div className="explain-image explain-empty" />}
      <p>Brighter red areas are where the model is most sure there is tumor.</p>
      {slice && <small>Current slice {slice.slice_index} · {slice.tumor_pixels.toLocaleString()} segmented pixels</small>}
    </section>
  )
}

function Term({ children, definition }: { children: string; definition: string }) {
  return <span className="term" title={definition} tabIndex={0}>{children}<Info size={12} /></span>
}

export function ResultsPanel({ result, currentSlice }: { result: PredictionResponse; currentSlice?: PredictionSlice }) {
  const physicalAvailable = result.physical_measurements_available
  const regionEntries = result.regions.map((region) => [
    region,
    physicalAvailable
      ? result.volume_breakdown_cm3?.[region]
      : result.tumor_pixel_breakdown?.[region],
  ] as const)
  return (
    <div className="results-panel">
      {result.confidence !== null && (
        <section className="result-card confidence-card">
          <div className="panel-title-row"><div><span className="eyebrow">SEGMENTATION SCORE</span><h3><Term definition="Mean model probability within predicted tumor pixels. This is not a tumor-type classification score.">Confidence</Term></h3></div><Activity size={18} className="title-icon" /></div>
          <div className="confidence-layout">
            <ConfidenceRing value={result.confidence} />
            <p>Mean probability within the predicted tumor region.</p>
          </div>
        </section>
      )}

      <section className="result-card volume-card">
        <div className="panel-title-row"><div><span className="eyebrow">ESTIMATED SEGMENTATION</span><h3>{physicalAvailable ? 'Total volume' : 'Segmented pixels'}</h3></div></div>
        {physicalAvailable ? (
          <>
            <div className="volume-total">{result.volume_cm3?.toFixed(3) ?? 'Unavailable'} <small>{result.volume_cm3 !== null ? 'cm³' : ''}</small></div>
            <VolumeDonut breakdown={result.volume_breakdown_cm3 ?? {}} />
          </>
        ) : (
          <>
            <div className="volume-total">{result.tumor_pixel_count.toLocaleString()} <small>pixels</small></div>
            <p className="muted-copy">Physical volume unavailable: {result.physical_measurements_reason}</p>
          </>
        )}
        <div className="volume-table">
          {regionEntries.map(([region, volume]) => (
            <div className="volume-row" key={region}>
              <span className="region-name"><span className="region-swatch" style={{ backgroundColor: regionPalette[region] || '#64748b' }} /><Term definition={region === 'Edema' ? 'Swelling around a lesion.' : region === 'Necrotic core' ? 'Central tissue region identified by the segmentation mask.' : 'Enhancing tissue region identified by the segmentation mask.'}>{region}</Term></span>
              <strong>{volume === undefined ? '—' : physicalAvailable ? `${Number(volume).toFixed(3)} cm³` : `${Number(volume).toLocaleString()} pixels`}</strong>
            </div>
          ))}
        </div>
      </section>

      {result.dice_vs_ground_truth !== null && (
        <section className="result-card dice-card">
          <div className="panel-title-row"><div><span className="eyebrow">GROUND-TRUTH COMPARISON</span><h3><Term definition="Dice coefficient measures overlap between a predicted mask and a reference mask.">Dice</Term> scores</h3></div></div>
          {Object.entries(result.dice_vs_ground_truth).map(([region, score]) => (
            <div className="dice-row" key={region}><span>{region}</span><strong>{(score * 100).toFixed(1)}%</strong></div>
          ))}
          {Object.keys(result.dice_vs_ground_truth).length === 0 && <p className="muted-copy">No reference masks were available.</p>}
        </section>
      )}

      <ExplainabilityCard slice={currentSlice} />
      <div className={`scan-outcome ${result.tumor_detected ? 'detected' : ''}`}>
        <span className="outcome-dot" />
        {result.tumor_detected ? 'Tumor regions segmented' : 'No tumor regions segmented'}
      </div>
    </div>
  )
}
