import { ArrowDown, ArrowRight, Brain, ChartNoAxesCombined, CircleAlert, Eye, Layers3, ScanLine, ShieldCheck, TimerReset } from 'lucide-react'
import { Link } from 'react-router-dom'
import { lazy, Suspense } from 'react'

const BrainViewer3D = lazy(() => import('../components/BrainViewer3D').then(m => ({ default: m.BrainViewer3D })))

const problems = [
  { icon: ScanLine, title: 'Manual slice reading', text: 'Reviewing a long stack of MRI slices can be slow and demanding.' },
  { icon: Eye, title: 'Black-box AI', text: 'A segmentation result is more useful when its location and confidence are visible.' },
  { icon: Layers3, title: 'Flat 2D reports', text: 'Static images make it harder to understand spatial relationships.' },
  { icon: TimerReset, title: 'Delayed review', text: 'A focused visual summary can help teams inspect findings sooner.' },
]

const pipeline = [
  ['01', 'MRI Input', 'Upload NIfTI MRI volumes'],
  ['02', 'Preprocessing', 'Prepare co-registered modalities'],
  ['03', 'Segmentation', 'Map predicted regions'],
  ['04', '3D Reconstruction', 'Place points in scan space'],
  ['05', 'Volume Analysis', 'Summarize segmented volume'],
  ['06', 'Explainable AI', 'Inspect probability heatmaps'],
  ['07', 'Dashboard', 'Review slices and 3D view'],
]

export function LandingPage() {
  return (
    <div className="landing-page">
      <section className="hero-section">
        <div className="hero-copy">
          <div className="hero-kicker"><span className="kicker-pulse" /> RESEARCH WORKSTATION · MRI SEGMENTATION</div>
          <h1>See the scan.<br /><span>Understand the signal.</span></h1>
          <p className="hero-description">An explainable 3D brain tumor digital twin for exploring MRI slices, segmentation regions, and model attention in one clear workspace.</p>
          <div className="hero-actions">
            <Link to="/twin/upload" className="button button-primary">Launch 3D NIfTI Twin <ArrowRight size={18} /></Link>
            <Link to="/upload" className="button button-secondary">Upload 2D H5 slices</Link>
            <a href="#workflow" className="text-link">Explore the workflow <ArrowDown size={16} /></a>
          </div>
          <div className="hero-assurance"><ShieldCheck size={17} /> Research and education decision support</div>
        </div>
        <div className="hero-visual">
          <div className="hero-visual-glow" />
          <Suspense fallback={<div className="hero-brain" aria-label="Loading illustration" />}>
            <BrainViewer3D illustrative className="hero-brain" />
          </Suspense>
          <div className="hero-scan-card">
            <span className="scan-card-icon"><Brain size={17} /></span>
            <div><strong>Spatial MRI view</strong><small>Interactive 3D exploration</small></div>
            <span className="scan-card-arrow"><ArrowRight size={16} /></span>
          </div>
          <div className="hero-visual-caption"><span className="legend-dot crimson" /> Tumor visualization · illustrative only</div>
        </div>
      </section>

      <section className="trust-strip" aria-label="Supported MRI modalities">
        <span>FOUR MRI MODALITIES</span>
        {['T1', 'T1ce', 'T2', 'FLAIR'].map((item) => <strong key={item}>{item}</strong>)}
        <span className="trust-separator" />
        <span>SEGMENTATION ONLY · NO TUMOR-TYPE CLASSIFICATION</span>
      </section>

      <section className="section-block problem-section">
        <div className="section-heading">
          <span className="eyebrow">THE CHALLENGE</span>
          <h2>Brain imaging deserves a clearer view.</h2>
          <p>NeuroTwin-3D brings model output and scan context together without replacing clinical judgment.</p>
        </div>
        <div className="problem-grid">
          {problems.map(({ icon: Icon, title, text }) => (
            <article className="problem-card" key={title}>
              <span className="problem-icon"><Icon size={20} /></span>
              <h3>{title}</h3>
              <p>{text}</p>
            </article>
          ))}
        </div>
        <div className="problem-note"><CircleAlert size={18} /><span>Model outputs are segmentation estimates and require qualified clinical interpretation.</span></div>
      </section>

      <section className="workflow-section" id="workflow">
        <div className="section-heading">
          <span className="eyebrow">FROM MRI TO INSIGHT</span>
          <h2>A connected analysis workflow.</h2>
          <p>Move from co-registered MRI volumes to a browsable 3D view using the configured segmentation models.</p>
        </div>
        <div className="pipeline-grid">
          {pipeline.map(([number, title, description], index) => (
            <article className="pipeline-step" key={number}>
              <span className="pipeline-number">{number}</span>
              <span className="pipeline-icon">{index === 0 ? <ScanLine size={20} /> : index === 4 ? <ChartNoAxesCombined size={20} /> : <Layers3 size={20} />}</span>
              <h3>{title}</h3>
              <p>{description}</p>
              {index < pipeline.length - 1 && <span className="pipeline-connector" />}
            </article>
          ))}
        </div>
      </section>

      <section className="cta-banner">
        <div className="cta-symbol"><Brain size={25} /></div>
        <div><span className="eyebrow">READY TO EXPLORE?</span><h2>Bring your MRI volumes into focus.</h2><p>Upload co-registered NIfTI volumes to begin a 3D segmentation analysis.</p></div>
        <Link to="/twin/upload" className="button button-primary">Upload MRI volumes <ArrowRight size={18} /></Link>
      </section>
    </div>
  )
}
