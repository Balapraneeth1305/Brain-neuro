import { useState } from 'react'
import { AlertCircle, ArrowRight, Brain, CheckCircle2, ShieldCheck } from 'lucide-react'
import { Link, useNavigate } from 'react-router-dom'
import { analyzeSlices, getApiErrorMessage } from '../api/client'
import { ProcessingSteps } from '../components/ProcessingSteps'
import { UploadZone } from '../components/UploadZone'
import { sortSliceFiles } from '../utils/sortSliceFiles'
import { useAnalysisStore } from '../store/analysisStore'

export function UploadPage() {
  const [files, setFiles] = useState<File[]>([])
  const [isProcessing, setIsProcessing] = useState(false)
  const [error, setError] = useState('')
  const [uploadPercent, setUploadPercent] = useState(0)
  const [currentStep, setCurrentStep] = useState(0)
  const setAnalysis = useAnalysisStore((state) => state.setAnalysis)
  const navigate = useNavigate()

  async function runAnalysis() {
    if (!files.length || isProcessing) return
    setError('')
    setUploadPercent(0)
    setCurrentStep(0)
    setIsProcessing(true)
    const timer = window.setInterval(() => setCurrentStep((step) => Math.min(step + 1, 4)), 1800)
    try {
      const sortedFiles = sortSliceFiles(files)
      const result = await analyzeSlices(sortedFiles, setUploadPercent)
      setAnalysis(result, sortedFiles.map((file) => file.name))
      navigate('/dashboard')
    } catch (requestError) {
      setError(getApiErrorMessage(requestError))
    } finally {
      window.clearInterval(timer)
      setIsProcessing(false)
    }
  }

  return (
    <div className="upload-page page-narrow">
      <div className="page-heading">
        <span className="eyebrow">NEW ANALYSIS</span>
        <h1>Upload MRI slices</h1>
        <p>Select the HDF5 slice files for one scan. Files are ordered by the slice number in their filename before analysis.</p>
      </div>

      <div className="upload-layout">
        <div className="upload-main">
          <UploadZone
            files={files}
            disabled={isProcessing}
            onFilesSelected={(nextFiles) => { setFiles(nextFiles); setError('') }}
            onInvalidFiles={(names) => setError(`Unsupported file${names.length === 1 ? '' : 's'}: ${names.join(', ')}. Please select .h5 MRI slices.`)}
          />
          <div className="upload-note"><AlertCircle size={17} /><span>Upload 40+ consecutive slices for a meaningful 3D view.</span></div>
          {error && (
            <div className="error-banner" role="alert">
              <AlertCircle size={19} />
              <div><strong>Analysis could not be completed</strong><p>{error}</p></div>
              <button type="button" className="button button-secondary retry-button" onClick={runAnalysis} disabled={!files.length || isProcessing}>Retry</button>
            </div>
          )}
          {isProcessing && <ProcessingSteps currentStep={currentStep} uploadPercent={uploadPercent} />}
          <div className="upload-actions">
            <button type="button" className="button button-primary run-button" onClick={runAnalysis} disabled={!files.length || isProcessing}>
              {isProcessing ? <><span className="button-spinner" /> Analyzing scan…</> : <>Run analysis <ArrowRight size={18} /></>}
            </button>
            <span>{files.length ? `${files.length} file${files.length === 1 ? '' : 's'} ready` : 'Select one or more H5 files to continue'}</span>
          </div>
        </div>

        <aside className="upload-aside">
          <div className="aside-card">
            <div className="aside-card-title"><Brain size={19} /><h2>What happens next?</h2></div>
            <ol className="upload-checklist">
              <li><span><span className="mini-step">1</span></span><div><strong>Validate slice files</strong><small>HDF5 input is sent to your configured API.</small></div></li>
              <li><span><span className="mini-step">2</span></span><div><strong>Run segmentation</strong><small>The backend predicts the three mask regions.</small></div></li>
              <li><span><span className="mini-step">3</span></span><div><strong>Explore results</strong><small>Review returned slices, heatmaps, and coordinates.</small></div></li>
            </ol>
          </div>
          <div className="privacy-card"><ShieldCheck size={19} /><div><strong>Research use</strong><p>Use de-identified data and follow your institution's data-handling requirements.</p></div></div>
          <div className="recent-link"><CheckCircle2 size={17} /><span>Already analyzed this scan?</span><Link to="/dashboard">Open workstation</Link></div>
        </aside>
      </div>
    </div>
  )
}
