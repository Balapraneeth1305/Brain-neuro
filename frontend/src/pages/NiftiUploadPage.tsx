import { useEffect, useState } from 'react'
import { AlertCircle, CheckCircle2, FileUp, LoaderCircle, ShieldCheck, X } from 'lucide-react'
import { Link, useNavigate } from 'react-router-dom'
import {
  getApiErrorMessage,
  getVolumetricModelsStatus,
  runVolumetricAnalysis,
  uploadNiftiScans,
  type VolumetricModelsStatusResponse,
  type VolumetricTask,
} from '../api/client'
import { cacheSessionMriFiles } from '../utils/niftiReader'

type UploadSlot = 't1' | 't1ce' | 't2' | 'flair' | 'ground_truth'

const SLOT_META: { key: UploadSlot; label: string; hint: string; modalityKey?: 'T1' | 'T1ce' | 'T2' | 'FLAIR' }[] = [
  { key: 't1', label: 'T1-weighted', hint: 'Required for anatomical segmentation', modalityKey: 'T1' },
  { key: 't1ce', label: 'T1ce / T1Gd', hint: 'Post-contrast enhancement (BraTS)', modalityKey: 'T1ce' },
  { key: 't2', label: 'T2-weighted', hint: 'Fluid / edema contrast (BraTS)', modalityKey: 'T2' },
  { key: 'flair', label: 'T2-FLAIR', hint: 'Peritumoural edema (BraTS)', modalityKey: 'FLAIR' },
  { key: 'ground_truth', label: 'Ground-truth mask (optional)', hint: 'BraTS {0,1,2,4} NIfTI for Dice/IoU/HD95' },
]

function isValidNiftiName(name: string) {
  const lower = name.toLowerCase()
  return lower.endsWith('.nii.gz') || lower.endsWith('.nii')
}

export function NiftiUploadPage() {
  const navigate = useNavigate()
  const [files, setFiles] = useState<Partial<Record<UploadSlot, File>>>({})
  const [patientRef, setPatientRef] = useState('')
  const [task, setTask] = useState<VolumetricTask>('tumor')
  const [modelStatus, setModelStatus] = useState<VolumetricModelsStatusResponse | null>(null)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [phase, setPhase] = useState<'idle' | 'uploading' | 'starting'>('idle')
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    getVolumetricModelsStatus()
      .then(setModelStatus)
      .catch(() => {
        // Non-fatal: backend health banner already shows offline status.
      })
  }, [])

  function selectFile(slot: UploadSlot, file: File | null) {
    setError(null)
    if (!file) {
      setFiles((prev) => {
        const next = { ...prev }
        delete next[slot]
        return next
      })
      return
    }
    if (!isValidNiftiName(file.name)) {
      setError(`${file.name}: only .nii and .nii.gz NIfTI files are supported.`)
      return
    }
    if (file.size === 0) {
      setError(`${file.name}: file is empty.`)
      return
    }
    setFiles((prev) => ({ ...prev, [slot]: file }))
  }

  const modalityCount = ['t1', 't1ce', 't2', 'flair'].filter((k) => Boolean(files[k as UploadSlot])).length
  const hasT1 = Boolean(files.t1)
  const canSubmit =
    phase === 'idle' &&
    modalityCount > 0 &&
    ((task === 'tumor') || hasT1)

  async function handleSubmit(event: React.FormEvent) {
    event.preventDefault()
    if (!canSubmit) return
    setError(null)
    setUploadProgress(0)
    setPhase('uploading')
    try {
      const uploaded = await uploadNiftiScans(files, patientRef, setUploadProgress)
      // Cache user's in-session local MRI files strictly in memory for orthogonal slice preview.
      const sessionFiles: Partial<Record<'T1' | 'T1ce' | 'T2' | 'FLAIR', File>> = {}
      SLOT_META.forEach(({ key, modalityKey }) => {
        if (modalityKey && files[key]) sessionFiles[modalityKey] = files[key]
      })
      cacheSessionMriFiles(uploaded.analysis_id, sessionFiles)

      setPhase('starting')
      await runVolumetricAnalysis(uploaded.analysis_id, task)
      navigate(`/twin/analyses/${uploaded.analysis_id}`)
    } catch (err) {
      setError(getApiErrorMessage(err))
      setPhase('idle')
    }
  }

  const tumorReady = modelStatus?.models.tumor_3d.available
  const anatomyReady = modelStatus?.models.anatomy_3d.available

  return (
    <div className="page-narrow twin-upload-page">
      <div className="page-heading">
        <span className="eyebrow">3D DIGITAL TWIN · NIFTI PIPELINE</span>
        <h1>Upload patient MRI volumes</h1>
        <p>
          Upload co-registered 3D NIfTI scans (<code>.nii</code> or <code>.nii.gz</code>) for patient-specific
          tumour and anatomical segmentation, physical volume measurement, and 3D surface reconstruction.
        </p>
      </div>

      {modelStatus && (
        <div className="twin-model-strip" role="status">
          <span className={`twin-model-pill ${tumorReady ? 'ready' : 'unavailable'}`}>
            {tumorReady ? <CheckCircle2 size={14} /> : <AlertCircle size={14} />}
            3D BraTS Tumour: {tumorReady ? modelStatus.models.tumor_3d.version : 'Checkpoint not loaded'}
          </span>
          <span className={`twin-model-pill ${anatomyReady ? 'ready' : 'unavailable'}`}>
            {anatomyReady ? <CheckCircle2 size={14} /> : <AlertCircle size={14} />}
            3D Anatomy: {anatomyReady ? modelStatus.models.anatomy_3d.version : 'Checkpoint not loaded'}
          </span>
        </div>
      )}

      {error && (
        <div className="error-banner" role="alert">
          <AlertCircle size={19} />
          <div><strong>Upload failed</strong><p>{error}</p></div>
        </div>
      )}

      <form className="twin-upload-card" onSubmit={handleSubmit}>
        <div className="twin-form-row">
          <label className="twin-field">
            <span>De-identified case reference (optional)</span>
            <input
              type="text"
              maxLength={128}
              placeholder="e.g., case-001 (do not enter patient names or MRNs)"
              value={patientRef}
              onChange={(e) => setPatientRef(e.target.value)}
            />
          </label>
          <fieldset className="twin-task-group">
            <legend>Segmentation task</legend>
            {(['tumor', 'anatomy', 'both'] as const).map((option) => (
              <label key={option} className={`twin-task-option ${task === option ? 'selected' : ''}`}>
                <input
                  type="radio"
                  name="task"
                  value={option}
                  checked={task === option}
                  onChange={() => setTask(option)}
                />
                <strong>{option === 'tumor' ? 'Tumour (BraTS)' : option === 'anatomy' ? 'Brain anatomy' : 'Both (combined 3D)'}</strong>
              </label>
            ))}
          </fieldset>
        </div>

        <div className="twin-slot-grid">
          {SLOT_META.map(({ key, label, hint }) => {
            const file = files[key]
            const requiredHint = (task === 'anatomy' || task === 'both') && key === 't1'
            return (
              <div key={key} className={`twin-file-slot ${file ? 'filled' : ''} ${requiredHint && !file ? 'required' : ''}`}>
                <div className="twin-slot-head">
                  <strong>{label}{requiredHint ? ' *' : ''}</strong>
                  <small>{hint}</small>
                </div>
                {file ? (
                  <div className="twin-file-chip">
                    <span title={file.name}>{file.name} ({(file.size / (1024 * 1024)).toFixed(2)} MB)</span>
                    <button type="button" onClick={() => selectFile(key, null)} aria-label={`Remove ${label}`}>
                      <X size={15} />
                    </button>
                  </div>
                ) : (
                  <label className="twin-file-picker">
                    <FileUp size={16} /> Select .nii / .nii.gz
                    <input
                      type="file"
                      accept=".nii,.gz,.nii.gz"
                      onChange={(e) => selectFile(key, e.target.files?.[0] ?? null)}
                    />
                  </label>
                )}
              </div>
            )
          })}
        </div>

        {(task === 'anatomy' || task === 'both') && !hasT1 && (
          <p className="twin-hint-warn">Anatomical segmentation requires a T1-weighted NIfTI volume.</p>
        )}

        {phase !== 'idle' && (
          <div className="twin-progress-block" role="status">
            <div className="twin-progress-meta">
              <span><LoaderCircle size={15} className="spin" /> {phase === 'uploading' ? `Uploading NIfTI files (${uploadProgress}%)` : 'Queuing 3D segmentation job…'}</span>
              <span>{uploadProgress}%</span>
            </div>
            <div className="twin-progress-track">
              <div className="twin-progress-fill" style={{ width: `${uploadProgress}%` }} />
            </div>
          </div>
        )}

        <div className="twin-upload-actions">
          <Link to="/twin/history" className="button button-secondary">View 3D history</Link>
          <button type="submit" className="button button-primary" disabled={!canSubmit}>
            {phase === 'idle' ? 'Upload & run 3D analysis' : 'Processing…'}
          </button>
        </div>

        <p className="twin-privacy-note">
          <ShieldCheck size={15} /> Raw uploaded MRI files are validated, processed in isolated temporary storage,
          and purged automatically after segmentation finishes. Outputs are for research use only.
        </p>
      </form>
    </div>
  )
}
