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

type UploadSlot = 't1' | 't1ce' | 't2' | 'flair' | 'ct' | 'ground_truth'

const SLOT_META: { key: UploadSlot; label: string; hint: string; modalityKey?: 'T1' | 'T1ce' | 'T2' | 'FLAIR' }[] = [
  { key: 'ct', label: 'Non-contrast head CT', hint: '3D NIfTI with Hounsfield-unit intensities' },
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
  const [ctHuConfirmed, setCtHuConfirmed] = useState(false)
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
  const tumorReady = modelStatus?.models.tumor_3d.available
  const anatomyReady = modelStatus?.models.anatomy_3d.available
  const selectedModelUnavailable = Boolean(modelStatus && (
    task === 'ich' ? !modelStatus.models.ich_ct?.available :
    (task !== 'anatomy' && !tumorReady) || (task !== 'tumor' && !anatomyReady)
  ))
  const missingModels = modelStatus ? [
    ...(task !== 'ich' && task !== 'anatomy' && !tumorReady ? [{
      name: 'Tumour',
      file: modelStatus.models.tumor_3d.checkpoint,
      setting: 'MODEL_3D_PATH',
      reason: modelStatus.models.tumor_3d.unavailable_reason,
      path: modelStatus.models.tumor_3d.configured_path,
    }] : []),
    ...(task !== 'ich' && task !== 'tumor' && !anatomyReady ? [{
      name: 'Anatomy',
      file: modelStatus.models.anatomy_3d.checkpoint,
      setting: 'MODEL_ANATOMY_PATH',
      reason: modelStatus.models.anatomy_3d.unavailable_reason,
      path: modelStatus.models.anatomy_3d.configured_path,
    }] : []),
    ...(task === 'ich' && !modelStatus.models.ich_ct?.available ? [{
      name: 'CT haemorrhage',
      file: modelStatus.models.ich_ct?.checkpoint ?? 'instance_ct_ich_unet.pt',
      setting: 'MODEL_ICH_PATH',
      reason: modelStatus.models.ich_ct?.unavailable_reason,
      path: modelStatus.models.ich_ct?.configured_path,
    }] : []),
  ] : []
  const activeModelStatuses = modelStatus ? [
    ...(task === 'tumor' || task === 'both' ? [['3D BraTS Tumour', modelStatus.models.tumor_3d] as const] : []),
    ...(task === 'anatomy' || task === 'both' ? [['3D Anatomy', modelStatus.models.anatomy_3d] as const] : []),
    ...(task === 'ich' && modelStatus.models.ich_ct ? [['CT Haemorrhage', modelStatus.models.ich_ct] as const] : []),
  ] : []
  const canSubmit =
    phase === 'idle' &&
    (task === 'ich' ? Boolean(files.ct && ctHuConfirmed) : task === 'anatomy' ? hasT1 : modalityCount === 4) &&
    !selectedModelUnavailable &&
    (task === 'tumor' || task === 'ich' || hasT1)

  async function handleSubmit(event: React.FormEvent) {
    event.preventDefault()
    if (!canSubmit) return
    setError(null)
    setUploadProgress(0)
    setPhase('uploading')
    try {
      const uploaded = await uploadNiftiScans(files, patientRef, setUploadProgress, ctHuConfirmed)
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

  return (
    <div className="page-narrow twin-upload-page">
      <div className="page-heading">
        <span className="eyebrow">3D DIGITAL TWIN · NIFTI PIPELINE</span>
        <h1>Upload brain imaging volumes</h1>
        <p>
          Upload 3D NIfTI scans (<code>.nii</code> or <code>.nii.gz</code>) for research segmentation,
          physical volume measurement, and 3D surface reconstruction. MRI sequences must be co-registered.
        </p>
          <p>CT haemorrhage uses a separate non-contrast CT model. CT tumour detection and single X-ray images are unsupported.</p>
      </div>

      {modelStatus && (
        <div className="twin-model-strip" role="status">
          {(task === 'tumor' || task === 'both') && <span className={`twin-model-pill ${tumorReady ? 'ready' : 'unavailable'}`}>
            {tumorReady ? <CheckCircle2 size={14} /> : <AlertCircle size={14} />}
            3D BraTS Tumour: {tumorReady ? 'Model file found' : 'Model file missing'}
          </span>}
          {(task === 'anatomy' || task === 'both') && <span className={`twin-model-pill ${anatomyReady ? 'ready' : 'unavailable'}`}>
            {anatomyReady ? <CheckCircle2 size={14} /> : <AlertCircle size={14} />}
            3D Anatomy: {anatomyReady ? 'Model file found' : 'Model file missing'}
          </span>}
          {task === 'ich' && <span className={`twin-model-pill ${modelStatus.models.ich_ct?.available ? 'ready' : 'unavailable'}`}>
            CT haemorrhage: {modelStatus.models.ich_ct?.available ? 'Model file found' : 'Model file missing'}
          </span>}
          {task === 'tumor' && <span className={`twin-model-pill ${modelStatus.models.brain_context?.available ? 'ready' : 'unavailable'}`}>
            Brain surface: {modelStatus.models.brain_context?.available ? 'Atlas available' : 'Atlas unavailable'}
          </span>}
        </div>
      )}

      {modelStatus && activeModelStatuses.length > 0 && (
        <div className="twin-model-details" aria-live="polite">
          {activeModelStatuses.map(([name, status]) => (
            <p key={name}>
              <strong>{name}:</strong> {status.status_message ?? (status.available ? 'Model file found.' : 'Model file missing.')}{' '}
              <small className="muted-copy">
                Version {status.version}
                {status.configured_path ? ` · ${status.configured_path}` : ''}
                {status.required_modalities?.length ? ` · Inputs: ${status.required_modalities.join(', ')}` : ''}
                {status.modality_scope ? ` · ${status.modality_scope}` : ''}
              </small>
            </p>
          ))}
        </div>
      )}

      {modelStatus && task === 'tumor' && (
        <p className="muted-copy">
          Standard preprocessing resamples to target spacing and performs per-modality z-score normalization; it does not
          skull-strip. Skull-containing raw MRI is not validated, so segmentation quality may degrade. Research use only.
        </p>
      )}

      {error && (
        <div className="error-banner" role="alert">
          <AlertCircle size={19} />
          <div><strong>Upload failed</strong><p>{error}</p></div>
        </div>
      )}

      {selectedModelUnavailable && (
        <div className="short-scan-notice" role="status">
          <AlertCircle size={17} />
          <div>
            <strong>Selected task needs trained 3D model files</strong>
            {missingModels.map(model => (
              <div key={model.setting}>
                <p>{model.name} requires <code>{model.file}</code>. Place the compatible trained file at the configured location or set <code>{model.setting}</code> to its path, then restart the backend.</p>
                {model.path && <p className="muted-copy">Configured path: <code>{model.path}</code></p>}
                {model.reason && <p className="muted-copy">Backend status: {model.reason}</p>}
              </div>
            ))}
            <p>The included 2D model cannot replace these files. See <code>IMAGING_WORKFLOW.md</code> for setup.</p>
          </div>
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
            {(['tumor', 'anatomy', 'both', 'ich'] as const).map((option) => (
              <label key={option} className={`twin-task-option ${task === option ? 'selected' : ''}`}>
                <input
                  type="radio"
                  name="task"
                  value={option}
                  checked={task === option}
                  onChange={() => { setTask(option); setFiles({}); setCtHuConfirmed(false); setError(null) }}
                />
                <strong>{option === 'tumor' ? 'Tumour (BraTS)' : option === 'anatomy' ? 'Brain anatomy' : option === 'ich' ? 'CT haemorrhage' : 'Both (combined 3D)'}</strong>
              </label>
            ))}
          </fieldset>
        </div>

        <div className="twin-slot-grid">
          {SLOT_META.filter(({ key }) => task === 'ich' ? key === 'ct' : key !== 'ct').map(({ key, label, hint }) => {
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

        {task === 'ich' && <label><input type="checkbox" checked={ctHuConfirmed} onChange={e => setCtHuConfirmed(e.target.checked)} /> I confirm the CT voxel intensities are in Hounsfield units.</label>}

        {(task === 'anatomy' || task === 'both') && !hasT1 && (
          <p className="twin-hint-warn">Anatomical segmentation requires a T1-weighted NIfTI volume.</p>
        )}
        {(task === 'tumor' || task === 'both') && modalityCount < 4 && (
          <p className="twin-hint-warn">Tumour segmentation requires T1, T1ce, T2 and FLAIR for the current research model.</p>
        )}
        {(task === 'tumor' || task === 'both') && (
          <p className="muted-copy">The model estimates tumour regions on four co-registered MRI sequences (T1, T1ce, T2, FLAIR) and expects skull-stripped inputs; raw skull-containing scans are not validated. Coloured regions are predicted tissue compartments based on imaging appearance, not histological tumour diagnoses. The brain surface is an approximate atlas overlay.</p>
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
          <Link to="/twin/example" className="button button-secondary">View research example</Link>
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
