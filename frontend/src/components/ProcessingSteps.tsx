import { Check, LoaderCircle } from 'lucide-react'

const steps = ['Uploading slice files', 'Reading MRI modalities', 'Segmenting regions', 'Mapping tumor coordinates', 'Preparing workstation']

interface ProcessingStepsProps {
  currentStep: number
  uploadPercent: number
}

export function ProcessingSteps({ currentStep, uploadPercent }: ProcessingStepsProps) {
  return (
    <section className="processing-card" aria-live="polite">
      <div className="processing-heading">
        <span className="spinner"><LoaderCircle size={23} /></span>
        <div><h2>Analyzing MRI slices</h2><p>The model is processing your scan. This can take several seconds.</p></div>
      </div>
      <div className="progress-track"><span style={{ width: `${Math.min(100, Math.max(uploadPercent, ((currentStep + 1) / steps.length) * 100))}%` }} /></div>
      <ol className="processing-steps">
        {steps.map((step, index) => (
          <li className={index < currentStep ? 'complete' : index === currentStep ? 'active' : ''} key={step}>
            <span className="step-indicator">{index < currentStep ? <Check size={14} /> : index + 1}</span>
            <span>{step}{index === 0 && uploadPercent > 0 ? ` · ${uploadPercent}%` : ''}</span>
          </li>
        ))}
      </ol>
    </section>
  )
}
