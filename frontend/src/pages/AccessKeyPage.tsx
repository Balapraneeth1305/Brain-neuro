import { useState, type FormEvent } from 'react'
import { Brain, KeyRound } from 'lucide-react'
import { API_KEY_STORAGE_KEY, getApiErrorMessage, validateApiKey } from '../api/client'

interface AccessKeyPageProps {
  onAuthenticated: () => void
  onCancel?: () => void
  reason?: string
}

export function AccessKeyPage({ onAuthenticated, onCancel, reason }: AccessKeyPageProps) {
  const [apiKey, setApiKey] = useState('')
  const [error, setError] = useState('')
  const [checking, setChecking] = useState(false)

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setChecking(true)
    setError('')
    try {
      await validateApiKey(apiKey.trim())
      sessionStorage.setItem(API_KEY_STORAGE_KEY, apiKey.trim())
      onAuthenticated()
    } catch (requestError) {
      setError(getApiErrorMessage(requestError))
    } finally {
      setChecking(false)
    }
  }

  return (
    <main className="access-page">
      <section className="access-card" aria-labelledby="access-title">
        <div className="access-brand"><Brain size={22} /> NeuroTwin-3D</div>
        <span className="eyebrow">AUTHORIZED ACCESS</span>
        <h1 id="access-title">Connect to your workspace</h1>
        <p>{reason || 'Enter the API key issued to you by your workspace administrator.'}</p>
        <form className="access-form" onSubmit={handleSubmit}>
          <label htmlFor="api-key">Workspace API key</label>
          <input
            id="api-key"
            type="password"
            autoComplete="current-password"
            value={apiKey}
            onChange={(event) => setApiKey(event.target.value)}
            required
            autoFocus
          />
          {error && <p className="access-error" role="alert">{error}</p>}
          <div className="access-actions">
            <button className="button button-primary" type="submit" disabled={checking || !apiKey.trim()}>
              <KeyRound size={17} /> {checking ? 'Verifying key...' : 'Continue'}
            </button>
            {onCancel && (
              <button className="button button-secondary" type="button" onClick={onCancel}>
                Back to overview
              </button>
            )}
          </div>
        </form>
        <small>Your key stays in this browser tab and is sent only to the configured API.</small>
      </section>
    </main>
  )
}
