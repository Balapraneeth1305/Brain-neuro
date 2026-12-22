import { useEffect, useState } from 'react'
import { getApiErrorMessage, getHealth } from '../api/client'

interface ApiHealthState {
  online: boolean | null
  error: string | null
  modelVersion: string | null
}

export function useApiHealth(): ApiHealthState {
  const [health, setHealth] = useState<ApiHealthState>({
    online: null,
    error: null,
    modelVersion: null,
  })

  useEffect(() => {
    let active = true
    let requestInProgress = false

    async function checkHealth() {
      if (requestInProgress) return
      requestInProgress = true
      try {
        const response = await getHealth()
        if (active) {
          const online = response.status === 'ok'
          setHealth({
            online,
            error: online
              ? null
              : `Backend status: ${response.status} (database: ${response.database}).`,
            modelVersion: response.model_version,
          })
        }
      } catch (error) {
        if (active) {
          setHealth({ online: false, error: getApiErrorMessage(error), modelVersion: null })
        }
      } finally {
        requestInProgress = false
      }
    }

    void checkHealth()
    const timer = window.setInterval(() => void checkHealth(), 15_000)
    return () => {
      active = false
      window.clearInterval(timer)
    }
  }, [])

  return health
}
