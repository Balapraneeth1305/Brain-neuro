import { useEffect, useState } from 'react'
import { getApiErrorMessage, getHealth } from '../api/client'

interface ApiHealthState {
  online: boolean | null
  error: string | null
  modelVersion: string | null
  databaseStatus: 'ok' | 'unavailable' | 'not_configured' | 'unknown'
  missingModels: string[]
}

export function useApiHealth(): ApiHealthState {
  const [health, setHealth] = useState<ApiHealthState>({
    online: null,
    error: null,
    modelVersion: null,
    databaseStatus: 'unknown',
    missingModels: [],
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
          if (typeof response !== 'object' || response === null || typeof response.status !== 'string') {
            setHealth({
              online: false,
              error: 'Backend API returned an unexpected response instead of JSON health status.',
              modelVersion: null,
              databaseStatus: 'unknown',
              missingModels: [],
            })
            return
          }
          const online = response.status === 'ok'
          const databaseStatus = (
            response.database === 'ok'
              ? 'ok'
              : response.database === 'not_configured'
                ? 'not_configured'
                : response.database === 'unavailable'
                  ? 'unavailable'
                  : 'unknown'
          )
          const missingModels = [
            response.models_3d?.tumor_3d?.available === false ? '3D tumour' : null,
            response.models_3d?.anatomy_3d?.available === false ? '3D anatomy' : null,
          ].filter((item): item is string => item !== null)
          const detail = missingModels.length > 0
            ? ` Missing model checkpoint(s): ${missingModels.join(', ')}.`
            : ''
          setHealth({
            online,
            error: online ? null : `Backend status: ${response.status}; database: ${databaseStatus}.${detail}`,
            modelVersion: response.model_version ?? null,
            databaseStatus,
            missingModels,
          })
        }
      } catch (error) {
        if (active) {
          setHealth({
            online: false,
            error: getApiErrorMessage(error),
            modelVersion: null,
            databaseStatus: 'unknown',
            missingModels: [],
          })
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
