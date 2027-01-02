import assert from 'node:assert/strict'
import test from 'node:test'

import { getApiErrorMessage } from '../src/api/client.ts'

function httpError(
  status: number,
  data: unknown,
  message = 'Network Error',
) {
  return Object.assign(new Error(message), {
    isAxiosError: true,
    response: { status, statusText: '', headers: {}, config: {}, data },
  })
}

test('shows the backend user-facing detail for HTTP errors even when the transport message is generic', () => {
  assert.equal(
    getApiErrorMessage(httpError(400, { detail: 'Only .nii and .nii.gz NIfTI files are supported.' })),
    'Only .nii and .nii.gz NIfTI files are supported.',
  )
  assert.equal(
    getApiErrorMessage(httpError(400, { message: 'Co-register all MRI sequences before uploading.' })),
    'Co-register all MRI sequences before uploading.',
  )
})

test('preserves authentication messages returned by the backend', () => {
  assert.equal(
    getApiErrorMessage(httpError(401, { detail: 'Missing X-API-Key header.' })),
    'Missing X-API-Key header.',
  )
  assert.equal(
    getApiErrorMessage(httpError(403, { detail: 'Invalid API key.' })),
    'Invalid API key.',
  )
  assert.equal(
    getApiErrorMessage(httpError(401, {})),
    'Authentication required: provide an X-API-Key.',
  )
  assert.equal(
    getApiErrorMessage(httpError(403, {})),
    'The configured API key is invalid or inactive.',
  )
})

test('extracts FastAPI validation details and string response bodies', () => {
  assert.equal(
    getApiErrorMessage(httpError(422, {
      detail: [
        { loc: ['body', 'patient_ref'], msg: 'String should have at most 128 characters', type: 'string_too_long' },
      ],
    })),
    'String should have at most 128 characters',
  )
  assert.equal(
    getApiErrorMessage(httpError(400, '{"detail":"Upload at least one NIfTI modality."}')),
    'Upload at least one NIfTI modality.',
  )
  assert.equal(
    getApiErrorMessage(httpError(400, 'Confirm CT intensities are in Hounsfield units.')),
    'Confirm CT intensities are in Hounsfield units.',
  )
})

test('falls back to status-specific messages when the backend error has no message', () => {
  assert.equal(
    getApiErrorMessage(httpError(413, {})),
    'The upload exceeds the backend request-size or file-count limit.',
  )
  assert.equal(
    getApiErrorMessage(httpError(429, {})),
    'Rate limit reached (30 requests per minute). Wait briefly, then retry.',
  )
  assert.equal(
    getApiErrorMessage(httpError(502, {})),
    'Backend API is unreachable (proxy error). Start the FastAPI server on port 8000 and retry.',
  )
  assert.equal(
    getApiErrorMessage(httpError(503, { status: 'degraded', database: 'not_configured' })),
    'API health is degraded: database status is not_configured.',
  )
  assert.equal(
    getApiErrorMessage(httpError(500, {})),
    'Backend request failed with HTTP 500.',
  )
})

test('distinguishes network failures and timeouts from HTTP responses', () => {
  const networkError = Object.assign(new Error('Network Error'), { isAxiosError: true })
  assert.match(getApiErrorMessage(networkError), /^Backend unreachable: Network Error\./)

  const timeoutError = Object.assign(new Error('timeout of 8000ms exceeded'), {
    isAxiosError: true,
    code: 'ECONNABORTED',
    config: { timeout: 8000 },
  })
  assert.equal(
    getApiErrorMessage(timeoutError),
    'Request timed out after 8 seconds. Check the backend and retry.',
  )
})
