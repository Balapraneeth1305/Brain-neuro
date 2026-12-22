import { forwardToBackend } from '../../apiProxy'
import type { VercelRequest, VercelResponse } from '../../apiProxy'

export default function handler(request: VercelRequest, response: VercelResponse) {
  const id = request.query.id
  if (typeof id !== 'string' || !id) {
    response.status(400).json({ detail: 'Analysis ID is required.' })
    return
  }
  return forwardToBackend(request, response, `/analyses/${encodeURIComponent(id)}`, ['GET', 'DELETE'])
}
