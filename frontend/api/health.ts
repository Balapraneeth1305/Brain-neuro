import { forwardToBackend } from '../apiProxy'
import type { VercelRequest, VercelResponse } from '../apiProxy'

export default function handler(request: VercelRequest, response: VercelResponse) {
  return forwardToBackend(request, response, '/health', ['GET'], false)
}
