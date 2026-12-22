import axios from 'axios'
import type { IncomingMessage, ServerResponse } from 'node:http'

export interface VercelRequest extends IncomingMessage {
  query: Record<string, string | string[] | undefined>
}

export type VercelResponse = ServerResponse & {
  status(statusCode: number): VercelResponse
  json(body: unknown): VercelResponse
}

export async function forwardToBackend(
  request: VercelRequest,
  response: VercelResponse,
  backendPath: string,
  allowedMethods: string[],
  requiresApiKey = true,
): Promise<void> {
  const method = request.method ?? 'GET'
  if (!allowedMethods.includes(method)) {
    response.setHeader('Allow', allowedMethods.join(', '))
    response.status(405).json({ detail: 'Method not allowed.' })
    return
  }

  const backendUrl = process.env.BACKEND_API_URL?.replace(/\/+$/, '')
  const apiKey = process.env.BACKEND_API_KEY
  if (!backendUrl || (requiresApiKey && !apiKey)) {
    response.status(500).json({ detail: 'Backend proxy is missing server environment configuration.' })
    return
  }

  const incomingUrl = new URL(request.url ?? '/', 'http://vercel.local')
  const headers: Record<string, string> = {}
  const contentType = request.headers['content-type']
  const contentLength = request.headers['content-length']
  if (typeof contentType === 'string') headers['Content-Type'] = contentType
  if (typeof contentLength === 'string') headers['Content-Length'] = contentLength
  if (apiKey) headers['X-API-Key'] = apiKey

  try {
    const upstream = await axios.request({
      url: `${backendUrl}${backendPath}${incomingUrl.search}`,
      method,
      data: method === 'POST' ? request : undefined,
      headers,
      responseType: 'stream',
      timeout: 120_000,
      maxBodyLength: Infinity,
      maxContentLength: Infinity,
      validateStatus: () => true,
    })

    response.status(upstream.status)
    const upstreamContentType = upstream.headers['content-type']
    if (typeof upstreamContentType === 'string') response.setHeader('Content-Type', upstreamContentType)
    upstream.data.pipe(response)
  } catch (error) {
    console.error('Backend proxy request failed:', error instanceof Error ? error.message : 'Unknown error')
    if (!response.headersSent) {
      response.status(502).json({ detail: 'The backend proxy could not reach the analysis API.' })
    }
  }
}
