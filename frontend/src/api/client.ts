import axios from 'axios'

export const API_KEY_STORAGE_KEY = 'neurotwin-api-key'

export interface HealthResponse {
  status: string
  database: string
  device: string
  model_version: string
  model_3d_available?: boolean
  model_3d_version?: string | null
  models_3d?: {
    tumor_3d?: { available: boolean; configured_path?: string; unavailable_reason?: string | null }
    anatomy_3d?: { available: boolean; configured_path?: string; unavailable_reason?: string | null }
  }
  modalities: string[]
  regions: string[]
}

export interface PredictionSlice {
  name: string
  slice_index: number
  tumor_pixels: number
  images: Record<string, string>
  mask_overlay: string
  heatmap: string
}

export interface PredictionResponse {
  analysis_id: string
  slice_count: number
  tumor_detected: boolean
  confidence: number | null
  measurement_type: 'pixels' | 'physical'
  physical_measurements_available: boolean
  physical_measurements_reason: string | null
  tumor_pixel_count: number
  tumor_pixel_breakdown: Record<string, number> | null
  volume_cm3: number | null
  volume_breakdown_cm3: Record<string, number> | null
  dice_vs_ground_truth: Record<string, number> | null
  tumor_centroid: [number, number, number] | null
  tumor_centroid_world: [number, number, number] | null
  tumor_points: [number, number, number][]
  image_size: [number, number]
  modalities: string[]
  regions: string[]
  slices: PredictionSlice[]
}

export interface AnalysisSummary {
  id: string
  created_at: string
  patient_ref: string | null
  slice_count: number
  tumor_detected: boolean
  confidence: number | null
  measurement_type: 'pixels' | 'physical'
  physical_measurements_available: boolean
  tumor_pixel_count: number | null
  tumor_pixel_breakdown: Record<string, number> | null
  volume_cm3: number | null
  volume_breakdown_cm3: Record<string, number> | null
  dice_vs_ground_truth: Record<string, number> | null
  tumor_centroid: [number, number, number] | null
  model_version: string
}

export interface AnalysisListResponse {
  items: AnalysisSummary[]
  page: number
  page_size: number
  total: number
}

export interface AnalysisDetail extends AnalysisSummary {
  slices: { slice_index: number; tumor_pixels: number }[]
}

const apiClient = axios.create({
  baseURL: import.meta.env?.VITE_API_URL ?? '',
  timeout: 60 * 60 * 1000,
})

apiClient.interceptors.request.use((config) => {
  const apiKey = sessionStorage.getItem(API_KEY_STORAGE_KEY)?.trim()
  if (apiKey && !config.headers.has('X-API-Key')) config.headers.set('X-API-Key', apiKey)
  return config
})

export async function validateApiKey(apiKey: string) {
  const { data } = await apiClient.get<AnalysisListResponse>('/analyses', {
    params: { page: 1, page_size: 1 },
    headers: { 'X-API-Key': apiKey },
  })
  if (typeof data !== 'object' || data === null || !Array.isArray(data.items)) {
    throw new Error('Backend API returned an unexpected response (HTML instead of JSON). Ensure the FastAPI server is running.')
  }
}

export async function getHealth() {
  const { data } = await apiClient.get<HealthResponse>('/health', { timeout: 8000 })
  return data
}

export async function analyzeSlices(
  files: File[],
  onUploadProgress?: (percent: number) => void,
) {
  const body = new FormData()
  files.forEach((file) => body.append('files', file))
  const { data } = await apiClient.post<PredictionResponse>('/predict', body, {
    onUploadProgress: (event) => {
      if (event.total) onUploadProgress?.(Math.round((event.loaded / event.total) * 100))
    },
  })
  return data
}

export async function getAnalyses(page = 1, pageSize = 25) {
  const { data } = await apiClient.get<AnalysisListResponse>('/analyses', {
    params: { page, page_size: pageSize },
  })
  return data
}

export async function getAnalysis(id: string) {
  const { data } = await apiClient.get<AnalysisDetail>(`/analyses/${encodeURIComponent(id)}`)
  return data
}

export async function deleteAnalysis(id: string) {
  await apiClient.delete(`/analyses/${encodeURIComponent(id)}`)
}

export type VolumetricTask = 'tumor' | 'anatomy' | 'both' | 'ich'
export type VolumetricStatus = 'uploaded' | 'queued' | 'processing' | 'completed' | 'failed'

export interface VolumetricGeometrySummary {
  shape_xyz: number[] | null
  voxel_spacing_mm: number[] | null
  voxel_volume_mm3: number | null
  axis_codes: string[] | null
}

export interface VolumetricAnalysisSummary {
  analysis_id: string
  task: VolumetricTask
  status: VolumetricStatus
  patient_ref: string | null
  created_at: string | null
  started_at: string | null
  completed_at: string | null
  error_message: string | null
  modalities_provided: string[]
  modalities_missing: string[]
  geometry: VolumetricGeometrySummary
  tumor_detected: boolean | null
  tumor_volume_cm3: number | null
  detected_structure_count: number | null
  hemorrhage_volume_cm3?: number | null
  model_versions: Record<string, string>
  warnings: string[]
}

export interface VolumetricAnalysisResults extends VolumetricAnalysisSummary {
  geometry_full: Record<string, unknown>
  tumor_results: Record<string, unknown> | null
  anatomy_results: Record<string, unknown> | null
  ich_results?: { hemorrhage_detected: boolean; volume_cm3: number; volume_mm3: number; voxel_count: number } | null
  metrics_vs_ground_truth: Record<string, unknown> | null
  artifacts: Record<string, string>
  clinical_status: string
}

export interface VolumetricHistoryResponse {
  items: VolumetricAnalysisSummary[]
  page: number
  page_size: number
  total: number
}

export interface VolumetricModelStatus {
  available: boolean
  checkpoint: string
  version: string
  configured_path?: string | null
  unavailable_reason?: string | null
  required_modalities?: string[]
  modality_scope?: string
  status_message?: string
  validation_status?: string | null
  postprocessing_config_path?: string
  raw_mri_preprocessing?: string
  preparation_command?: string
}

export interface ModelReadinessModel {
  available: boolean
  ready_for_inference: boolean
  ready_for_training?: boolean
  configured_path?: string
  blockers?: string[]
  training_blockers?: string[]
  attestations_required?: string[]
  preparation_command?: string
}

export interface VolumetricModelsStatusResponse {
  models: {
    tumor_3d: VolumetricModelStatus
    anatomy_3d: VolumetricModelStatus
    ich_ct?: VolumetricModelStatus
    brain_context?: VolumetricModelStatus
  }
  clinical_status: string
  readiness?: {
    models: {
      tumor_3d: ModelReadinessModel
      anatomy_3d: ModelReadinessModel
      ich_ct: ModelReadinessModel
    }
    task_policy: Record<string, string>
  } | null
}

export interface TumorRegionMetric {
  dice: number
  iou: number
  precision: number
  recall: number
  hd95_mm: number | null
  prediction_voxels: number
  reference_voxels: number
  prediction_volume_cm3: number | null
  reference_volume_cm3: number | null
  absolute_volume_error_cm3: number | null
  signed_volume_error_cm3: number | null
}

export interface TumorMetricsReport {
  regions: Record<string, TumorRegionMetric | null>
  macro_dice: number | null
  macro_iou: number | null
  macro_hd95_mm: number | null
  evaluated_region_count: number
}

export interface TumorResultsPayload {
  tumor_subtype?: string | null
  tumor_subtype_status?: string
  tumor_detected: boolean
  confidence?: number | null
  total_volume_cm3: number
  hierarchical_volumes_cm3?: Record<string, number>
  hierarchical_volumes_mm3?: Record<string, number>
  disjoint_volumes_cm3?: Record<string, number>
  disjoint_volumes_mm3?: Record<string, number>
  voxel_spacing_mm?: [number, number, number]
  voxel_volume_mm3?: number
  centroid_voxel?: [number, number, number] | null
  centroid_world_mm?: [number, number, number] | null
  modalities_provided?: string[]
  modalities_missing?: string[]
  threshold?: number
  postprocessing?: Record<string, unknown>
  preprocessing?: Record<string, unknown>
  label_encoding?: Record<string, string>
}

export interface AnatomyStructureMeasurement {
  name: string
  voxel_count: number
  volume_mm3: number
  centroid_mm: [number, number, number]
  bbox_voxel_min: [number, number, number]
  bbox_voxel_max: [number, number, number]
}

export interface AnatomyResultsPayload {
  detected_structure_count: number
  total_segmented_volume_cm3?: number
  total_segmented_volume_mm3?: number
  structures?: Record<string, AnatomyStructureMeasurement>
  source_axis_codes?: string[]
  label_vocabulary?: string
}

export async function getVolumetricModelsStatus() {
  const { data } = await apiClient.get<VolumetricModelsStatusResponse>('/api/v1/models/status')
  return data
}

export async function uploadNiftiScans(
  files: Partial<Record<'t1' | 't1ce' | 't2' | 'flair' | 'ct' | 'ground_truth', File>>,
  patientRef?: string,
  onUploadProgress?: (percent: number) => void,
  ctHuConfirmed = false,
) {
  const body = new FormData()
  Object.entries(files).forEach(([field, file]) => {
    if (file) body.append(field, file)
  })
  if (patientRef?.trim()) body.append('patient_ref', patientRef.trim())
  if (files.ct) body.append('ct_hu_confirmed', String(ctHuConfirmed))
  const { data } = await apiClient.post<VolumetricAnalysisSummary>('/api/v1/uploads', body, {
    onUploadProgress: (event) => {
      if (event.total) onUploadProgress?.(Math.round((event.loaded / event.total) * 100))
    },
  })
  return data
}

export async function downloadArtifactBlob(url: string) {
  const { data } = await apiClient.get<Blob>(url, { responseType: 'blob' })
  return data
}

export async function runVolumetricAnalysis(analysisId: string, task: VolumetricTask = 'tumor') {
  const { data } = await apiClient.post<VolumetricAnalysisSummary>(
    `/api/v1/analyses/${encodeURIComponent(analysisId)}/run`,
    null,
    { params: { task } },
  )
  return data
}

export async function getVolumetricAnalysis(analysisId: string) {
  const { data } = await apiClient.get<VolumetricAnalysisSummary>(
    `/api/v1/analyses/${encodeURIComponent(analysisId)}`,
  )
  return data
}

export async function getVolumetricResults(analysisId: string) {
  const { data } = await apiClient.get<VolumetricAnalysisResults>(
    `/api/v1/analyses/${encodeURIComponent(analysisId)}/results`,
  )
  return data
}

export async function getVolumetricHistory(page = 1, pageSize = 20, task?: VolumetricTask, status?: VolumetricStatus) {
  const { data } = await apiClient.get<VolumetricHistoryResponse>('/api/v1/analyses', {
    params: { page, page_size: pageSize, ...(task ? { task } : {}), ...(status ? { status } : {}) },
  })
  return data
}

export async function deleteVolumetricAnalysis(analysisId: string) {
  await apiClient.delete(`/api/v1/analyses/${encodeURIComponent(analysisId)}`)
}

export interface SceneStructure {
  id: string
  category: 'anatomy' | 'tumor' | 'hemorrhage'
  label_id: number
  name: string
  hemisphere: string
  color: string
  default_opacity: number
  mesh_file: string
  mesh_url?: string
  mesh_format: 'glb'
  extractor?: string
  voxel_count: number
  volume_mm3: number
  volume_cm3: number
  surface_area_mm2: number
  centroid_ras_mm: [number, number, number]
  bbox_ras_mm: {
    min: [number, number, number]
    max: [number, number, number]
  }
  vertex_count: number
  face_count: number
}

export interface SceneManifest {
  analysis_id?: string
  schema_version: string
  coordinate_frame: 'RAS_mm'
  source_shape_xyz: [number, number, number]
  voxel_spacing_mm: [number, number, number]
  voxel_volume_mm3: number
  axis_codes: [string, string, string]
  source_affine: number[][]
  center_ras_mm: [number, number, number]
  bounding_box_ras_mm: {
    min: [number, number, number]
    max: [number, number, number]
  }
  total_vertices: number
  total_faces: number
  structures: SceneStructure[]
  clinical_status: string
}

export async function getVolumetricScene(analysisId: string) {
  const { data } = await apiClient.get<SceneManifest>(
    `/api/v1/analyses/${encodeURIComponent(analysisId)}/scene`,
  )
  return data
}

export async function fetchArtifactArrayBuffer(url: string, signal?: AbortSignal) {
  const { data } = await apiClient.get<ArrayBuffer>(url, {
    responseType: 'arraybuffer',
    signal,
  })
  return data
}

function extractResponseMessage(value: unknown): string | null {
  if (typeof value === 'string') {
    const trimmed = value.trim()
    if (!trimmed || trimmed.startsWith('<')) return null
    if (
      (trimmed.startsWith('{') && trimmed.endsWith('}')) ||
      (trimmed.startsWith('[') && trimmed.endsWith(']'))
    ) {
      try {
        const parsed: unknown = JSON.parse(trimmed)
        const nested = extractResponseMessage(parsed)
        if (nested) return nested
      } catch {
        // Plain text response, not JSON.
      }
    }
    return trimmed
  }
  if (Array.isArray(value)) {
    const messages = value
      .map((item) => extractResponseMessage(item))
      .filter((item): item is string => Boolean(item))
    return messages.length > 0 ? [...new Set(messages)].join(' ') : null
  }
  if (value && typeof value === 'object') {
    const record = value as Record<string, unknown>
    for (const key of ['detail', 'message', 'error', 'msg']) {
      const message = extractResponseMessage(record[key])
      if (message) return message
    }
  }
  return null
}

export function getApiErrorMessage(error: unknown): string {
  const errorRecord = error && typeof error === 'object'
    ? error as {
        isAxiosError?: boolean
        response?: { status?: number; data?: unknown }
        message?: string
        code?: string
        config?: { timeout?: number }
      }
    : null
  const response = errorRecord?.response
  const status = typeof response?.status === 'number' ? response.status : 0

  if (response && status > 0) {
    const detail = extractResponseMessage(response.data)
    if (detail) return detail
    const responseData = response.data as { status?: unknown; database?: unknown } | undefined
    if (status === 503 && typeof responseData?.database === 'string') {
      return `API health is degraded: database status is ${responseData.database}.`
    }
    if (status === 502 || status === 504) {
      return 'Backend API is unreachable (proxy error). Start the FastAPI server on port 8000 and retry.'
    }
    if (status === 401) return 'Authentication required: provide an X-API-Key.'
    if (status === 403) return 'The configured API key is invalid or inactive.'
    if (status === 413) return 'The upload exceeds the backend request-size or file-count limit.'
    if (status === 429) return 'Rate limit reached (30 requests per minute). Wait briefly, then retry.'
    return `Backend request failed with HTTP ${status}.`
  }

  if (errorRecord?.code === 'ECONNABORTED') {
    const seconds = Math.round((errorRecord.config?.timeout ?? 0) / 1000)
    return `Request timed out${seconds ? ` after ${seconds} seconds` : ''}. Check the backend and retry.`
  }
  if (axios.isAxiosError(error) || errorRecord?.isAxiosError === true) {
    return `Backend unreachable: ${errorRecord?.message || 'no response was received'}. Start the FastAPI server or verify VITE_API_URL and VITE_DEV_PROXY_TARGET.`
  }
  return error instanceof Error ? error.message : 'Unexpected API error.'
}
