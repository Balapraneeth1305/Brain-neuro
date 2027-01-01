export type RasPoint = [number, number, number]

export interface PatientSceneBounds {
  center_ras_mm: RasPoint
  bounding_box_ras_mm: {
    min: RasPoint
    max: RasPoint
  }
}

export function validatePatientSceneManifest(
  manifest: PatientSceneBounds & { analysis_id?: string; structures?: unknown[] },
  analysisId?: string,
): string | null {
  if (analysisId && manifest.analysis_id && manifest.analysis_id !== analysisId) {
    return `The scene belongs to analysis ${manifest.analysis_id}, not ${analysisId}.`
  }
  if (!Array.isArray(manifest.structures)) return 'The scene manifest does not contain a structures list.'
  return null
}

export function getSceneSpan(manifest: PatientSceneBounds): number {
  const { min, max } = manifest.bounding_box_ras_mm
  return Math.max(
    max[0] - min[0],
    max[1] - min[1],
    max[2] - min[2],
    20,
  )
}

export function getPatientCameraDistance(manifest: PatientSceneBounds): number {
  return getSceneSpan(manifest) * 1.9
}

export function mapRasPointToThree(point: RasPoint, center: RasPoint): RasPoint {
  // Rigid RAS -> Three Y-up mapping. No scaling or dimensional stretching.
  const z = -(point[1] - center[1])
  return [
    point[0] - center[0],
    point[2] - center[2],
    z === 0 ? 0 : z,
  ]
}
