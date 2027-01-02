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

export type StructureCategory = 'anatomy' | 'tumor' | 'hemorrhage'

/** Scale a structure's base opacity by the category-specific slider, capped at fully opaque. */
export function scaleStructureOpacity(
  baseOpacity: number,
  category: StructureCategory,
  anatomyScale: number,
  tumorScale: number,
): number {
  const scale = category === 'anatomy' ? anatomyScale : tumorScale
  return Math.min(1, baseOpacity * scale)
}

/** A structure is hidden only when explicitly toggled off; missing entries default to visible. */
export function structureIsVisible(
  visibleMap: Record<string, boolean>,
  structureId: string,
): boolean {
  return visibleMap[structureId] !== false
}

/** Non-selected anatomy dims so the selected region stands out; abnormal regions never dim. */
export function shouldDimStructure(
  selectedId: string | null,
  structureId: string,
  category: StructureCategory,
): boolean {
  return selectedId !== null && selectedId !== structureId && category === 'anatomy'
}

/** Effective render opacity: selection promotes visibility, dimming reduces it. */
export function effectiveStructureOpacity(options: {
  opacity: number
  selected: boolean
  dimmed: boolean
  isTumor: boolean
}): number {
  const { opacity, selected, dimmed, isTumor } = options
  if (selected) return Math.max(opacity, isTumor ? 0.96 : 0.88)
  if (dimmed) return opacity * 0.28
  return opacity
}
