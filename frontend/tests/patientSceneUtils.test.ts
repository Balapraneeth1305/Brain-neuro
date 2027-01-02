import assert from 'node:assert/strict'
import test from 'node:test'

import {
  effectiveStructureOpacity,
  getPatientCameraDistance,
  getSceneSpan,
  mapRasPointToThree,
  scaleStructureOpacity,
  shouldDimStructure,
  structureIsVisible,
  validatePatientSceneManifest,
} from '../src/utils/patientSceneUtils.ts'

const manifest = {
  analysis_id: 'analysis-a',
  center_ras_mm: [10, 20, 30] as [number, number, number],
  bounding_box_ras_mm: {
    min: [0, 10, 20] as [number, number, number],
    max: [100, 110, 60] as [number, number, number],
  },
  structures: [{ id: 'tumor-1' }],
}

test('accepts the scene for the current analysis and rejects mismatches', () => {
  assert.equal(validatePatientSceneManifest(manifest, 'analysis-a'), null)
  assert.match(
    validatePatientSceneManifest(manifest, 'analysis-b') ?? '',
    /analysis-a/,
  )
})

test('reports no structures distinctly', () => {
  const empty = { ...manifest, structures: [] }
  assert.equal(validatePatientSceneManifest(empty, 'analysis-a'), null)
})

test('preserves RAS physical dimensions and camera sizing', () => {
  assert.equal(getSceneSpan(manifest), 100)
  assert.equal(getPatientCameraDistance(manifest), 190)
})

test('maps RAS points with a rigid Y-up transform without scaling', () => {
  assert.deepEqual(
    mapRasPointToThree([110, 20, 50], [10, 20, 30]),
    [100, 20, 0],
  )
  assert.deepEqual(
    mapRasPointToThree([10, 120, 30], [10, 20, 30]),
    [0, 0, -100],
  )
})

test('scales structure opacity per category and never exceeds fully opaque', () => {
  assert.equal(scaleStructureOpacity(0.6, 'anatomy', 0.5, 1.0), 0.3)
  assert.equal(scaleStructureOpacity(0.6, 'tumor', 0.5, 1.5), 0.9)
  assert.equal(scaleStructureOpacity(0.8, 'hemorrhage', 1.0, 3.0), 1)
})

test('structure visibility defaults to visible unless explicitly toggled off', () => {
  assert.equal(structureIsVisible({}, 'tumor-4'), true)
  assert.equal(structureIsVisible({ 'tumor-4': true }, 'tumor-4'), true)
  assert.equal(structureIsVisible({ 'tumor-4': false }, 'tumor-4'), false)
})

test('selection dims only unselected anatomy, never abnormal regions', () => {
  assert.equal(shouldDimStructure('tumor-4', 'anatomy_0', 'anatomy'), true)
  assert.equal(shouldDimStructure('tumor-4', 'tumor_4', 'tumor'), false)
  assert.equal(shouldDimStructure(null, 'anatomy_0', 'anatomy'), false)
  assert.equal(shouldDimStructure('anatomy_0', 'anatomy_1', 'anatomy'), true)
})

test('effective opacity promotes selection and reduces dimmed anatomy', () => {
  // Selected abnormal region stays highly visible even at low opacity.
  assert.equal(
    effectiveStructureOpacity({ opacity: 0.3, selected: true, dimmed: false, isTumor: true }),
    0.96,
  )
  assert.equal(
    effectiveStructureOpacity({ opacity: 0.3, selected: true, dimmed: false, isTumor: false }),
    0.88,
  )
  assert.equal(
    effectiveStructureOpacity({ opacity: 0.5, selected: false, dimmed: true, isTumor: false }),
    0.14,
  )
  assert.equal(
    effectiveStructureOpacity({ opacity: 0.5, selected: false, dimmed: false, isTumor: false }),
    0.5,
  )
})
