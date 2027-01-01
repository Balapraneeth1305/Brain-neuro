import assert from 'node:assert/strict'
import test from 'node:test'

import {
  getPatientCameraDistance,
  getSceneSpan,
  mapRasPointToThree,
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
