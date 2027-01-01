import assert from 'node:assert/strict'
import test from 'node:test'
import { gzipSync } from 'node:zlib'

import {
  parseNiftiBuffer,
  PreviewUnavailableError,
} from '../src/utils/niftiReader.ts'

function writeHeader1(
  datatype: number,
  datatypeBytes: number,
  values: number[],
  littleEndian = true,
  slope = 1,
  intercept = 0,
) {
  const buffer = new ArrayBuffer(352 + values.length * datatypeBytes)
  const bytes = new Uint8Array(buffer)
  const view = new DataView(buffer)

  view.setInt32(0, 348, littleEndian)
  bytes.set([110, 43, 49, 0], 344)
  view.setInt16(40, 3, littleEndian)
  view.setInt16(42, 2, littleEndian)
  view.setInt16(44, 2, littleEndian)
  view.setInt16(46, values.length === 4 ? 1 : 2, littleEndian)
  view.setInt16(70, datatype, littleEndian)
  view.setFloat32(80, 2, littleEndian)
  view.setFloat32(84, 3, littleEndian)
  view.setFloat32(88, 4, littleEndian)
  view.setFloat32(108, 352, littleEndian)
  view.setFloat32(112, slope, littleEndian)
  view.setFloat32(116, intercept, littleEndian)

  values.forEach((value, index) => {
    const offset = 352 + index * datatypeBytes
    if (datatype === 2) view.setUint8(offset, value)
    if (datatype === 4) view.setInt16(offset, value, littleEndian)
    if (datatype === 8) view.setInt32(offset, value, littleEndian)
    if (datatype === 16) view.setFloat32(offset, value, littleEndian)
    if (datatype === 64) view.setFloat64(offset, value, littleEndian)
    if (datatype === 256) view.setInt8(offset, value)
    if (datatype === 512) view.setUint16(offset, value, littleEndian)
    if (datatype === 768) view.setUint32(offset, value, littleEndian)
    if (datatype === 1024) view.setBigInt64(offset, BigInt(value), littleEndian)
    if (datatype === 1280) view.setBigUint64(offset, BigInt(value), littleEndian)
  })
  return buffer
}

function writeHeader2(datatype: number, datatypeBytes: number, values: number[]) {
  const buffer = new ArrayBuffer(540 + values.length * datatypeBytes)
  const bytes = new Uint8Array(buffer)
  const view = new DataView(buffer)

  view.setInt32(0, 540, true)
  bytes.set([110, 43, 50, 0, 13, 10, 26, 10], 4)
  view.setInt16(12, datatype, true)
  view.setBigInt64(16, 3n, true)
  view.setBigInt64(24, 2n, true)
  view.setBigInt64(32, 2n, true)
  view.setBigInt64(40, 2n, true)
  view.setFloat64(104, 0, true)
  view.setFloat64(112, 1.25, true)
  view.setFloat64(120, 2.5, true)
  view.setFloat64(128, 3.75, true)
  view.setBigInt64(168, 540n, true)
  view.setFloat64(176, 2, true)
  view.setFloat64(184, 10, true)

  values.forEach((value, index) => {
    const offset = 540 + index * datatypeBytes
    if (datatype === 16) view.setFloat32(offset, value, true)
    if (datatype === 64) view.setFloat64(offset, value, true)
  })
  return buffer
}

test('parses little-endian NIfTI-1 int16 data with scaling', async () => {
  const parsed = await parseNiftiBuffer(writeHeader1(4, 2, [1, 2, 3, 4, 5, 6, 7, 8], true, 0.5, 3))
  assert.equal(parsed.dims[0], 2)
  assert.equal(parsed.dims[1], 2)
  assert.equal(parsed.dims[2], 2)
  assert.deepEqual(parsed.spacing, [2, 3, 4])
  assert.deepEqual([...parsed.data], [3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7])
  assert.equal(parsed.min, 3.5)
  assert.equal(parsed.max, 7)
})

test('parses big-endian NIfTI-1 uint16 data', async () => {
  const parsed = await parseNiftiBuffer(writeHeader1(512, 2, [10, 20, 30, 40, 50, 60, 70, 80], false))
  assert.equal(parsed.max, 80)
  assert.equal(parsed.data[7], 80)
})

test('parses 64-bit signed and unsigned NIfTI-1 integer data', async () => {
  const signed = await parseNiftiBuffer(writeHeader1(1024, 8, [-4, -2, 0, 2, 4, 6, 8, 10]))
  assert.equal(signed.data[0], -4)
  assert.equal(signed.max, 10)

  const unsigned = await parseNiftiBuffer(writeHeader1(1280, 8, [1, 2, 3, 4, 5, 6, 7, 8]))
  assert.equal(unsigned.data[0], 1)
  assert.equal(unsigned.max, 8)
})

test('parses NIfTI-2 float64 data with scaling', async () => {
  const parsed = await parseNiftiBuffer(writeHeader2(64, 8, [1, 2, 3, 4, 5, 6, 7, 8]))
  assert.deepEqual(parsed.spacing, [1.25, 2.5, 3.75])
  assert.equal(parsed.data[0], 12)
  assert.equal(parsed.max, 26)
})

test('parses gzip-compressed NIfTI-1 data', async () => {
  const source = writeHeader1(16, 4, [1, 2, 3, 4, 5, 6, 7, 8])
  const compressed = gzipSync(new Uint8Array(source))
  const parsed = await parseNiftiBuffer(compressed.buffer.slice(compressed.byteOffset, compressed.byteOffset + compressed.byteLength))
  assert.deepEqual(parsed.dims, [2, 2, 2])
  assert.equal(parsed.data[0], 1)
})

test('rejects malformed and unsupported headers clearly', async () => {
  await assert.rejects(
    () => parseNiftiBuffer(new ArrayBuffer(64)),
    (error: unknown) => error instanceof PreviewUnavailableError && error.reason === 'header',
  )

  const unsupported = writeHeader1(32, 8, [1, 2, 3, 4, 5, 6, 7, 8])
  await assert.rejects(
    () => parseNiftiBuffer(unsupported),
    (error: unknown) => error instanceof PreviewUnavailableError && error.reason === 'datatype',
  )

  const truncated = writeHeader1(16, 4, [1, 2, 3, 4])
  await assert.rejects(
    () => parseNiftiBuffer(truncated.slice(0, 360)),
    (error: unknown) => error instanceof PreviewUnavailableError && error.reason === 'data',
  )
})
