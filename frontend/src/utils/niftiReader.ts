/**
 * Lightweight browser NIfTI-1 (.nii / .nii.gz) binary parser for orthogonal slice viewing.
 * Zero external dependencies — uses the native DecompressionStream API for gzip files.
 */

export interface ParsedNiftiVolume {
  dims: [number, number, number]
  spacing: [number, number, number]
  data: Float32Array
  min: number
  max: number
}

async function maybeDecompressGzip(buffer: ArrayBuffer): Promise<ArrayBuffer> {
  const view = new Uint8Array(buffer)
  if (view.length >= 2 && view[0] === 0x1f && view[1] === 0x8b) {
    if (typeof DecompressionStream === 'undefined') {
      throw new Error('This browser does not support native gzip decompression for .nii.gz preview.')
    }
    const stream = new Blob([buffer]).stream().pipeThrough(new DecompressionStream('gzip'))
    return new Response(stream).arrayBuffer()
  }
  return buffer
}

export async function parseNiftiBuffer(rawBuffer: ArrayBuffer): Promise<ParsedNiftiVolume> {
  const buffer = await maybeDecompressGzip(rawBuffer)
  if (buffer.byteLength < 352) {
    throw new Error('Buffer is too small to be a valid NIfTI-1 file.')
  }
  const view = new DataView(buffer)
  const sizeofLe = view.getInt32(0, true)
  const sizeofBe = view.getInt32(0, false)
  let littleEndian = true
  if (sizeofLe === 348) {
    littleEndian = true
  } else if (sizeofBe === 348) {
    littleEndian = false
  } else {
    throw new Error('Only NIfTI-1 files are supported for in-browser slice preview.')
  }

  const ndim = view.getInt16(40, littleEndian)
  const nx = view.getInt16(42, littleEndian)
  const ny = view.getInt16(44, littleEndian)
  const nz = ndim >= 3 ? view.getInt16(46, littleEndian) : 1
  if (nx < 1 || ny < 1 || nz < 1) {
    throw new Error(`Invalid NIfTI dimensions: ${nx}×${ny}×${nz}.`)
  }

  const datatype = view.getInt16(70, littleEndian)
  const voxOffset = Math.floor(view.getFloat32(108, littleEndian))
  const sclSlopeRaw = view.getFloat32(112, littleEndian)
  const sclInter = view.getFloat32(116, littleEndian)
  const sclSlope = sclSlopeRaw === 0 || !Number.isFinite(sclSlopeRaw) ? 1 : sclSlopeRaw
  const intercept = Number.isFinite(sclInter) ? sclInter : 0

  const dx = Math.abs(view.getFloat32(80, littleEndian)) || 1
  const dy = Math.abs(view.getFloat32(84, littleEndian)) || 1
  const dz = Math.abs(view.getFloat32(88, littleEndian)) || 1

  const count = nx * ny * nz
  const out = new Float32Array(count)
  let min = Infinity
  let max = -Infinity

  const bytes = new DataView(buffer, voxOffset)
  for (let i = 0; i < count; i += 1) {
    let raw = 0
    switch (datatype) {
      case 2: // uint8
        raw = bytes.getUint8(i)
        break
      case 4: // int16
        raw = bytes.getInt16(i * 2, littleEndian)
        break
      case 8: // int32
        raw = bytes.getInt32(i * 4, littleEndian)
        break
      case 16: // float32
        raw = bytes.getFloat32(i * 4, littleEndian)
        break
      case 64: // float64
        raw = bytes.getFloat64(i * 8, littleEndian)
        break
      case 256: // int8
        raw = bytes.getInt8(i)
        break
      case 512: // uint16
        raw = bytes.getUint16(i * 2, littleEndian)
        break
      case 768: // uint32
        raw = bytes.getUint32(i * 4, littleEndian)
        break
      default:
        throw new Error(`Unsupported NIfTI datatype code ${datatype} for slice preview.`)
    }
    const val = raw * sclSlope + intercept
    out[i] = val
    if (Number.isFinite(val)) {
      if (val < min) min = val
      if (val > max) max = val
    }
  }

  return {
    dims: [nx, ny, nz],
    spacing: [dx, dy, dz],
    data: out,
    min: Number.isFinite(min) ? min : 0,
    max: Number.isFinite(max) ? max : 1,
  }
}

export async function parseNiftiFile(file: File): Promise<ParsedNiftiVolume> {
  const buf = await file.arrayBuffer()
  return parseNiftiBuffer(buf)
}

/**
 * In-memory session cache holding the user's just-uploaded local MRI NIfTI files
 * (never saved to localStorage or sent anywhere beyond the configured FastAPI upload).
 */
const sessionMriFiles = new Map<string, Partial<Record<'T1' | 'T1ce' | 'T2' | 'FLAIR', File>>>()

export function cacheSessionMriFiles(
  analysisId: string,
  files: Partial<Record<'T1' | 'T1ce' | 'T2' | 'FLAIR', File>>,
) {
  sessionMriFiles.set(analysisId, files)
}

export function getSessionMriFiles(analysisId: string) {
  return sessionMriFiles.get(analysisId) ?? null
}

export function clearSessionMriFiles(analysisId: string) {
  sessionMriFiles.delete(analysisId)
}
