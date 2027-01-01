/**
 * Browser NIfTI-1/NIfTI-2 parser for local orthogonal slice preview.
 * Uploading and server-side validation do not depend on this module succeeding.
 */

export interface ParsedNiftiVolume {
  dims: [number, number, number]
  spacing: [number, number, number]
  data: Float32Array
  min: number
  max: number
}

export class PreviewUnavailableError extends Error {
  readonly reason: 'gzip' | 'format' | 'datatype' | 'header' | 'data'

  constructor(reason: PreviewUnavailableError['reason'], message: string) {
    super(message)
    this.name = 'PreviewUnavailableError'
    this.reason = reason
  }
}

interface NiftiHeader {
  format: 'NIfTI-1' | 'NIfTI-2'
  littleEndian: boolean
  ndim: number
  dims: [number, number, number]
  datatype: number
  voxOffset: number
  slope: number
  intercept: number
  spacing: [number, number, number]
}

const SUPPORTED_DATATYPE_CODES = new Set([1, 2, 4, 8, 16, 64, 256, 512, 768, 1024, 1280])

function previewDatatypeName(datatype: number): string {
  const names: Record<number, string> = {
    1: 'binary',
    2: 'unsigned 8-bit',
    4: 'signed 16-bit',
    8: 'signed 32-bit',
    16: '32-bit float',
    64: '64-bit float',
    256: 'signed 8-bit',
    512: 'unsigned 16-bit',
    768: 'unsigned 32-bit',
    1024: 'signed 64-bit',
    1280: 'unsigned 64-bit',
  }
  return names[datatype] ?? `code ${datatype}`
}

function previewUnavailable(reason: PreviewUnavailableError['reason'], message: string): never {
  throw new PreviewUnavailableError(reason, message)
}

async function maybeDecompressGzip(buffer: ArrayBuffer): Promise<ArrayBuffer> {
  const view = new Uint8Array(buffer)
  if (view.length >= 2 && view[0] === 0x1f && view[1] === 0x8b) {
    if (typeof DecompressionStream === 'undefined') {
      previewUnavailable(
        'gzip',
        'NIfTI preview is unavailable because this browser does not support gzip decompression. Upload can still continue.',
      )
    }
    try {
      const stream = new Blob([buffer]).stream().pipeThrough(new DecompressionStream('gzip'))
      return await new Response(stream).arrayBuffer()
    } catch {
      previewUnavailable('gzip', 'NIfTI preview is unavailable because the gzip volume could not be decompressed.')
    }
  }
  return buffer
}

function readHeader(buffer: ArrayBuffer): NiftiHeader {
  if (buffer.byteLength < 352) {
    previewUnavailable('header', 'NIfTI preview is unavailable: the file is too small to contain a valid header.')
  }

  const view = new DataView(buffer)
  const sizeLe = view.getInt32(0, true)
  const sizeBe = view.getInt32(0, false)

  let format: NiftiHeader['format']
  let littleEndian: boolean
  if (sizeLe === 348 || sizeBe === 348) {
    littleEndian = sizeLe === 348
    format = 'NIfTI-1'
  } else if (sizeLe === 540 || sizeBe === 540) {
    littleEndian = sizeLe === 540
    format = 'NIfTI-2'
  } else {
    previewUnavailable('format', 'NIfTI preview is unavailable: unsupported or malformed NIfTI header.')
  }

  const magicOffset = format === 'NIfTI-1' ? 344 : 4
  const magicLength = format === 'NIfTI-1' ? 4 : 8
  const magicBytes = new Uint8Array(buffer, magicOffset, magicLength)
  const magicText = String.fromCharCode(...magicBytes)
  const nifti1Magic = format === 'NIfTI-1' && (magicText === 'n+1\0' || magicText === 'ni1\0')
  const nifti2Magic = format === 'NIfTI-2' && (
    magicText === 'n+2\0\r\n\u001a\n' || magicText === 'ni2\0\r\n\u001a\n'
  )
  if (!nifti1Magic && !nifti2Magic) {
    previewUnavailable('header', 'NIfTI preview is unavailable: invalid NIfTI magic header.')
  }

  const readInt16 = (offset: number) => view.getInt16(offset, littleEndian)
  const readInt64 = (offset: number) => Number(view.getBigInt64(offset, littleEndian))
  const readFloat32 = (offset: number) => view.getFloat32(offset, littleEndian)
  const readFloat64 = (offset: number) => view.getFloat64(offset, littleEndian)

  const ndim = format === 'NIfTI-1' ? readInt16(40) : readInt64(16)
  if (!Number.isSafeInteger(ndim) || ndim !== 3) {
    previewUnavailable(
      'format',
      `NIfTI preview is unavailable: expected a 3D volume, got ${ndim}D data.`,
    )
  }

  const dims: [number, number, number] = [0, 0, 0]
  for (let axis = 0; axis < 3; axis += 1) {
    const dimension = format === 'NIfTI-1'
      ? readInt16(42 + axis * 2)
      : readInt64(16 + (axis + 1) * 8)
    if (!Number.isSafeInteger(dimension) || dimension < 1) {
      previewUnavailable('header', `NIfTI preview is unavailable: invalid dimension ${dimension}.`)
    }
    if (dimension > 1024) {
      previewUnavailable('header', `NIfTI preview is unavailable: dimension ${dimension} exceeds the preview limit.`)
    }
    dims[axis] = dimension
  }

  const datatype = format === 'NIfTI-1' ? readInt16(70) : readInt16(12)
  if (!SUPPORTED_DATATYPE_CODES.has(datatype)) {
    previewUnavailable(
      'datatype',
      `NIfTI preview is unavailable for ${previewDatatypeName(datatype)} voxel data. Upload can still continue.`,
    )
  }

  const voxOffset = format === 'NIfTI-1'
    ? readFloat32(108)
    : Number(readInt64(168))
  if (!Number.isFinite(voxOffset) || !Number.isSafeInteger(voxOffset) || voxOffset < (format === 'NIfTI-1' ? 352 : 540)) {
    previewUnavailable('header', 'NIfTI preview is unavailable: invalid voxel data offset.')
  }

  const slopeRaw = format === 'NIfTI-1' ? readFloat32(112) : readFloat64(176)
  const interceptRaw = format === 'NIfTI-1' ? readFloat32(116) : readFloat64(184)
  if (!Number.isFinite(slopeRaw) || !Number.isFinite(interceptRaw)) {
    previewUnavailable('header', 'NIfTI preview is unavailable: invalid scale or intercept values.')
  }
  const slope = slopeRaw === 0 ? 1 : slopeRaw
  const intercept = interceptRaw

  const spacing: [number, number, number] = [0, 0, 0]
  for (let axis = 0; axis < 3; axis += 1) {
    const value = format === 'NIfTI-1'
      ? readFloat32(80 + axis * 4)
      : readFloat64(104 + (axis + 1) * 8)
    spacing[axis] = Number.isFinite(value) && value > 0 ? Math.abs(value) : 1
  }

  return { format, littleEndian, ndim, dims, datatype, voxOffset, slope, intercept, spacing }
}

function datatypeSize(datatype: number): number {
  switch (datatype) {
    case 1: return 0
    case 2:
    case 256: return 1
    case 4:
    case 512: return 2
    case 8:
    case 16:
    case 768: return 4
    case 64:
    case 1024:
    case 1280: return 8
    default: return 0
  }
}

export async function parseNiftiBuffer(rawBuffer: ArrayBuffer): Promise<ParsedNiftiVolume> {
  const buffer = await maybeDecompressGzip(rawBuffer)
  const header = readHeader(buffer)
  const [nx, ny, nz] = header.dims
  const count = nx * ny * nz
  if (!Number.isSafeInteger(count) || count > 1024 ** 3) {
    previewUnavailable('header', 'NIfTI preview is unavailable: volume is too large for browser preview.')
  }

  const bytesPerVoxel = datatypeSize(header.datatype)
  if (header.datatype === 1) {
    previewUnavailable(
      'datatype',
      'NIfTI preview is unavailable for packed binary voxel data. Upload can still continue.',
    )
  }
  const requiredBytes = header.voxOffset + count * bytesPerVoxel
  if (requiredBytes > buffer.byteLength) {
    previewUnavailable('data', 'NIfTI preview is unavailable: the voxel payload is truncated.')
  }

  const view = new DataView(buffer)
  const out = new Float32Array(count)
  let min = Infinity
  let max = -Infinity
  for (let i = 0; i < count; i += 1) {
    const offset = header.voxOffset + i * bytesPerVoxel
    let raw = 0
    switch (header.datatype) {
      case 2: // uint8
        raw = view.getUint8(offset)
        break
      case 4: // int16
        raw = view.getInt16(offset, header.littleEndian)
        break
      case 8: // int32
        raw = view.getInt32(offset, header.littleEndian)
        break
      case 16: // float32
        raw = view.getFloat32(offset, header.littleEndian)
        break
      case 64: // float64
        raw = view.getFloat64(offset, header.littleEndian)
        break
      case 256: // int8
        raw = view.getInt8(offset)
        break
      case 512: // uint16
        raw = view.getUint16(offset, header.littleEndian)
        break
      case 768: // uint32
        raw = view.getUint32(offset, header.littleEndian)
        break
      case 1024: // int64
        raw = Number(view.getBigInt64(offset, header.littleEndian))
        break
      case 1280: // uint64
        raw = Number(view.getBigUint64(offset, header.littleEndian))
        break
      default:
        previewUnavailable(
          'datatype',
          `NIfTI preview is unavailable for ${previewDatatypeName(header.datatype)} voxel data. Upload can still continue.`,
        )
    }
    const val = raw * header.slope + header.intercept
    out[i] = val
    if (Number.isFinite(val)) {
      if (val < min) min = val
      if (val > max) max = val
    }
  }

  return {
    dims: [nx, ny, nz],
    spacing: header.spacing,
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
