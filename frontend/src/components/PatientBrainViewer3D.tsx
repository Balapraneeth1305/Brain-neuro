import { Canvas } from '@react-three/fiber'
import { GizmoHelper, GizmoViewport, OrbitControls } from '@react-three/drei'
import { Component, useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { Eye, EyeOff, RotateCcw, Search } from 'lucide-react'
import * as THREE from 'three'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import type { ThreeEvent } from '@react-three/fiber'
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib'
import { NiftiSliceViewer } from './NiftiSliceViewer'
import {
  getPatientCameraDistance,
  getSceneSpan,
  effectiveStructureOpacity,
  shouldDimStructure,
  scaleStructureOpacity,
  structureIsVisible,
  validatePatientSceneManifest,
} from '../utils/patientSceneUtils'
import {
  fetchArtifactArrayBuffer,
  getApiErrorMessage,
  getVolumetricScene,
  getVolumetricResults,
  type SceneManifest,
  type SceneStructure,
} from '../api/client'

interface PatientBrainViewer3DProps {
  /** Load scene manifest directly from backend GET /api/v1/analyses/{id}/scene */
  analysisId?: string
  /** Optional pre-fetched manifest (skips manifest fetch when provided) */
  manifest?: SceneManifest | null
  /** Optional custom authenticated mesh loader override */
  loadMeshBuffer?: (structure: SceneStructure, signal: AbortSignal) => Promise<ArrayBuffer>
  className?: string
}

type LoadedGeometryMap = Record<string, THREE.BufferGeometry>

const LOAD_CONCURRENCY = 4

function isWebGlAvailable(): boolean {
  try {
    const canvas = document.createElement('canvas')
    return Boolean(
      window.WebGLRenderingContext &&
      (canvas.getContext('webgl2') || canvas.getContext('webgl')),
    )
  } catch {
    return false
  }
}

function parseGlbFirstGeometry(loader: GLTFLoader, buffer: ArrayBuffer): Promise<THREE.BufferGeometry> {
  return new Promise((resolve, reject) => {
    loader.parse(
      buffer,
      '',
      (gltf) => {
        let extracted: THREE.BufferGeometry | null = null
        gltf.scene.traverse((child) => {
          if (!extracted && child instanceof THREE.Mesh && child.geometry instanceof THREE.BufferGeometry) {
            extracted = child.geometry.clone()
          }
          if (child instanceof THREE.Mesh) {
            child.geometry.dispose()
            const mat = child.material
            if (Array.isArray(mat)) mat.forEach((m) => m.dispose())
            else mat.dispose()
          }
        })
        if (extracted) {
          resolve(extracted)
        } else {
          reject(new Error('GLB mesh did not contain any triangle geometry.'))
        }
      },
      (err) => reject(err instanceof Error ? err : new Error(String(err))),
    )
  })
}

function StructureMesh({
  structure,
  geometry,
  selected,
  dimmed,
  opacity,
  wireframe,
  onSelect,
}: {
  structure: SceneStructure
  geometry: THREE.BufferGeometry
  selected: boolean
  dimmed: boolean
  opacity: number
  wireframe: boolean
  onSelect: (id: string) => void
}) {
  const isTumor = structure.category !== 'anatomy'
  const effectiveOpacity = effectiveStructureOpacity({ opacity, selected, dimmed, isTumor })
  const transparent = effectiveOpacity < 0.999

  return (
    <mesh
      name={structure.id}
      geometry={geometry}
      renderOrder={isTumor ? 2 : 1}
      onClick={(event: ThreeEvent<MouseEvent>) => {
        event.stopPropagation()
        onSelect(structure.id)
      }}
    >
      <meshPhysicalMaterial
        color={structure.color}
        emissive={selected ? structure.color : isTumor ? structure.color : '#000000'}
        emissiveIntensity={selected ? 0.35 : isTumor ? 0.14 : 0}
        roughness={isTumor ? 0.28 : 0.48}
        metalness={isTumor ? 0.08 : 0.04}
        transparent={transparent}
        opacity={effectiveOpacity}
        depthWrite={!transparent || isTumor}
        wireframe={wireframe}
        side={THREE.DoubleSide}
      />
    </mesh>
  )
}

function PatientScene({
  manifest,
  geometries,
  visibleMap,
  opacityOverrides,
  selectedId,
  anatomyOpacityScale,
  tumorOpacityScale,
  wireframe,
  autoRotate,
  showAxes,
  onSelect,
  onClearSelection,
  controlsRef,
}: {
  manifest: SceneManifest
  geometries: LoadedGeometryMap
  visibleMap: Record<string, boolean>
  opacityOverrides: Record<string, number>
  selectedId: string | null
  anatomyOpacityScale: number
  tumorOpacityScale: number
  wireframe: boolean
  autoRotate: boolean
  showAxes: boolean
  onSelect: (id: string) => void
  onClearSelection: () => void
  controlsRef: React.RefObject<OrbitControlsImpl | null>
}) {
  // Exact rigid translation into shared scene center (1 unit = 1 mm; ZERO scaling/stretching).
  const [cx, cy, cz] = manifest.center_ras_mm
  const span = useMemo(() => {
    return getSceneSpan(manifest)
  }, [manifest])

  return (
    <>
      <color attach="background" args={['#0d1526']} />
      <ambientLight intensity={0.95} />
      <directionalLight position={[span * 1.5, span * 2.0, span * 1.8]} intensity={1.7} color="#ffffff" />
      <directionalLight position={[-span * 1.4, -span * 0.8, -span * 1.2]} intensity={0.7} color="#9bc4ff" />

      <mesh visible={false} onClick={onClearSelection}>
        <sphereGeometry args={[span * 5, 8, 8]} />
        <meshBasicMaterial />
      </mesh>

      {/*
        Rigid rotation mapping NIfTI RAS (+X=Right, +Y=Anterior, +Z=Superior)
        into Three.js right-handed Y-up (+X=Right, +Y=Superior, -Z=Anterior).
        det = +1 — exact orientation, zero distortion, exact 1:1 mm alignment.
      */}
      <group rotation={[-Math.PI / 2, 0, 0]} onPointerMissed={onClearSelection}>
        <group position={[-cx, -cy, -cz]}>
          {manifest.structures.map((structure) => {
            const geometry = geometries[structure.id]
            if (!geometry || !structureIsVisible(visibleMap, structure.id)) return null
            const baseOpacity = opacityOverrides[structure.id] ?? structure.default_opacity
            const scaledOpacity = scaleStructureOpacity(
              baseOpacity,
              structure.category,
              anatomyOpacityScale,
              tumorOpacityScale,
            )
            return (
              <StructureMesh
                key={structure.id}
                structure={structure}
                geometry={geometry}
                selected={selectedId === structure.id}
                dimmed={shouldDimStructure(selectedId, structure.id, structure.category)}
                opacity={scaledOpacity}
                wireframe={wireframe}
                onSelect={onSelect}
              />
            )
          })}
        </group>
      </group>

      {showAxes && (
        <GizmoHelper alignment="bottom-right" margin={[72, 72]}>
          <GizmoViewport axisColors={['#ef4444', '#3b82f6', '#22c55e']} labelColor="#e2e8f0" />
        </GizmoHelper>
      )}

      <OrbitControls
        ref={controlsRef}
        enableDamping
        enableRotate
        enableZoom
        enablePan
        autoRotate={autoRotate}
        autoRotateSpeed={0.5}
        minDistance={span * 0.25}
        maxDistance={span * 5.0}
      />
    </>
  )
}

interface ViewerErrorBoundaryState {
  hasError: boolean
  message: string
}

class ViewerErrorBoundary extends Component<{ children: ReactNode }, ViewerErrorBoundaryState> {
  state: ViewerErrorBoundaryState = { hasError: false, message: '' }

  static getDerivedStateFromError(error: unknown): ViewerErrorBoundaryState {
    return {
      hasError: true,
      message: error instanceof Error ? error.message : 'WebGL 3D renderer failed to initialize.',
    }
  }

  render() {
    if (this.state.hasError) {
      return (
        <div
          role="alert"
          style={{
            height: '100%',
            display: 'grid',
            placeItems: 'center',
            padding: '24px',
            color: '#f8fafc',
            textAlign: 'center',
            fontSize: '13px',
          }}
        >
          <div>
            <strong>3D viewer unavailable</strong>
            <p style={{ color: '#cbd5e1', marginTop: '6px' }}>{this.state.message}</p>
          </div>
        </div>
      )
    }
    return this.props.children
  }
}

export function PatientBrainViewer3D({
  analysisId,
  manifest: externalManifest = null,
  loadMeshBuffer,
  className = '',
}: PatientBrainViewer3DProps) {
  const controlsRef = useRef<OrbitControlsImpl>(null)
  const geometriesRef = useRef<LoadedGeometryMap>({})

  const [manifest, setManifest] = useState<SceneManifest | null>(externalManifest)
  const [geometries, setGeometries] = useState<LoadedGeometryMap>({})
  const [loadingManifest, setLoadingManifest] = useState(false)
  const [loadedCount, setLoadedCount] = useState(0)
  const [error, setError] = useState<string | null>(null)

  const [visibleMap, setVisibleMap] = useState<Record<string, boolean>>({})
  const [opacityOverrides, setOpacityOverrides] = useState<Record<string, number>>({})
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [anatomyOpacityScale, setAnatomyOpacityScale] = useState(1.0)
  const [tumorOpacityScale, setTumorOpacityScale] = useState(1.0)
  const [wireframe, setWireframe] = useState(false)
  const [autoRotate, setAutoRotate] = useState(false)
  const [showAxes, setShowAxes] = useState(true)
  const [webglLost, setWebglLost] = useState(false)
  const [webglAvailable] = useState(isWebGlAvailable)
  const [tumorMaskUrl, setTumorMaskUrl] = useState<string | undefined>()
  const [anatomyMaskUrl, setAnatomyMaskUrl] = useState<string | undefined>()
  const [filterText, setFilterText] = useState('')
  const [categoryFilter, setCategoryFilter] = useState<'all' | 'anatomy' | 'tumor' | 'hemorrhage'>('all')

  // Sync external manifest if supplied.
  useEffect(() => {
    if (externalManifest) {
      const manifestError = validatePatientSceneManifest(externalManifest, analysisId)
      if (manifestError) {
        setManifest(null)
        setError(manifestError)
        return
      }
      setManifest(externalManifest)
      setError(null)
      setGeometries({})
      setLoadedCount(0)
    }
  }, [externalManifest, analysisId])

  // Fetch scene manifest from backend when only analysisId is provided.
  useEffect(() => {
    if (externalManifest || !analysisId) return
    let cancelled = false
    setManifest(null)
    setGeometries({})
    setLoadedCount(0)
    setLoadingManifest(true)
    setError(null)
    getVolumetricScene(analysisId)
      .then((data) => {
        if (!cancelled) setManifest(data)
      })
      .catch((err) => {
        if (!cancelled) setError(getApiErrorMessage(err))
      })
      .finally(() => {
        if (!cancelled) setLoadingManifest(false)
      })
    return () => {
      cancelled = true
    }
  }, [analysisId, externalManifest])

  useEffect(() => {
    if (!analysisId) {
      setTumorMaskUrl(undefined)
      setAnatomyMaskUrl(undefined)
      return
    }
    const controller = new AbortController()
    setTumorMaskUrl(undefined)
    setAnatomyMaskUrl(undefined)
    getVolumetricResults(analysisId)
      .then((data) => {
        if (controller.signal.aborted) return
        setTumorMaskUrl(data.artifacts.tumor_mask)
        setAnatomyMaskUrl(data.artifacts.anatomy_mask)
      })
      .catch(() => {
        // Slice fallback still works with locally cached MRI if mask fetch is unavailable.
      })
    return () => controller.abort()
  }, [analysisId])

  // Progressive concurrent GLB mesh loading with tumor-first priority and GPU disposal.
  useEffect(() => {
    Object.values(geometriesRef.current).forEach((geo) => geo.dispose())
    geometriesRef.current = {}
    setGeometries({})
    setLoadedCount(0)
    setSelectedId(null)

    if (!manifest || manifest.structures.length === 0) return

    const controller = new AbortController()
    const loader = new GLTFLoader()
    const initialVisible: Record<string, boolean> = {}
    manifest.structures.forEach((s) => {
      initialVisible[s.id] = true
    })
    setVisibleMap(initialVisible)

    // Prioritize tumour structures so lesion renders first.
    const queue = [
      ...manifest.structures.filter((s) => s.category === 'tumor'),
      ...manifest.structures.filter((s) => s.category === 'hemorrhage'),
      ...manifest.structures.filter((s) => s.category === 'anatomy'),
    ]
    let nextIndex = 0
    let doneCount = 0

    async function worker() {
      while (nextIndex < queue.length && !controller.signal.aborted) {
        const structure = queue[nextIndex]
        nextIndex += 1
        try {
          let buffer: ArrayBuffer
          if (loadMeshBuffer) {
            buffer = await loadMeshBuffer(structure, controller.signal)
          } else if (structure.mesh_url) {
            buffer = await fetchArtifactArrayBuffer(structure.mesh_url, controller.signal)
          } else {
            throw new Error(`No mesh URL available for ${structure.name}.`)
          }
          if (controller.signal.aborted) return
          const geometry = await parseGlbFirstGeometry(loader, buffer)
          if (controller.signal.aborted) {
            geometry.dispose()
            return
          }
          geometriesRef.current[structure.id] = geometry
          setGeometries((prev) => ({ ...prev, [structure.id]: geometry }))
        } catch (err) {
          if (!controller.signal.aborted) {
            setError(getApiErrorMessage(err))
          }
        } finally {
          doneCount += 1
          if (!controller.signal.aborted) setLoadedCount(doneCount)
        }
      }
    }

    const workers = Array.from({ length: Math.min(LOAD_CONCURRENCY, queue.length) }, () => worker())
    void Promise.all(workers)

    return () => {
      controller.abort()
      Object.values(geometriesRef.current).forEach((geo) => geo.dispose())
      geometriesRef.current = {}
    }
  }, [manifest, loadMeshBuffer])

  const cameraDistance = useMemo(() => {
    return manifest ? getPatientCameraDistance(manifest) : 220
  }, [manifest])

  const selectedStructure = useMemo(
    () => manifest?.structures.find((s) => s.id === selectedId) ?? null,
    [manifest, selectedId],
  )

  const filteredStructures = useMemo(() => {
    if (!manifest) return []
    const needle = filterText.trim().toLowerCase()
    return manifest.structures.filter((s) => {
      if (categoryFilter !== 'all' && s.category !== categoryFilter) return false
      if (needle && !s.name.toLowerCase().includes(needle) && !String(s.label_id).includes(needle)) {
        return false
      }
      return true
    })
  }, [manifest, filterText, categoryFilter])

  const toggleStructure = useCallback((id: string) => {
    setVisibleMap((prev) => ({ ...prev, [id]: prev[id] === false }))
  }, [])

  const setCategoryVisibility = useCallback(
    (category: 'anatomy' | 'tumor' | 'hemorrhage', visible: boolean) => {
      if (!manifest) return
      setVisibleMap((prev) => {
        const next = { ...prev }
        manifest.structures.forEach((s) => {
          if (s.category === category) next[s.id] = visible
        })
        return next
      })
    },
    [manifest],
  )

  const totalStructures = manifest?.structures.length ?? 0

  if (loadingManifest) {
    return (
      <div className={`patient-brain-viewer ${className}`}>
        <div className="patient-viewer-empty">Loading patient 3D scene manifest...</div>
      </div>
    )
  }

  if (!manifest) {
    return (
      <div className={`patient-brain-viewer ${className}`}>
        <div className="patient-viewer-empty">
          {error ?? 'No patient-specific 3D reconstruction available yet. Upload and analyze a 3D NIfTI scan.'}
        </div>
      </div>
    )
  }

  if (!webglAvailable) {
    return (
      <div className={`patient-brain-viewer ${className}`}>
        <div className="patient-viewer-empty" role="status">
          <strong>Patient-specific 3D preview unavailable</strong>
          <p>WebGL is unavailable in this browser. No illustrative landing-page graphic is being substituted.</p>
          {analysisId && (
            <NiftiSliceViewer
              analysisId={analysisId}
              tumorMaskUrl={tumorMaskUrl}
              anatomyMaskUrl={anatomyMaskUrl}
            />
          )}
        </div>
      </div>
    )
  }

  if (manifest.structures.length === 0) {
    return (
      <div className={`patient-brain-viewer ${className}`}>
        <div className="patient-viewer-empty" role="status">
          <strong>No reconstructed structures returned</strong>
          <p>The current analysis completed without generated tumor or anatomy meshes. No 3D illustration will be shown.</p>
          {analysisId && (
            <NiftiSliceViewer analysisId={analysisId} />
          )}
        </div>
      </div>
    )
  }

  return (
    <section
      className={`patient-brain-viewer ${className}`}
      style={{
        display: 'grid',
        gridTemplateColumns: 'minmax(0, 1fr) 310px',
        gap: '14px',
        width: '100%',
      }}
    >
      <div style={{ display: 'flex', flexDirection: 'column', gap: '10px', minWidth: 0 }}>
        <div
          style={{
            position: 'relative',
            height: '520px',
            borderRadius: '12px',
            overflow: 'hidden',
            background: '#0d1526',
            border: '1px solid rgba(148,163,184,0.2)',
          }}
        >
          <ViewerErrorBoundary>
            <Canvas
              camera={{ position: [cameraDistance * 0.75, cameraDistance * 0.45, cameraDistance * 0.9], fov: 40, near: 0.5, far: cameraDistance * 20 }}
              dpr={[1, 2]}
              gl={{ antialias: true, preserveDrawingBuffer: true }}
              onCreated={({ gl }) => {
                gl.domElement.addEventListener('webglcontextlost', (event) => {
                  event.preventDefault()
                  setWebglLost(true)
                })
                gl.domElement.addEventListener('webglcontextrestored', () => {
                  setWebglLost(false)
                })
              }}
            >
              <PatientScene
                manifest={manifest}
                geometries={geometries}
                visibleMap={visibleMap}
                opacityOverrides={opacityOverrides}
                selectedId={selectedId}
                anatomyOpacityScale={anatomyOpacityScale}
                tumorOpacityScale={tumorOpacityScale}
                wireframe={wireframe}
                autoRotate={autoRotate}
                showAxes={showAxes}
                onSelect={setSelectedId}
                onClearSelection={() => setSelectedId(null)}
                controlsRef={controlsRef}
              />
            </Canvas>
          </ViewerErrorBoundary>
          {webglLost && (
            <div
              role="alert"
              style={{
                position: 'absolute',
                inset: 0,
                display: 'grid',
                placeItems: 'center',
                background: 'rgba(13, 21, 38, 0.92)',
                color: '#f8fafc',
                fontSize: '13px',
                textAlign: 'center',
                padding: '20px',
              }}
            >
              <div>
                <strong>WebGL rendering context was lost</strong>
                <p>Refresh or reset the tab to restore the 3D view.</p>
                {analysisId && (
                  <NiftiSliceViewer
                    analysisId={analysisId}
                    tumorMaskUrl={tumorMaskUrl}
                    anatomyMaskUrl={anatomyMaskUrl}
                  />
                )}
              </div>
            </div>
          )}

          {/* Geometry metadata badge */}
          <div
            style={{
              position: 'absolute',
              top: '12px',
              left: '12px',
              padding: '6px 10px',
              borderRadius: '8px',
              background: 'rgba(15, 23, 42, 0.78)',
              color: '#e2e8f0',
              fontSize: '11px',
              backdropFilter: 'blur(6px)',
            }}
          >
            RAS mm · Spacing {manifest.voxel_spacing_mm.map((v) => v.toFixed(2)).join(' × ')} mm · Orientation{' '}
            {manifest.axis_codes.join('')}
          </div>

          {loadedCount < totalStructures && (
            <div
              style={{
                position: 'absolute',
                bottom: '12px',
                left: '12px',
                padding: '6px 10px',
                borderRadius: '8px',
                background: 'rgba(15, 23, 42, 0.85)',
                color: '#cbd5e1',
                fontSize: '12px',
              }}
            >
              Loading patient meshes: {loadedCount} / {totalStructures}
            </div>
          )}

          {loadedCount === totalStructures && Object.keys(geometries).length === 0 && (
            <div
              role="status"
              style={{
                position: 'absolute',
                inset: 0,
                display: 'grid',
                placeItems: 'center',
                background: 'rgba(13, 21, 38, 0.92)',
                color: '#f8fafc',
                textAlign: 'center',
                padding: '20px',
              }}
            >
              <div>
                <strong>No patient meshes could be loaded</strong>
                <p>The current analysis manifest is available, but no generated mask mesh was returned.</p>
              </div>
            </div>
          )}

          {error && (
            <div
              style={{
                position: 'absolute',
                bottom: '12px',
                right: '12px',
                padding: '6px 10px',
                borderRadius: '8px',
                background: 'rgba(153, 27, 27, 0.9)',
                color: '#fef2f2',
                fontSize: '12px',
                maxWidth: '300px',
              }}
            >
              {error}
            </div>
          )}
        </div>

        {/* Viewer controls */}
        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'center',
            gap: '14px',
            fontSize: '12px',
            padding: '8px 12px',
            borderRadius: '10px',
            background: 'var(--surface)',
            border: '1px solid var(--line)',
          }}
        >
          <label style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
            Anatomy
            <input
              type="range"
              min={0.1}
              max={1.5}
              step={0.05}
              value={anatomyOpacityScale}
              onChange={(e) => setAnatomyOpacityScale(Number(e.target.value))}
            />
          </label>
          <label style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
            Tumour
            <input
              type="range"
              min={0.1}
              max={1.5}
              step={0.05}
              value={tumorOpacityScale}
              onChange={(e) => setTumorOpacityScale(Number(e.target.value))}
            />
          </label>
          <label style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
            <input type="checkbox" checked={wireframe} onChange={(e) => setWireframe(e.target.checked)} />
            Wireframe
          </label>
          <label style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
            <input type="checkbox" checked={showAxes} onChange={(e) => setShowAxes(e.target.checked)} />
            RAS Axes
          </label>
          <label style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
            <input type="checkbox" checked={autoRotate} onChange={(e) => setAutoRotate(e.target.checked)} />
            Auto-rotate
          </label>
          <button
            type="button"
            onClick={() => controlsRef.current?.reset()}
            title="Reset 3D camera"
            style={{ marginLeft: 'auto', display: 'inline-flex', alignItems: 'center', gap: '4px', cursor: 'pointer' }}
          >
            <RotateCcw size={14} /> Reset
          </button>
        </div>

        <p style={{ margin: 0, fontSize: '11px', color: 'var(--muted)' }}>
          {manifest.clinical_status} ({manifest.total_vertices.toLocaleString()} vertices ·{' '}
          {manifest.total_faces.toLocaleString()} triangles)
        </p>
      </div>

      {/* Structure selector & measurements panel */}
      <aside
        style={{
          display: 'flex',
          flexDirection: 'column',
          gap: '10px',
          maxHeight: '610px',
          border: '1px solid var(--line)',
          borderRadius: '12px',
          padding: '12px',
          background: 'var(--surface)',
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <strong style={{ fontSize: '14px' }}>Structures ({manifest.structures.length})</strong>
          <div style={{ display: 'flex', gap: '6px', fontSize: '11px' }}>
            <button type="button" onClick={() => setCategoryVisibility('anatomy', true)}>All Anat</button>
            <button type="button" onClick={() => setCategoryVisibility('anatomy', false)}>Hide Anat</button>
          </div>
        </div>

        {/* Selected region measurements */}
        {selectedStructure && (
          <div
            style={{
              padding: '10px',
              borderRadius: '8px',
              background: '#202e43',
              borderLeft: `4px solid ${selectedStructure.color}`,
              fontSize: '12px',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <strong>{selectedStructure.name}</strong>
              <button type="button" onClick={() => setSelectedId(null)} aria-label="Clear selection">×</button>
            </div>
            <div style={{ color: 'var(--muted)', marginTop: '4px', lineHeight: 1.5 }}>
              <div>Category: <b>{selectedStructure.category === 'tumor' ? 'Tumour' : selectedStructure.category === 'hemorrhage' ? 'Haemorrhage' : 'Anatomy'}</b> (ID {selectedStructure.label_id})</div>
              <div>Volume: <b>{selectedStructure.volume_cm3.toFixed(3)} cm³</b> ({selectedStructure.volume_mm3.toFixed(1)} mm³)</div>
              <div>Surface area: <b>{selectedStructure.surface_area_mm2.toFixed(1)} mm²</b></div>
              <div>Voxels: <b>{selectedStructure.voxel_count.toLocaleString()}</b></div>
              <div>RAS centroid: <b>{selectedStructure.centroid_ras_mm.map((v) => v.toFixed(1)).join(', ')} mm</b></div>
              <div>
                RAS bounding box: <b>{selectedStructure.bbox_ras_mm.max.map((v, i) => (v - selectedStructure.bbox_ras_mm.min[i]).toFixed(1)).join(' × ')} mm</b>
              </div>
              <div>Mesh: {selectedStructure.vertex_count.toLocaleString()} verts · {selectedStructure.face_count.toLocaleString()} faces</div>
            </div>
            <label style={{ display: 'flex', alignItems: 'center', gap: '6px', marginTop: '6px' }}>
              Opacity
              <input
                type="range"
                min={0.05}
                max={1.0}
                step={0.05}
                value={opacityOverrides[selectedStructure.id] ?? selectedStructure.default_opacity}
                onChange={(e) =>
                  setOpacityOverrides((prev) => ({
                    ...prev,
                    [selectedStructure.id]: Number(e.target.value),
                  }))
                }
              />
            </label>
          </div>
        )}

        {/* Filter controls */}
        <div style={{ display: 'flex', gap: '6px' }}>
          <div style={{ position: 'relative', flex: 1 }}>
            <Search size={13} style={{ position: 'absolute', left: '8px', top: '8px', color: '#94a3b8' }} />
            <input
              type="text"
              placeholder="Filter structure..."
              value={filterText}
              onChange={(e) => setFilterText(e.target.value)}
              style={{
                width: '100%',
                padding: '5px 8px 5px 26px',
                fontSize: '12px',
                borderRadius: '6px',
                border: '1px solid var(--line)',
              }}
            />
          </div>
          <select
            value={categoryFilter}
            onChange={(e) => setCategoryFilter(e.target.value as 'all' | 'anatomy' | 'tumor' | 'hemorrhage')}
            aria-label="Filter category"
            style={{ fontSize: '12px', borderRadius: '6px', border: '1px solid #cbd5e1' }}
          >
            <option value="all">All</option>
            <option value="tumor">Tumour</option>
            <option value="hemorrhage">Haemorrhage</option>
            <option value="anatomy">Anatomy</option>
          </select>
        </div>

        {/* Scrollable structure list */}
        <div style={{ overflowY: 'auto', display: 'flex', flexDirection: 'column', gap: '4px', flex: 1 }}>
          {filteredStructures.map((s) => {
            const isVisible = structureIsVisible(visibleMap, s.id)
            const isSelected = selectedId === s.id
            return (
              <div
                key={s.id}
                onClick={() => setSelectedId(s.id)}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: '8px',
                  padding: '6px 8px',
                  borderRadius: '6px',
                  cursor: 'pointer',
                  fontSize: '12px',
                  background: isSelected ? '#203a60' : s.category === 'tumor' ? '#35212c' : 'transparent',
                  border: isSelected ? '1px solid #0284c7' : '1px solid transparent',
                }}
              >
                <span
                  style={{
                    width: '10px',
                    height: '10px',
                    borderRadius: '50%',
                    background: s.color,
                    flexShrink: 0,
                  }}
                />
                <span style={{ flex: 1, minWidth: 0, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                  {s.name}
                </span>
                <span style={{ color: 'var(--muted)', fontSize: '11px' }}>{s.volume_cm3.toFixed(2)}</span>
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation()
                    toggleStructure(s.id)
                  }}
                  aria-label={isVisible ? `Hide ${s.name}` : `Show ${s.name}`}
                  style={{ background: 'none', border: 'none', padding: 0, cursor: 'pointer', color: 'var(--muted)' }}
                >
                  {isVisible ? <Eye size={14} /> : <EyeOff size={14} />}
                </button>
              </div>
            )
          })}
        </div>
      </aside>
    </section>
  )
}
