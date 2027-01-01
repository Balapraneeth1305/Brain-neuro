import { Canvas, useThree } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei'
import { useEffect, useMemo, useRef, useState } from 'react'
import { RotateCcw, Sparkles } from 'lucide-react'
import * as THREE from 'three'
import type { ThreeEvent } from '@react-three/fiber'
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib'
import type { PredictionResponse } from '../api/client'
import { useAnalysisStore } from '../store/analysisStore'

const regionColors = {
  'Necrotic core': '#1e90ff',
  Edema: '#f0b429',
  Enhancing: '#c81e3a',
}

interface BrainViewer3DProps {
  points?: PredictionResponse['tumor_points']
  volume?: number | null
  confidence?: number | null
  illustrative?: boolean
  className?: string
}

function createIllustrationPoints() {
  const points: [number, number, number][] = []
  for (let index = 0; index < 130; index += 1) {
    const angle = index * 2.399
    const radius = 0.045 + ((index * 37) % 100) / 1400
    points.push([0.34 + Math.cos(angle) * radius, 0.08 + Math.sin(angle) * radius, 0.18 + Math.sin(angle * 0.6) * radius])
  }
  return points
}

function BrainSurface({ opacity, wireframe }: { opacity: number; wireframe: boolean }) {
  const geometry = useMemo(() => {
    const shape = new THREE.SphereGeometry(1, 72, 56)
    const position = shape.attributes.position
    for (let index = 0; index < position.count; index += 1) {
      const x = position.getX(index)
      const y = position.getY(index)
      const z = position.getZ(index)
      const fold = 1 + 0.018 * Math.sin(x * 23 + y * 8) * Math.sin(z * 17 - y * 9)
      position.setXYZ(index, x * fold, y * fold, z * fold)
    }
    shape.computeVertexNormals()
    return shape
  }, [])

  return (
    <group>
      <mesh geometry={geometry} scale={[1, 0.77, 0.84]} renderOrder={1}>
        <meshPhysicalMaterial
          color="#8bbaf0"
          roughness={0.37}
          metalness={0.04}
          transparent
          opacity={opacity * 0.68}
          depthWrite={false}
          wireframe={wireframe}
          side={THREE.FrontSide}
        />
      </mesh>
      <mesh geometry={geometry} scale={[0.985, 0.758, 0.825]} position={[0, 0, 0]} renderOrder={1}>
        <meshBasicMaterial color="#b9d8fa" transparent opacity={0.1} depthWrite={false} wireframe />
      </mesh>
      <mesh position={[0, -0.02, 0]}>
        <sphereGeometry args={[0.04, 12, 12]} />
        <meshBasicMaterial color="#1e4fa3" transparent opacity={0.16} />
      </mesh>
    </group>
  )
}

function TumorCloud({
  rawPoints,
  pointSize,
  illustrative = false,
  onSelect,
}: {
  rawPoints: [number, number, number][]
  pointSize: number
  illustrative?: boolean
  onSelect: () => void
}) {
  const geometry = useMemo(() => {
    const bufferGeometry = new THREE.BufferGeometry()
    if (rawPoints.length === 0) {
      bufferGeometry.setAttribute('position', new THREE.Float32BufferAttribute([], 3))
      return bufferGeometry
    }
    const positions = new Float32Array(rawPoints.length * 3)
    if (illustrative) {
      rawPoints.forEach(([x, y, z], index) => {
        positions[index * 3] = x
        positions[index * 3 + 1] = y
        positions[index * 3 + 2] = z
      })
    } else {
      const zValues = rawPoints.map((point) => point[2])
      const minZ = Math.min(...zValues)
      const maxZ = Math.max(...zValues)
      rawPoints.forEach(([x, y, z], index) => {
        positions[index * 3] = (x / 120 - 1) * 0.9
        positions[index * 3 + 1] = (1 - y / 120) * 0.68
        positions[index * 3 + 2] = maxZ === minZ ? 0 : ((z - minZ) / (maxZ - minZ) - 0.5) * 1.25
      })
    }
    bufferGeometry.setAttribute('position', new THREE.BufferAttribute(positions, 3))
    return bufferGeometry
  }, [rawPoints, illustrative])

  return (
    <points
      geometry={geometry}
      renderOrder={3}
      onPointerDown={(event: ThreeEvent<PointerEvent>) => {
        event.stopPropagation()
        onSelect()
      }}
    >
      <pointsMaterial
        color={regionColors.Enhancing}
        size={pointSize}
        sizeAttenuation
        transparent
        opacity={0.98}
        depthWrite={false}
        depthTest={!illustrative}
      />
    </points>
  )
}

function Scene({
  points,
  opacity,
  pointSize,
  wireframe,
  autoRotate,
  illustrative,
  onTumorClick,
  controlsRef,
}: {
  points: [number, number, number][]
  opacity: number
  pointSize: number
  wireframe: boolean
  autoRotate: boolean
  illustrative: boolean
  onTumorClick: () => void
  controlsRef: React.RefObject<OrbitControlsImpl | null>
}) {
  const { gl } = useThree()
  const setSceneSnapshot = useAnalysisStore((state) => state.setSceneSnapshot)

  useEffect(() => {
    if (illustrative) return
    let secondFrame = 0
    const firstFrame = requestAnimationFrame(() => {
      secondFrame = requestAnimationFrame(() => {
        try {
          setSceneSnapshot(gl.domElement.toDataURL('image/png'))
        } catch {
          setSceneSnapshot('')
        }
      })
    })
    return () => {
      cancelAnimationFrame(firstFrame)
      cancelAnimationFrame(secondFrame)
    }
  }, [gl, illustrative, setSceneSnapshot, points])

  return (
    <>
      {!illustrative && <color attach="background" args={['#101827']} />}
      <ambientLight intensity={1.6} />
      <directionalLight position={[3, 4, 5]} intensity={2.2} color="#ffffff" />
      <pointLight position={[-3, 1, -2]} intensity={13} color="#83b9ff" />
      <group rotation={[0.03, -0.3, 0.04]}>
        <BrainSurface opacity={opacity} wireframe={wireframe} />
        {points.length > 0 && (
          <TumorCloud rawPoints={points} pointSize={pointSize} illustrative={illustrative} onSelect={onTumorClick} />
        )}
      </group>
      <OrbitControls ref={controlsRef} enableDamping autoRotate={autoRotate} autoRotateSpeed={0.55} minDistance={1.45} maxDistance={5} />
    </>
  )
}

export function BrainViewer3D({
  points = [],
  volume,
  confidence,
  illustrative = false,
  className = '',
}: BrainViewer3DProps) {
  const controlsRef = useRef<OrbitControlsImpl>(null)
  const [opacity, setOpacity] = useState(0.52)
  const [pointSize, setPointSize] = useState(illustrative ? 0.055 : 0.035)
  const [wireframe, setWireframe] = useState(false)
  const [autoRotate, setAutoRotate] = useState(illustrative)
  const [showInfo, setShowInfo] = useState(false)
  const cloud = useMemo(() => illustrative ? createIllustrationPoints() : points, [illustrative, points])

  return (
    <section className={`brain-viewer ${className}`}>
      <div className="brain-canvas">
        <Canvas
          camera={{ position: [2.4, 1.6, 2.7], fov: 43 }}
          dpr={[1, 1.7]}
          gl={{ alpha: illustrative, antialias: true, preserveDrawingBuffer: true }}
        >
          <Scene
            points={cloud}
            opacity={opacity}
            pointSize={pointSize}
            wireframe={wireframe}
            autoRotate={autoRotate}
            illustrative={illustrative}
            onTumorClick={() => setShowInfo((visible) => !visible)}
            controlsRef={controlsRef}
          />
        </Canvas>
        {illustrative && <span className="illustration-label"><Sparkles size={13} /> Illustrative visualization · not patient data</span>}
        {!illustrative && points.length === 0 && <div className="empty-cloud">No tumor points returned for this scan.</div>}
        {showInfo && !illustrative && (
          <div className="tumor-popover">
            <button type="button" className="popover-close" onClick={() => setShowInfo(false)} aria-label="Close tumor details">×</button>
            <span className="tumor-popover-dot" />
            <strong>Segmented tumor region</strong>
            {volume !== null && volume !== undefined && <span>{volume.toFixed(3)} cm³ total volume</span>}
            {confidence !== null && confidence !== undefined && <span>{(confidence * 100).toFixed(1)}% mean segmentation confidence</span>}
          </div>
        )}
      </div>
      {!illustrative && (
        <div className="brain-controls">
          <label>Brain opacity <input aria-label="Brain opacity" type="range" min="0.15" max="0.9" step="0.05" value={opacity} onChange={(event) => setOpacity(Number(event.target.value))} /></label>
          <label>Point size <input aria-label="Tumor point size" type="range" min="0.012" max="0.08" step="0.004" value={pointSize} onChange={(event) => setPointSize(Number(event.target.value))} /></label>
          <label className="check-label"><input type="checkbox" checked={wireframe} onChange={(event) => setWireframe(event.target.checked)} /> Wireframe</label>
          <label className="check-label"><input type="checkbox" checked={autoRotate} onChange={(event) => setAutoRotate(event.target.checked)} /> Auto-rotate</label>
          <button type="button" className="icon-button reset-view" onClick={() => controlsRef.current?.reset()} aria-label="Reset 3D view"><RotateCcw size={17} /></button>
        </div>
      )}
    </section>
  )
}
