import { useEffect, useMemo, useRef, useState } from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import * as THREE from 'three';
import { RotateCcw, ZoomIn, ZoomOut } from 'lucide-react';
import JourneyMapScenery from './JourneyMapScenery';
import { get3DPalette, useTheme, type Scene3DPalette } from '../utils/theme';
import {
  layoutWaypoints,
  routeCurveFor,
  seedFromString,
  terrainHeight,
  type MapWaypoint,
} from './journeyMapMath';

type ZoomCommand = { direction: number; nonce: number };

export type JourneyMapCanvasProps = {
  waypoints: MapWaypoint[];
  selectedWaypoint?: number | null;
  onSelectWaypoint?: (index: number) => void;
  /** Smoothly fly the camera to this waypoint (used by Journey Replay). */
  focusWaypoint?: number | null;
  autoRotate?: boolean;
  reduceMotion?: boolean;
  seed?: string;
  ariaLabel?: string;
};

function makeLabelTexture(text: string, selected: boolean): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 128;
  const context = canvas.getContext('2d')!;
  const label = text.length > 27 ? `${text.slice(0, 26)}…` : text;

  context.clearRect(0, 0, 512, 128);
  context.beginPath();
  context.roundRect(7, 7, 498, 114, 30);
  context.fillStyle = selected ? 'rgba(168, 70, 31, 0.96)' : 'rgba(17, 29, 26, 0.90)';
  context.fill();
  context.lineWidth = selected ? 4 : 2;
  context.strokeStyle = selected ? 'rgba(255, 224, 193, 0.95)' : 'rgba(244, 235, 220, 0.36)';
  context.stroke();
  context.fillStyle = selected ? '#fff8ed' : '#f4ebdc';
  context.font = '500 31px "Instrument Sans", sans-serif';
  context.textAlign = 'center';
  context.textBaseline = 'middle';
  context.fillText(label, 256, 66, 456);

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.minFilter = THREE.LinearFilter;
  return texture;
}

function MapLabel({ text, selected, position }: { text: string; selected: boolean; position: [number, number, number] }) {
  const texture = useMemo(() => makeLabelTexture(text, selected), [text, selected]);
  useEffect(() => () => texture.dispose(), [texture]);
  return (
    <sprite position={position} scale={[1.42, 0.355, 1]} renderOrder={8}>
      <spriteMaterial map={texture} transparent depthTest={false} toneMapped={false} />
    </sprite>
  );
}

function WaypointMarker({
  point,
  index,
  position,
  seed,
  selected,
  interactive,
  palette,
  onSelect,
}: {
  point: MapWaypoint;
  index: number;
  position: THREE.Vector3;
  seed: number;
  selected: boolean;
  interactive: boolean;
  palette: Scene3DPalette;
  onSelect?: (index: number) => void;
}) {
  const [hovered, setHovered] = useState(false);
  const pulse = useRef<THREE.Mesh>(null);
  const pulseMaterial = useRef<THREE.MeshBasicMaterial>(null);
  const y = terrainHeight(position.x, position.z, seed);
  const active = selected || hovered;

  useFrame(({ clock }) => {
    if (!pulse.current || !pulseMaterial.current || !selected) return;
    const phase = (clock.elapsedTime * 0.55 + index * 0.17) % 1;
    pulse.current.scale.setScalar(1 + phase * 1.35);
    pulseMaterial.current.opacity = (1 - phase) * 0.58;
  });

  useEffect(() => () => {
    if (hovered) document.body.style.cursor = '';
  }, [hovered]);

  return (
    <group position={[position.x, y, position.z]}>
      <mesh position={[0, 0.21, 0]}>
        <cylinderGeometry args={[0.012, 0.022, 0.42, 8]} />
        <meshStandardMaterial color="#ead9bd" roughness={0.65} />
      </mesh>
      <mesh position={[0, 0.46, 0]} scale={active ? 1.18 : 1}>
        <sphereGeometry args={[0.095, 20, 20]} />
        <meshStandardMaterial
          color={selected ? palette.pinActive : palette.pinIdle}
          emissive={selected ? palette.pinEmissive : '#000000'}
          emissiveIntensity={selected ? 0.42 : 0}
          roughness={0.38}
        />
      </mesh>
      {selected && (
        <mesh ref={pulse} rotation={[-Math.PI / 2, 0, 0]} position={[0, 0.035, 0]}>
          <ringGeometry args={[0.16, 0.19, 48]} />
          <meshBasicMaterial ref={pulseMaterial} color={palette.routeGlow} transparent opacity={0.55} side={THREE.DoubleSide} depthWrite={false} />
        </mesh>
      )}
      <MapLabel text={point.name} selected={active} position={[0, 0.83, 0]} />
      {interactive && (
        <mesh
          position={[0, 0.43, 0]}
          onClick={(event) => {
            event.stopPropagation();
            onSelect?.(index);
          }}
          onPointerOver={(event) => {
            event.stopPropagation();
            setHovered(true);
            document.body.style.cursor = 'pointer';
          }}
          onPointerOut={() => {
            setHovered(false);
            document.body.style.cursor = '';
          }}
        >
          <sphereGeometry args={[0.24, 10, 10]} />
          <meshBasicMaterial transparent opacity={0} depthWrite={false} />
        </mesh>
      )}
    </group>
  );
}

function Route({ waypoints, seed, reduceMotion, palette }: { waypoints: MapWaypoint[]; seed: number; reduceMotion: boolean; palette: Scene3DPalette }) {
  const traveller = useRef<THREE.Group>(null);
  const curve = useMemo(() => routeCurveFor(waypoints, seed), [waypoints, seed]);
  const tube = useMemo(
    () => (curve ? new THREE.TubeGeometry(curve, 96, 0.026, 8, false) : null),
    [curve],
  );

  useFrame(({ clock }) => {
    if (!traveller.current || !curve) return;
    const t = reduceMotion ? 0.55 : (clock.elapsedTime * 0.075) % 1;
    const position = curve.getPointAt(t);
    const tangent = curve.getTangentAt(Math.min(0.999, t + 0.002)).normalize();
    traveller.current.position.copy(position);
    traveller.current.lookAt(position.clone().add(tangent));
  });

  if (!curve || !tube) return null;
  return (
    <group>
      <mesh geometry={tube}>
        <meshBasicMaterial color={palette.route} toneMapped={false} />
      </mesh>
      <mesh geometry={tube} scale={1.08}>
        <meshBasicMaterial color={palette.routeGlow} transparent opacity={0.18} depthWrite={false} toneMapped={false} />
      </mesh>
      <group ref={traveller}>
        <mesh rotation={[Math.PI / 2, 0, 0]}>
          <coneGeometry args={[0.085, 0.26, 3]} />
          <meshStandardMaterial color="#fff4df" emissive={palette.routeGlow} emissiveIntensity={0.42} roughness={0.35} />
        </mesh>
        <pointLight color={palette.route} intensity={0.65} distance={1.2} />
      </group>
    </group>
  );
}

function CameraRig({
  autoRotate,
  reduceMotion,
  resetNonce,
  zoom,
  focusTarget,
}: {
  autoRotate: boolean;
  reduceMotion: boolean;
  resetNonce: number;
  zoom: ZoomCommand;
  focusTarget: THREE.Vector3 | null;
}) {
  const { camera, gl } = useThree();
  const desired = useRef({ theta: 0.72, phi: 0.88, radius: 7.4 });
  const current = useRef({ theta: 0.72, phi: 0.88, radius: 7.4 });
  const desiredTarget = useRef(new THREE.Vector3(0, -0.02, 0));
  const currentTarget = useRef(new THREE.Vector3(0, -0.02, 0));
  const drag = useRef({ active: false, x: 0, y: 0 });

  useEffect(() => {
    desired.current = { theta: 0.72, phi: 0.88, radius: 7.4 };
    desiredTarget.current.set(0, -0.02, 0);
  }, [resetNonce]);

  // Journey Replay: glide the orbit centre and zoom to the active stop.
  useEffect(() => {
    if (focusTarget) {
      desiredTarget.current.copy(focusTarget).add(new THREE.Vector3(0, 0.22, 0));
      desired.current.phi = 0.96;
      desired.current.radius = Math.min(desired.current.radius, 5.9);
    } else {
      desiredTarget.current.set(0, -0.02, 0);
    }
  }, [focusTarget]);

  useEffect(() => {
    if (!zoom.nonce) return;
    desired.current.radius = THREE.MathUtils.clamp(desired.current.radius + zoom.direction * 0.85, 4.8, 10.8);
  }, [zoom]);

  useEffect(() => {
    const element = gl.domElement;
    const onDown = (event: PointerEvent) => {
      if (event.pointerType === 'mouse' && event.button !== 0) return;
      drag.current = { active: true, x: event.clientX, y: event.clientY };
      document.body.style.cursor = 'grabbing';
      try { element.setPointerCapture(event.pointerId); } catch { /* embedded webviews */ }
    };
    const onMove = (event: PointerEvent) => {
      if (!drag.current.active) return;
      const dx = event.clientX - drag.current.x;
      const dy = event.clientY - drag.current.y;
      drag.current.x = event.clientX;
      drag.current.y = event.clientY;
      desired.current.theta -= dx * 0.006;
      desired.current.phi = THREE.MathUtils.clamp(desired.current.phi + dy * 0.0045, 0.43, 1.25);
    };
    const onUp = () => {
      drag.current.active = false;
      document.body.style.cursor = '';
    };
    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      desired.current.radius = THREE.MathUtils.clamp(
        desired.current.radius * Math.exp(event.deltaY * 0.001),
        4.8,
        10.8,
      );
    };

    element.addEventListener('pointerdown', onDown);
    element.addEventListener('pointermove', onMove);
    element.addEventListener('pointerup', onUp);
    element.addEventListener('pointercancel', onUp);
    element.addEventListener('wheel', onWheel, { passive: false });
    return () => {
      element.removeEventListener('pointerdown', onDown);
      element.removeEventListener('pointermove', onMove);
      element.removeEventListener('pointerup', onUp);
      element.removeEventListener('pointercancel', onUp);
      element.removeEventListener('wheel', onWheel);
      if (drag.current.active) document.body.style.cursor = '';
    };
  }, [gl]);

  useFrame((_, delta) => {
    const step = Math.min(delta, 0.05);
    if (autoRotate && !reduceMotion && !drag.current.active) desired.current.theta += step * 0.065;
    current.current.theta = THREE.MathUtils.damp(current.current.theta, desired.current.theta, 7, step);
    current.current.phi = THREE.MathUtils.damp(current.current.phi, desired.current.phi, 7, step);
    current.current.radius = THREE.MathUtils.damp(current.current.radius, desired.current.radius, 7, step);
    currentTarget.current.x = THREE.MathUtils.damp(currentTarget.current.x, desiredTarget.current.x, 4.2, step);
    currentTarget.current.y = THREE.MathUtils.damp(currentTarget.current.y, desiredTarget.current.y, 4.2, step);
    currentTarget.current.z = THREE.MathUtils.damp(currentTarget.current.z, desiredTarget.current.z, 4.2, step);

    const { theta, phi, radius } = current.current;
    // Orbit the look-at point: the camera flies smoothly from stop to stop.
    camera.position.set(
      currentTarget.current.x + radius * Math.sin(phi) * Math.sin(theta),
      currentTarget.current.y + radius * Math.cos(phi),
      currentTarget.current.z + radius * Math.sin(phi) * Math.cos(theta),
    );
    camera.lookAt(currentTarget.current);
  });

  return null;
}

function Scene(props: JourneyMapCanvasProps & { resetNonce: number; zoom: ZoomCommand; palette: Scene3DPalette }) {
  const {
    waypoints,
    selectedWaypoint = null,
    onSelectWaypoint,
    autoRotate = false,
    reduceMotion = false,
    seed: seedText,
    resetNonce,
    zoom,
    palette,
  } = props;
  const seed = useMemo(
    () => seedFromString(seedText || waypoints.map((point) => `${point.name}:${point.lat}:${point.lng}`).join('|') || 'xplora'),
    [seedText, waypoints],
  );
  const positions = useMemo(() => layoutWaypoints(waypoints), [waypoints]);
  const focusIndex = props.focusWaypoint;
  const focusTarget = useMemo(() => {
    if (focusIndex == null || !positions[focusIndex]) return null;
    const point = positions[focusIndex];
    return new THREE.Vector3(point.x, terrainHeight(point.x, point.z, seed), point.z);
  }, [focusIndex, positions, seed]);

  return (
    <>
      <fog attach="fog" args={[palette.fog, 8.5, 16]} />
      <ambientLight intensity={0.85} />
      <directionalLight position={[4, 7, 5]} intensity={2.15} color={palette.keyLight} />
      <directionalLight position={[-4, 2, -3]} intensity={0.62} color={palette.rimLight} />
      <JourneyMapScenery seed={seed} palette={palette} reduceMotion={reduceMotion} />
      <Route waypoints={waypoints} seed={seed} reduceMotion={reduceMotion} palette={palette} />
      {waypoints.map((point, index) => (
        <WaypointMarker
          key={`${point.name}-${index}`}
          point={point}
          index={index}
          position={positions[index]}
          seed={seed}
          selected={selectedWaypoint === index}
          interactive={Boolean(onSelectWaypoint)}
          palette={palette}
          onSelect={onSelectWaypoint}
        />
      ))}
      <CameraRig autoRotate={autoRotate} reduceMotion={reduceMotion} resetNonce={resetNonce} zoom={zoom} focusTarget={focusTarget} />
    </>
  );
}

export default function JourneyMapCanvas(props: JourneyMapCanvasProps) {
  const theme = useTheme();
  const palette = useMemo(() => get3DPalette(theme), [theme]);
  const [resetNonce, setResetNonce] = useState(0);
  const [zoom, setZoom] = useState<ZoomCommand>({ direction: 0, nonce: 0 });

  return (
    <div className="journey-map-3d relative h-full w-full" style={{ backgroundColor: palette.stageBg }}>
      <Canvas
        dpr={[1, 1.75]}
        camera={{ position: [3.8, 4.65, 4.3], fov: 38, near: 0.1, far: 40 }}
        gl={{ antialias: true, alpha: true, powerPreference: 'high-performance' }}
        aria-label={props.ariaLabel || 'Interactive 3D route map'}
        style={{ touchAction: 'pan-y', cursor: 'grab' }}
      >
        <Scene {...props} resetNonce={resetNonce} zoom={zoom} palette={palette} />
      </Canvas>
      <div className="absolute bottom-3 right-3 z-10 flex flex-col gap-1.5">
        <button
          type="button"
          onClick={() => setZoom((value) => ({ direction: -1, nonce: value.nonce + 1 }))}
          aria-label="Zoom 3D map in"
          className="flex h-8 w-8 items-center justify-center rounded-lg border border-white/20 bg-[#10201d]/85 text-white/80 backdrop-blur-sm transition-colors hover:border-white/40 hover:text-white"
        >
          <ZoomIn className="h-4 w-4" />
        </button>
        <button
          type="button"
          onClick={() => setZoom((value) => ({ direction: 1, nonce: value.nonce + 1 }))}
          aria-label="Zoom 3D map out"
          className="flex h-8 w-8 items-center justify-center rounded-lg border border-white/20 bg-[#10201d]/85 text-white/80 backdrop-blur-sm transition-colors hover:border-white/40 hover:text-white"
        >
          <ZoomOut className="h-4 w-4" />
        </button>
        <button
          type="button"
          onClick={() => setResetNonce((value) => value + 1)}
          aria-label="Reset 3D map camera"
          className="flex h-8 w-8 items-center justify-center rounded-lg border border-white/20 bg-[#10201d]/85 text-white/80 backdrop-blur-sm transition-colors hover:border-white/40 hover:text-white"
        >
          <RotateCcw className="h-3.5 w-3.5" />
        </button>
      </div>
    </div>
  );
}