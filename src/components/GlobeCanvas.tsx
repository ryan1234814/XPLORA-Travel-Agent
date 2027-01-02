import { useEffect, useMemo, useRef, useState } from 'react';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import * as THREE from 'three';
import { getGlobeTexture } from './globeTexture';
import { latLngToVector3, shortestAngleDelta, toRadians } from '../utils/geo';
import { get3DPalette, useTheme, type Scene3DPalette } from '../utils/theme';
import type { GlobeCanvasProps, GlobeFocus, GlobePoint, GlobeRoute } from './globeTypes';

const FRONT = new THREE.Vector3(0, 0, 1);
const RADIUS = 1;

type DragState = {
  active: boolean;
  x: number;
  y: number;
  lastX: number;
  lastY: number;
};

function buildSegmentCurve(
  from: { lat: number; lng: number },
  to: { lat: number; lng: number },
  offset: number,
): THREE.QuadraticBezierCurve3 {
  const a = new THREE.Vector3(...latLngToVector3(from.lat, from.lng, RADIUS * 1.012));
  const b = new THREE.Vector3(...latLngToVector3(to.lat, to.lng, RADIUS * 1.012));
  const mid = a.clone().add(b);
  if (mid.lengthSq() < 1e-6) {
    mid.set(0.001, 1, 0.001);
  }
  mid.normalize();
  const angle = a.angleTo(b);
  const lift = RADIUS * (1.065 + angle * 0.13 + offset);
  mid.multiplyScalar(lift);
  return new THREE.QuadraticBezierCurve3(a, mid, b);
}

function focusOffset(index: number): number {
  return (index % 4) * 0.035;
}

function centurySeed(index: number): number {
  const x = Math.sin(index * 127.1 + 311.7) * 43758.5453;
  return x - Math.floor(x);
}

/* ------------------------------------------------------------------ *
 * Route arcs, moving travellers and waypoint markers
 * ------------------------------------------------------------------ */

function ArcTraveller({ curve, index, reduceMotion, color }: { curve: THREE.QuadraticBezierCurve3; index: number; reduceMotion: boolean; color: string }) {
  const ref = useRef<THREE.Mesh>(null);
  const phase = index * 0.31;

  useFrame(({ clock }) => {
    if (!ref.current) return;
    const t = reduceMotion ? 0.5 : (clock.elapsedTime * 0.16 + phase) % 1;
    curve.getPointAt(t, ref.current.position);
  });

  return (
    <mesh ref={ref}>
      <sphereGeometry args={[0.022, 12, 12]} />
      <meshBasicMaterial color={color} toneMapped={false} />
    </mesh>
  );
}

function RouteLayer({
  routes,
  activeRouteId,
  reduceMotion,
  palette,
}: {
  routes: GlobeRoute[];
  activeRouteId?: string | null;
  reduceMotion: boolean;
  palette: Scene3DPalette;
}) {
  const segmentsByRoute = useMemo(() => {
    return routes.map((route, routeIndex) => {
      const curves: THREE.QuadraticBezierCurve3[] = [];
      for (let i = 0; i < route.waypoints.length - 1; i += 1) {
        curves.push(buildSegmentCurve(route.waypoints[i], route.waypoints[i + 1], focusOffset(routeIndex + i)));
      }
      return { route, curves };
    });
  }, [routes]);

  const activeEntry = segmentsByRoute.find((entry) => entry.route.id === activeRouteId) ?? null;

  return (
    <group>
      {segmentsByRoute.map(({ route, curves }) =>
        curves.map((curve, index) => {
          const active = route.id === activeRouteId;
          return (
            <mesh key={`${route.id}-${index}`}>
              <tubeGeometry args={[curve, 56, active ? 0.0085 : 0.0036, 6, false]} />
              <meshBasicMaterial
                color={active ? palette.routeGlow : palette.orbitRing}
                transparent
                opacity={active ? 1 : 0.34}
                depthWrite={false}
                toneMapped={false}
              />
            </mesh>
          );
        }),
      )}

      {activeEntry &&
        activeEntry.curves.map((curve, index) => (
          <ArcTraveller key={`${activeEntry.route.id}-traveller-${index}`} curve={curve} index={index} reduceMotion={reduceMotion} color={palette.pinActive} />
        ))}

      {activeEntry &&
        activeEntry.route.waypoints.map((stoppoint, index) => (
          <mesh
            key={`${activeEntry.route.id}-stop-${index}`}
            position={latLngToVector3(stoppoint.lat, stoppoint.lng, RADIUS * 1.018)}
          >
            <sphereGeometry args={[0.022, 14, 14]} />
            <meshBasicMaterial color={palette.route} toneMapped={false} />
          </mesh>
        ))}
    </group>
  );
}

/* ------------------------------------------------------------------ *
 * Destination pins
 * ------------------------------------------------------------------ */

function GlobePin({
  point,
  selected,
  interactive,
  onSelect,
}: {
  point: GlobePoint;
  selected: boolean;
  interactive: boolean;
  onSelect?: (id: string) => void;
}) {
  const [hovered, setHovered] = useState(false);
  const position = useMemo(() => new THREE.Vector3(...latLngToVector3(point.lat, point.lng, RADIUS * 1.016)), [point.lat, point.lng]);
  const quaternion = useMemo(() => new THREE.Quaternion().setFromUnitVectors(FRONT, position.clone().normalize()), [position]);
  const scale = selected ? 1.35 : hovered ? 1.22 : 1;

  useEffect(() => {
    return () => {
      if (hovered) document.body.style.cursor = '';
    };
  }, [hovered]);

  return (
    <group position={position} quaternion={quaternion}>
      <group scale={scale}>
        <mesh>
          <sphereGeometry args={[0.021, 16, 16]} />
          <meshBasicMaterial color={selected ? '#ffd0a4' : '#f4ebdc'} toneMapped={false} />
        </mesh>
        {selected && (
          <>
            <mesh position={[0, 0, 0.001]}>
              <ringGeometry args={[0.038, 0.047, 40]} />
              <meshBasicMaterial color="#e58a55" side={THREE.DoubleSide} toneMapped={false} />
            </mesh>
            <mesh position={[0, 0, 0.001]}>
              <ringGeometry args={[0.06, 0.063, 48]} />
              <meshBasicMaterial color="#ffd9ae" side={THREE.DoubleSide} transparent opacity={0.45} toneMapped={false} />
            </mesh>
          </>
        )}
      </group>
      {interactive && (
        <mesh
          onClick={(event) => {
            event.stopPropagation();
            onSelect?.(point.id);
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
          <sphereGeometry args={[0.07, 10, 10]} />
          <meshBasicMaterial transparent opacity={0} depthWrite={false} />
        </mesh>
      )}
    </group>
  );
}

/* ------------------------------------------------------------------ *
 * Graticule dust
 * ------------------------------------------------------------------ */

function StarDust({ color }: { color: string }) {
  const geometry = useMemo(() => {
    const positions = new Float32Array(170 * 3);
    for (let i = 0; i < 170; i += 1) {
      const theta = centurySeed(i * 3) * Math.PI * 2;
      const phi = Math.acos(2 * centurySeed(i * 3 + 1) - 1);
      const radius = 2.15 + centurySeed(i * 3 + 2) * 0.65;
      positions[i * 3] = radius * Math.sin(phi) * Math.cos(theta);
      positions[i * 3 + 1] = radius * Math.cos(phi);
      positions[i * 3 + 2] = radius * Math.sin(phi) * Math.sin(theta);
    }
    const buffer = new THREE.BufferGeometry();
    buffer.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    return buffer;
  }, []);

  return (
    <points geometry={geometry}>
      <pointsMaterial color={color} size={0.013} sizeAttenuation transparent opacity={0.45} depthWrite={false} />
    </points>
  );
}

/* ------------------------------------------------------------------ *
 * Rotating globe rig
 * ------------------------------------------------------------------ */

function GlobeRig({
  points,
  routes,
  activeRouteId,
  selectedPointId,
  onSelectPoint,
  focus,
  autoRotate,
  interactive,
  compact,
  reduceMotion,
  palette,
}: {
  points: GlobePoint[];
  routes: GlobeRoute[];
  activeRouteId?: string | null;
  selectedPointId?: string | null;
  onSelectPoint?: (id: string) => void;
  focus?: GlobeFocus | null;
  autoRotate: boolean;
  interactive: boolean;
  compact: boolean;
  reduceMotion: boolean;
  palette: Scene3DPalette;
}) {
  const outer = useRef<THREE.Group>(null);
  const inner = useRef<THREE.Group>(null);
  const frame = useRef<THREE.Group>(null);
  const drag = useRef<DragState>({ active: false, x: 0, y: 0, lastX: 0, lastY: 0 });
  const { size, gl } = useThree();
  const target = useRef({ x: 0.26, y: 0.18 });
  const texture = useMemo(() => getGlobeTexture(), []);

  // Drag-to-turn lives on the canvas DOM node so the whole globe (not just the
  // ocean mesh) catches pointer input, including touch drags.
  useEffect(() => {
    if (!interactive) return;
    const element = gl.domElement;

    const onDown = (event: PointerEvent) => {
      drag.current = {
        active: true,
        x: event.clientX,
        y: event.clientY,
        lastX: event.clientX,
        lastY: event.clientY,
      };
      document.body.style.cursor = 'grabbing';
      try {
        element.setPointerCapture(event.pointerId);
      } catch {
        /* pointer capture can be unavailable in embedded webviews */
      }
    };
    const onMove = (event: PointerEvent) => {
      if (!drag.current.active) return;
      drag.current.x = event.clientX;
      drag.current.y = event.clientY;
    };
    const onUp = () => {
      if (!drag.current.active) return;
      drag.current.active = false;
      document.body.style.cursor = '';
    };

    element.addEventListener('pointerdown', onDown);
    element.addEventListener('pointermove', onMove);
    element.addEventListener('pointerup', onUp);
    element.addEventListener('pointercancel', onUp);
    return () => {
      element.removeEventListener('pointerdown', onDown);
      element.removeEventListener('pointermove', onMove);
      element.removeEventListener('pointerup', onUp);
      element.removeEventListener('pointercancel', onUp);
      if (drag.current.active) document.body.style.cursor = '';
    };
  }, [gl, interactive]);

  // Focus the camera rotation on a point when requested (shortest path).
  useEffect(() => {
    if (!focus) return;
    const nextX = THREE.MathUtils.clamp(toRadians(focus.lat), -1.17, 1.17);
    const desiredY = -toRadians(focus.lng);
    const currentY = inner.current?.rotation.y ?? target.current.y;
    target.current.x = nextX;
    target.current.y = currentY + shortestAngleDelta(currentY, desiredY);
  }, [focus]);

  // Never let the globe orbit permanently while a selection or route is locked.
  useEffect(() => {
    if (!autoRotate && !focus) {
      target.current.x = outer.current?.rotation.x ?? target.current.x;
      target.current.y = inner.current?.rotation.y ?? target.current.y;
    }
  }, [autoRotate, focus]);

  useFrame((_, delta) => {
    const step = Math.min(delta, 0.05);
    const state = drag.current;

    if (state.active) {
      const dx = state.x - state.lastX;
      const dy = state.y - state.lastY;
      state.lastX = state.x;
      state.lastY = state.y;
      target.current.y += dx * 0.0055;
      target.current.x = THREE.MathUtils.clamp(target.current.x + dy * 0.005, -1.17, 1.17);
    } else if (autoRotate && !reduceMotion) {
      target.current.y += step * (compact ? 0.09 : 0.115);
    }

    if (outer.current) {
      outer.current.rotation.x = THREE.MathUtils.damp(outer.current.rotation.x, target.current.x, state.active ? 14 : 5.5, step);
    }
    if (inner.current) {
      inner.current.rotation.y = THREE.MathUtils.damp(inner.current.rotation.y, target.current.y, state.active ? 14 : 5.5, step);
    }

    // Scale the rig instead of moving the camera so the globe stays framed at
    // every aspect ratio without touching the shared camera object.
    if (frame.current) {
      const aspect = size.width / Math.max(1, size.height);
      const distance = (compact ? 3.5 : 3.62) * Math.max(1, 1.06 / Math.max(0.45, aspect));
      const desiredScale = 3.7 / distance;
      frame.current.scale.setScalar(
        THREE.MathUtils.damp(frame.current.scale.x, desiredScale, 6, step),
      );
    }
  });

  return (
    <group ref={frame}>
      <ambientLight intensity={0.92} />
      <directionalLight position={[3.5, 2.6, 4]} intensity={2.35} color={palette.keyLight} />
      <directionalLight position={[-4, -1.5, -2.5]} intensity={0.72} color={palette.rimLight} />
      <pointLight position={[0, 3, 2]} intensity={0.65} color={palette.route} />

      <StarDust color={palette.starDust} />

      {/* Static orbital rings add depth without competing with the map. */}
      <mesh rotation={[Math.PI / 2.35, 0.28, 0.35]}>
        <torusGeometry args={[1.34, 0.0028, 8, 140]} />
        <meshBasicMaterial color={palette.orbitRing} transparent opacity={0.3} />
      </mesh>
      <mesh rotation={[Math.PI / 1.82, -0.42, 0.55]}>
        <torusGeometry args={[1.43, 0.0018, 8, 140]} />
        <meshBasicMaterial color={palette.orbitRing} transparent opacity={0.18} />
      </mesh>

      <group ref={outer} rotation={[0.26, 0, 0]}>
        <group ref={inner} rotation={[0, 0.18, 0]}>
          {/* Earth */}
          <mesh rotation={[0, -Math.PI / 2, 0]}>
            <sphereGeometry args={[RADIUS, 96, 64]} />
            <meshStandardMaterial
              map={texture ?? undefined}
              color={texture ? '#ffffff' : palette.forest}
              roughness={0.72}
              metalness={0.08}
            />
          </mesh>

          {/* Faint equatorial band */}
          <mesh rotation={[Math.PI / 2, 0, 0]}>
            <torusGeometry args={[1.004, 0.0022, 6, 140]} />
            <meshBasicMaterial color={palette.orbitRing} transparent opacity={0.28} />
          </mesh>

          <RouteLayer routes={routes} activeRouteId={activeRouteId} reduceMotion={reduceMotion} palette={palette} />

          {points.map((point) => (
            <GlobePin
              key={point.id}
              point={point}
              selected={point.id === selectedPointId}
              interactive={interactive}
              onSelect={onSelectPoint}
            />
          ))}
        </group>
      </group>

      {/* Atmosphere rim */}
      <mesh>
        <sphereGeometry args={[1.088, 64, 48]} />
        <meshBasicMaterial color={palette.atmosphere} transparent opacity={0.11} side={THREE.BackSide} depthWrite={false} />
      </mesh>
    </group>
  );
}

/* ------------------------------------------------------------------ *
 * Canvas wrapper
 * ------------------------------------------------------------------ */

export default function GlobeCanvas({
  points = [],
  routes = [],
  activeRouteId,
  selectedPointId,
  onSelectPoint,
  focus,
  autoRotate = true,
  interactive = true,
  compact = false,
  reduceMotion = false,
  ariaLabel,
}: GlobeCanvasProps) {
  const theme = useTheme();
  const palette = useMemo(() => get3DPalette(theme), [theme]);
  const [hidden, setHidden] = useState(false);

  useEffect(() => {
    const onVisibility = () => setHidden(document.hidden);
    document.addEventListener('visibilitychange', onVisibility);
    return () => document.removeEventListener('visibilitychange', onVisibility);
  }, []);

  return (
    <Canvas
      dpr={[1, 1.75]}
      frameloop={hidden ? 'never' : 'always'}
      camera={{ position: [0, 0, 3.7], fov: 34, near: 0.1, far: 30 }}
      gl={{ antialias: true, alpha: true, powerPreference: 'high-performance' }}
      aria-label={ariaLabel}
      style={{ touchAction: interactive ? 'pan-y' : 'auto', cursor: interactive ? 'grab' : 'default' }}
    >
      <GlobeRig
        points={points}
        routes={routes}
        activeRouteId={activeRouteId}
        selectedPointId={selectedPointId}
        onSelectPoint={onSelectPoint}
        focus={focus}
        autoRotate={autoRotate}
        interactive={interactive}
        compact={compact}
        reduceMotion={reduceMotion}
        palette={palette}
      />
    </Canvas>
  );
}
