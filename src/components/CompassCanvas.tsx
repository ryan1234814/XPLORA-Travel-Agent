import { useMemo, useRef } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import * as THREE from 'three';
import { shortestAngleDelta, toRadians } from '../utils/geo';
import { get3DPalette, useTheme, type Scene3DPalette } from '../utils/theme';

interface CompassCanvasProps {
  heading: number;
  reduceMotion?: boolean;
}

const TICKS = Array.from({ length: 24 }, (_, index) => index * 15);

function CompassDial({ heading, reduceMotion = false, palette }: CompassCanvasProps & { palette: Scene3DPalette }) {
  const needle = useRef<THREE.Group>(null);
  const base = useRef<THREE.Group>(null);

  useFrame(({ clock }, delta) => {
    const step = Math.min(delta, 0.05);
    if (needle.current) {
      const targetRotation = -toRadians(heading);
      const diff = shortestAngleDelta(needle.current.rotation.y, targetRotation);
      needle.current.rotation.y += diff * Math.min(1, step * 4.5);
    }
    if (base.current && !reduceMotion) {
      base.current.position.y = -0.14 + Math.sin(clock.elapsedTime * 0.9) * 0.015;
    }
  });

  return (
    <>
      <ambientLight intensity={1.15} />
      <directionalLight position={[3, 5, 2]} intensity={2.2} color={palette.keyLight} />
      <directionalLight position={[-3, 1.5, -3]} intensity={0.95} color={palette.rimLight} />

      <group ref={base} position={[0, -0.14, 0]}>
        {/* Base */}
        <mesh position={[0, -0.06, 0]}>
          <cylinderGeometry args={[1.01, 1.04, 0.13, 72]} />
          <meshStandardMaterial color={palette.compassBase} roughness={0.48} metalness={0.35} />
        </mesh>

        {/* Bezel */}
        <mesh rotation={[Math.PI / 2, 0, 0]} position={[0, 0.02, 0]}>
          <torusGeometry args={[1.015, 0.045, 16, 96]} />
          <meshStandardMaterial color={palette.compassBezel} roughness={0.26} metalness={0.78} />
        </mesh>

        {/* Paper dial */}
        <mesh position={[0, 0.012, 0]}>
          <cylinderGeometry args={[0.94, 0.94, 0.025, 72]} />
          <meshStandardMaterial color={palette.compassDial} roughness={0.72} metalness={0.02} />
        </mesh>

        {/* Inner engraved ring */}
        <mesh rotation={[Math.PI / 2, 0, 0]} position={[0, 0.028, 0]}>
          <torusGeometry args={[0.6, 0.006, 8, 80]} />
          <meshBasicMaterial color="#8e7d69" transparent opacity={0.55} />
        </mesh>

        {/* Graduations */}
        {TICKS.map((angle) => {
          const major = angle % 90 === 0;
          const mid = angle % 45 === 0;
          return (
            <group key={angle} rotation={[0, -toRadians(angle), 0]}>
              <mesh position={[0, 0.03, major ? -0.72 : mid ? -0.74 : -0.78]}>
                <boxGeometry args={[major ? 0.035 : mid ? 0.022 : 0.012, 0.008, major ? 0.17 : mid ? 0.11 : 0.055]} />
                <meshBasicMaterial color={major ? palette.compassNeedle : '#5e554a'} />
              </mesh>
              {major && (
                <mesh position={[0, 0.034, -0.585]}>
                  <sphereGeometry args={[0.018, 12, 12]} />
                  <meshBasicMaterial color={palette.compassNeedle} />
                </mesh>
              )}
            </group>
          );
        })}

        {/* Needle: north in theme accent, south in ink */}
        <group ref={needle} position={[0, 0.075, 0]}>
          <mesh rotation={[-Math.PI / 2, Math.PI / 4, 0]} position={[0, 0.035, -0.33]}>
            <coneGeometry args={[0.11, 0.72, 4]} />
            <meshStandardMaterial color={palette.compassNeedle} roughness={0.32} metalness={0.3} />
          </mesh>
          <mesh rotation={[Math.PI / 2, Math.PI / 4, 0]} position={[0, 0.035, 0.29]}>
            <coneGeometry args={[0.1, 0.62, 4]} />
            <meshStandardMaterial color={palette.compassTail} roughness={0.42} metalness={0.4} />
          </mesh>
          <mesh position={[0, 0.055, 0]}>
            <cylinderGeometry args={[0.085, 0.085, 0.075, 28]} />
            <meshStandardMaterial color={palette.compassBezel} roughness={0.24} metalness={0.82} />
          </mesh>
          <mesh position={[0, 0.1, 0]}>
            <sphereGeometry args={[0.045, 20, 20]} />
            <meshStandardMaterial color={palette.pinActive} roughness={0.22} metalness={0.82} />
          </mesh>
        </group>
      </group>
    </>
  );
}

export default function CompassCanvas({ heading, reduceMotion = false }: CompassCanvasProps) {
  const theme = useTheme();
  const palette = useMemo(() => get3DPalette(theme), [theme]);

  return (
    <Canvas
      dpr={[1, 1.75]}
      camera={{ position: [0, 2.5, 3.6], fov: 31, near: 0.1, far: 30 }}
      gl={{ antialias: true, alpha: true, powerPreference: 'high-performance' }}
      style={{ pointerEvents: 'none' }}
      aria-hidden="true"
    >
      <CompassDial heading={heading} reduceMotion={reduceMotion} palette={palette} />
    </Canvas>
  );
}
