import { useMemo, useRef } from 'react';
import { useFrame } from '@react-three/fiber';
import * as THREE from 'three';
import { MAP_DEPTH, MAP_WIDTH, terrainHeight } from './journeyMapMath';
import type { Scene3DPalette } from '../utils/theme';

function randomAt(seed: number, index: number): number {
  const value = Math.sin(seed * 913.7 + index * 127.1) * 43758.5453;
  return value - Math.floor(value);
}

function themedTerrainColor(height: number, palette: Scene3DPalette, target: THREE.Color): THREE.Color {
  if (height < -0.12) return target.set(palette.sand);
  if (height < 0.12) return target.set(palette.meadow);
  if (height < 0.28) return target.set(palette.forest);
  return target.set(palette.peak);
}

function Terrain({ seed, palette }: { seed: number; palette: Scene3DPalette }) {
  const waterRef = useRef<THREE.Mesh>(null);

  const geometry = useMemo(() => {
    const land = new THREE.PlaneGeometry(MAP_WIDTH, MAP_DEPTH, 76, 48);
    land.rotateX(-Math.PI / 2);
    const positions = land.attributes.position;
    const colors: number[] = [];
    const color = new THREE.Color();

    for (let i = 0; i < positions.count; i += 1) {
      const x = positions.getX(i);
      const z = positions.getZ(i);
      const y = terrainHeight(x, z, seed);
      positions.setY(i, y);
      themedTerrainColor(y, palette, color);
      colors.push(color.r, color.g, color.b);
    }

    land.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
    land.computeVertexNormals();
    return land;
  }, [seed, palette]);

  useFrame(({ clock }) => {
    if (!waterRef.current) return;
    waterRef.current.position.y = -0.16 + Math.sin(clock.elapsedTime * 0.9) * 0.008;
  });

  return (
    <group>
      <mesh geometry={geometry} receiveShadow>
        <meshStandardMaterial vertexColors roughness={0.92} metalness={0.03} flatShading />
      </mesh>
      <mesh geometry={geometry} position={[0, 0.004, 0]}>
        <meshBasicMaterial color={palette.wire} wireframe transparent opacity={0.04} depthWrite={false} />
      </mesh>
      <mesh ref={waterRef} rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.16, 0]}>
        <planeGeometry args={[MAP_WIDTH, MAP_DEPTH]} />
        <meshStandardMaterial
          color={palette.water}
          transparent
          opacity={palette.waterOpacity}
          roughness={0.22}
          metalness={0.18}
        />
      </mesh>
      <mesh position={[0, -0.43, 0]}>
        <boxGeometry args={[MAP_WIDTH + 0.16, 0.48, MAP_DEPTH + 0.16]} />
        <meshStandardMaterial color={palette.base} roughness={0.86} />
      </mesh>
      <mesh position={[0, -0.68, 0]}>
        <boxGeometry args={[MAP_WIDTH + 0.04, 0.08, MAP_DEPTH + 0.04]} />
        <meshStandardMaterial color={palette.trim} roughness={0.55} metalness={0.35} />
      </mesh>
    </group>
  );
}

function FloatingClouds({ seed, palette, reduceMotion }: { seed: number; palette: Scene3DPalette; reduceMotion: boolean }) {
  const groupRef = useRef<THREE.Group>(null);
  const clouds = useMemo(
    () =>
      Array.from({ length: 4 }, (_, index) => ({
        x: (randomAt(seed, index * 5 + 31) - 0.5) * (MAP_WIDTH - 1.2),
        y: 1.05 + randomAt(seed, index * 5 + 32) * 0.45,
        z: (randomAt(seed, index * 5 + 33) - 0.5) * (MAP_DEPTH - 1.0),
        scale: 0.55 + randomAt(seed, index * 5 + 34) * 0.45,
        speed: 0.08 + randomAt(seed, index * 5 + 35) * 0.06,
      })),
    [seed],
  );

  useFrame(({ clock }) => {
    if (!groupRef.current || reduceMotion) return;
    groupRef.current.children.forEach((child, index) => {
      const c = clouds[index];
      const range = MAP_WIDTH * 0.55;
      child.position.x = ((c.x + clock.elapsedTime * c.speed + range) % (range * 2)) - range;
      child.position.y = c.y + Math.sin(clock.elapsedTime * 0.7 + index * 1.4) * 0.03;
    });
  });

  return (
    <group ref={groupRef}>
      {clouds.map((cloud, index) => (
        <group key={index} position={[cloud.x, cloud.y, cloud.z]} scale={cloud.scale}>
          <mesh position={[0, 0, 0]}>
            <icosahedronGeometry args={[0.18, 0]} />
            <meshStandardMaterial color={palette.cloud} transparent opacity={0.42} roughness={1} flatShading />
          </mesh>
          <mesh position={[0.16, -0.02, 0.04]} scale={0.78}>
            <icosahedronGeometry args={[0.16, 0]} />
            <meshStandardMaterial color={palette.cloud} transparent opacity={0.38} roughness={1} flatShading />
          </mesh>
          <mesh position={[-0.14, -0.03, -0.02]} scale={0.72}>
            <icosahedronGeometry args={[0.15, 0]} />
            <meshStandardMaterial color={palette.cloud} transparent opacity={0.35} roughness={1} flatShading />
          </mesh>
        </group>
      ))}
    </group>
  );
}

function Decor({ seed, palette }: { seed: number; palette: Scene3DPalette }) {
  const pieces = useMemo(() => {
    return Array.from({ length: 34 }, (_, index) => {
      const x = (randomAt(seed, index * 3) - 0.5) * (MAP_WIDTH - 0.7);
      const z = (randomAt(seed, index * 3 + 1) - 0.5) * (MAP_DEPTH - 0.6);
      const y = terrainHeight(x, z, seed);
      const mountain = y > 0.09 && randomAt(seed, index * 3 + 2) > 0.45;
      return {
        x,
        z,
        y,
        mountain,
        scale: 0.65 + randomAt(seed, index + 80) * 0.75,
        rotation: randomAt(seed, index + 120) * Math.PI,
      };
    }).filter((piece) => piece.y > -0.08);
  }, [seed]);

  return (
    <group>
      {pieces.map((piece, index) => (
        <group
          key={index}
          position={[piece.x, piece.y, piece.z]}
          rotation={[0, piece.rotation, 0]}
          scale={piece.scale}
        >
          {piece.mountain ? (
            <>
              <mesh position={[0, 0.28, 0]}>
                <coneGeometry args={[0.27, 0.62, 5]} />
                <meshStandardMaterial color={palette.mountain} roughness={0.95} flatShading />
              </mesh>
              <mesh position={[0, 0.49, 0]}>
                <coneGeometry args={[0.115, 0.24, 5]} />
                <meshStandardMaterial color={palette.snow} roughness={0.75} flatShading />
              </mesh>
            </>
          ) : (
            <>
              <mesh position={[0, 0.1, 0]}>
                <cylinderGeometry args={[0.022, 0.032, 0.2, 6]} />
                <meshStandardMaterial color="#5d4935" roughness={1} />
              </mesh>
              <mesh position={[0, 0.25, 0]}>
                <coneGeometry args={[0.135, 0.28, 7]} />
                <meshStandardMaterial color={palette.pine} roughness={0.95} flatShading />
              </mesh>
              <mesh position={[0, 0.39, 0]}>
                <coneGeometry args={[0.095, 0.22, 7]} />
                <meshStandardMaterial color={palette.meadow} roughness={0.95} flatShading />
              </mesh>
            </>
          )}
        </group>
      ))}
    </group>
  );
}

export default function JourneyMapScenery({
  seed,
  palette,
  reduceMotion = false,
}: {
  seed: number;
  palette: Scene3DPalette;
  reduceMotion?: boolean;
}) {
  return (
    <>
      <Terrain seed={seed} palette={palette} />
      <Decor seed={seed} palette={palette} />
      <FloatingClouds seed={seed} palette={palette} reduceMotion={reduceMotion} />
    </>
  );
}
