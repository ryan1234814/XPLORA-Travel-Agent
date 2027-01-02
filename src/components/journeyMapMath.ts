import * as THREE from 'three';

export type MapWaypoint = {
  name: string;
  lat: number;
  lng: number;
  caption?: string;
};

export const MAP_WIDTH = 7.2;
export const MAP_DEPTH = 4.4;

export function seedFromString(value: string): number {
  let hash = 2166136261;
  for (let i = 0; i < value.length; i += 1) {
    hash ^= value.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return (hash >>> 0) / 4294967295;
}

/** Deterministic rolling terrain. Keeping this pure makes the route and land agree. */
export function terrainHeight(x: number, z: number, seed: number): number {
  const broad = Math.sin(x * 1.18 + seed * 4.2) * Math.cos(z * 1.34 - seed * 2.7) * 0.21;
  const detail = Math.sin(x * 3.05 + z * 2.1 + seed * 8) * 0.075;
  const ridge = Math.pow(Math.max(0, Math.cos(x * 0.82 - seed * 3) * Math.sin(z * 0.9 + seed)), 2) * 0.22;
  return broad + detail + ridge - 0.07;
}

/** Fit real waypoint coordinates onto the small, art-directed 3D relief. */
export function layoutWaypoints(waypoints: MapWaypoint[]): THREE.Vector3[] {
  if (waypoints.length === 0) return [];
  const lats = waypoints.map((point) => point.lat);
  const lngs = waypoints.map((point) => point.lng);
  const minLat = Math.min(...lats);
  const maxLat = Math.max(...lats);
  const minLng = Math.min(...lngs);
  const maxLng = Math.max(...lngs);
  const latSpan = Math.max(0.001, maxLat - minLat);
  const lngSpan = Math.max(0.001, maxLng - minLng);
  const midLat = (minLat + maxLat) / 2;
  const midLng = (minLng + maxLng) / 2;

  return waypoints.map((point) => {
    const x = waypoints.length === 1 ? 0 : ((point.lng - midLng) / lngSpan) * 4.8;
    const z = waypoints.length === 1 ? 0 : -((point.lat - midLat) / latSpan) * 2.55;
    return new THREE.Vector3(x, 0, z);
  });
}

export function routeCurveFor(waypoints: MapWaypoint[], seed: number): THREE.CatmullRomCurve3 | null {
  if (waypoints.length < 2) return null;
  const layout = layoutWaypoints(waypoints);
  const lifted = layout.map((point) => {
    const y = terrainHeight(point.x, point.z, seed) + 0.34;
    return new THREE.Vector3(point.x, y, point.z);
  });

  // A two-stop route still gets a graceful arc instead of a flat straight line.
  if (lifted.length === 2) {
    const [a, b] = lifted;
    const middle = a.clone().add(b).multiplyScalar(0.5);
    const dx = b.x - a.x;
    const dz = b.z - a.z;
    middle.x += -dz * 0.12;
    middle.z += dx * 0.12;
    middle.y = Math.max(a.y, b.y) + 0.5;
    return new THREE.CatmullRomCurve3([a, middle, b], false, 'catmullrom', 0.45);
  }

  return new THREE.CatmullRomCurve3(lifted, false, 'catmullrom', 0.35);
}

export function terrainColor(height: number, target = new THREE.Color()): THREE.Color {
  if (height < -0.12) return target.set('#b8a77d');
  if (height < 0.12) return target.set('#71846a');
  if (height < 0.3) return target.set('#586c59');
  return target.set('#8d8877');
}