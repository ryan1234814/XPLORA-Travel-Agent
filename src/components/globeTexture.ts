import * as THREE from 'three';
import { feature, mesh } from 'topojson-client';
import type { GeometryObject, Topology } from 'topojson-specification';
import countriesTopology from 'world-atlas/countries-110m.json';

type Position = [number, number];
type PolygonGeometry = { type: 'Polygon'; coordinates: Position[][] };
type MultiPolygonGeometry = { type: 'MultiPolygon'; coordinates: Position[][][] };

const WIDTH = 2048;
const HEIGHT = 1024;

let cachedTexture: THREE.CanvasTexture | null = null;

function project([lng, lat]: Position): [number, number] {
  return [((lng + 180) / 360) * WIDTH, ((90 - lat) / 180) * HEIGHT];
}

function traceRing(ctx: CanvasRenderingContext2D, ring: Position[]) {
  ring.forEach((coordinate, index) => {
    const [x, y] = project(coordinate);
    if (index === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.closePath();
}

function paintLand(ctx: CanvasRenderingContext2D, topology: Topology) {
  // Draw every country fill first (no seams), then stroke coastlines and borders.
  const collection = feature(topology, topology.objects.countries as GeometryObject) as unknown as {
    type: 'FeatureCollection';
    features: Array<{ geometry: PolygonGeometry | MultiPolygonGeometry | null }>;
  };

  ctx.fillStyle = '#33493f';
  for (const item of collection.features) {
    const geometry = item.geometry;
    if (!geometry) continue;
    if (geometry.type === 'Polygon') {
      ctx.beginPath();
      geometry.coordinates.forEach((ring) => traceRing(ctx, ring));
      ctx.fill('evenodd');
    } else if (geometry.type === 'MultiPolygon') {
      for (const polygon of geometry.coordinates) {
        ctx.beginPath();
        polygon.forEach((ring) => traceRing(ctx, ring));
        ctx.fill('evenodd');
      }
    }
  }

  // Coastlines: thicker warm lines around each country shape.
  ctx.strokeStyle = 'rgba(238, 228, 211, 0.72)';
  ctx.lineWidth = 1.6;
  ctx.lineJoin = 'round';
  for (const item of collection.features) {
    const geometry = item.geometry;
    if (!geometry) continue;
    const polygons = geometry.type === 'Polygon' ? [geometry.coordinates] : geometry.coordinates;
    for (const polygon of polygons) {
      ctx.beginPath();
      polygon.forEach((ring) => traceRing(ctx, ring));
      ctx.stroke();
    }
  }

  // Internal borders: hairline strokes between neighbouring countries.
  const borders = mesh(
    topology,
    topology.objects.countries as GeometryObject,
    (a, b) => a !== b,
  ) as unknown as { type: 'MultiLineString'; coordinates: Position[][] };
  ctx.strokeStyle = 'rgba(238, 228, 211, 0.22)';
  ctx.lineWidth = 0.8;
  for (const line of borders.coordinates) {
    ctx.beginPath();
    line.forEach((coordinate, index) => {
      const [x, y] = project(coordinate);
      if (index === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }
}

/**
 * Builds the paper-atlas Earth texture once: deep pine oceans, moss landmasses
 * and warm chart lines. Kept flat (no gradients) so it belongs to the same
 * ink-and-paper world as the rest of the product.
 */
export function getGlobeTexture(): THREE.CanvasTexture | null {
  if (cachedTexture) return cachedTexture;
  if (typeof document === 'undefined') return null;

  const canvas = document.createElement('canvas');
  canvas.width = WIDTH;
  canvas.height = HEIGHT;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  // Ocean
  ctx.fillStyle = '#10201b';
  ctx.fillRect(0, 0, WIDTH, HEIGHT);

  // Gentle horizontal bands for latitude legibility.
  ctx.fillStyle = 'rgba(238, 228, 211, 0.022)';
  for (let lat = -75; lat <= 75; lat += 15) {
    const [, y] = project([0, lat]);
    ctx.fillRect(0, y - 1, WIDTH, 2);
  }

  // Graticule every 30 degrees.
  ctx.strokeStyle = 'rgba(238, 228, 211, 0.075)';
  ctx.lineWidth = 1;
  for (let lng = -180; lng <= 180; lng += 30) {
    const [x] = project([lng, 0]);
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, HEIGHT);
    ctx.stroke();
  }
  for (let lat = -60; lat <= 60; lat += 30) {
    const [, y] = project([0, lat]);
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(WIDTH, y);
    ctx.stroke();
  }

  const topology = countriesTopology as unknown as Topology;
  paintLand(ctx, topology);

  // Polar caps in a cooler paper white so the poles read cleanly.
  ctx.fillStyle = 'rgba(238, 228, 211, 0.85)';
  ctx.fillRect(0, 0, WIDTH, 16);
  ctx.fillStyle = 'rgba(238, 228, 211, 0.72)';
  ctx.fillRect(0, HEIGHT - 28, WIDTH, 28);

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.wrapS = THREE.RepeatWrapping;
  texture.wrapT = THREE.ClampToEdgeWrapping;
  texture.anisotropy = 8;
  cachedTexture = texture;
  return texture;
}
