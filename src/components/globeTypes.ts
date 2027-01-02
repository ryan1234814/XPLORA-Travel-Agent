export type GlobePoint = {
  id: string;
  name: string;
  lat: number;
  lng: number;
  /** Optional short caption shown in accessible descriptions. */
  meta?: string;
};

export type GlobeRoute = {
  id: string;
  label?: string;
  waypoints: Array<{ name: string; lat: number; lng: number }>;
};

export type GlobeFocus = {
  lat: number;
  lng: number;
  /** Change this key whenever the camera should refocus, even at the same coordinates. */
  key: string;
};

export type GlobeCanvasProps = {
  className?: string;
  points?: GlobePoint[];
  routes?: GlobeRoute[];
  activeRouteId?: string | null;
  selectedPointId?: string | null;
  onSelectPoint?: (id: string) => void;
  focus?: GlobeFocus | null;
  autoRotate?: boolean;
  interactive?: boolean;
  compact?: boolean;
  reduceMotion?: boolean;
  ariaLabel?: string;
};
