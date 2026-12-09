// Where is the house on screen in Google Street View?
//
// A Street View address looks like
//   https://www.google.com/maps/@47.6563012,-122.3562034,3a,75y,182.4h,88.1t/... (or 54a,90y,90t, no heading)
// which holds the camera position, the field of view (75y, degrees), the direction the camera looks
// (182.4h, degrees clockwise from north) and its tilt (88.1t, 90 is level). From that and the house's
// outline (latitude, longitude points from the city's building layer) the house corners can be placed
// on screen with a simple pinhole camera. Nothing is read from the picture itself.
//
// It is an approximation: the camera is assumed 2.5 m above the street and the house a fixed height,
// and the street position in the address can be a few metres off.

export const CAMERA_HEIGHT_M = 2.5;
export const HOUSE_HEIGHT_M = 7;
export const MAX_DISTANCE_M = 120;
// Google's "y" value is treated as the vertical field of view. See the check in docs (real Chrome).
export const FOV_IS_VERTICAL = true;

export function parseStreetViewCamera(url) {
  // Seen in practice: "3a,75y,182.4h,88.1t" and "54a,90y,90t" (no heading part when the camera faces north).
  const match = /@(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?),\d+(?:\.\d+)?a,(\d+(?:\.\d+)?)y(?:,(-?\d+(?:\.\d+)?)h)?(?:,(\d+(?:\.\d+)?)t)?/.exec(url || "");
  if (!match) return null;
  const [lat, lng, fov] = match.slice(1, 4).map(Number);
  const heading = match[4] === undefined ? 0 : Number(match[4]);
  const tilt = match[5] === undefined ? 90 : Number(match[5]);
  if (!(fov > 0 && fov < 180)) return null;
  return { lat, lng, fov, heading, tilt };
}

function toLocal(lat, lng, up, camera) {
  return [
    (lng - camera.lng) * 111320 * Math.cos((camera.lat * Math.PI) / 180),   // east
    (lat - camera.lat) * 110540,                                             // north
    up - CAMERA_HEIGHT_M,                                                    // up
  ];
}

// One point in metres around the camera to screen pixels, or null when it is behind the camera.
export function projectPoint(local, camera, width, height) {
  const h = (camera.heading * Math.PI) / 180;
  const p = ((camera.tilt - 90) * Math.PI) / 180;
  const forward = [Math.sin(h) * Math.cos(p), Math.cos(h) * Math.cos(p), Math.sin(p)];
  const right = [Math.cos(h), -Math.sin(h), 0];
  const up = [-Math.sin(h) * Math.sin(p), -Math.cos(h) * Math.sin(p), Math.cos(p)];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const z = dot(local, forward);
  if (z < 0.5) return null;
  const half = ((camera.fov * Math.PI) / 180) / 2;
  const focal = (FOV_IS_VERTICAL ? height / 2 : width / 2) / Math.tan(half);
  return [width / 2 + (focal * dot(local, right)) / z, height / 2 - (focal * dot(local, up)) / z];
}

// Smallest convex shape around the points (monotone chain).
export function convexHull(points) {
  const pts = points.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  if (pts.length < 3) return pts;
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower = [];
  for (const p of pts) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
    lower.push(p);
  }
  const upper = [];
  for (const p of pts.slice().reverse()) {
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
    upper.push(p);
  }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}

// house: { lat, lng, outline: [[lat, lng], ...] or null, heightM: metres from the county record or null }.
// Returns { kind: "shape", points } when the house is in view, { kind: "edge", side } when it is off to one
// side or behind, or null when the camera is too far away or this is not Street View.
export function locateHouse(camera, house, width, height) {
  if (!camera || !house) return null;
  const top = house.heightM > 0 ? house.heightM : HOUSE_HEIGHT_M;
  const centre = toLocal(house.lat, house.lng, 0, camera);
  const distance = Math.hypot(centre[0], centre[1]);
  if (distance > MAX_DISTANCE_M) return null;
  const ring = house.outline && house.outline.length >= 3 ? house.outline : null;
  const corners = [];
  if (ring) {
    for (const [lat, lng] of ring) {
      corners.push(toLocal(lat, lng, 0, camera), toLocal(lat, lng, top, camera));
    }
  } else {
    // No outline: a 10 m wide, house-high box facing the camera at the house position.
    const side = [centre[1] / distance * 5, -centre[0] / distance * 5];
    for (const s of [1, -1]) {
      for (const up of [0, top]) {
        corners.push([centre[0] + s * side[0], centre[1] + s * side[1], up - CAMERA_HEIGHT_M]);
      }
    }
  }
  const projected = corners.map((c) => projectPoint(c, camera, width, height));
  const visible = projected.filter((p) => p !== null);
  const onScreen = visible.some((p) => p[0] >= 0 && p[0] <= width && p[1] >= 0 && p[1] <= height);
  if (visible.length === projected.length && onScreen) {
    return { kind: "shape", points: convexHull(visible), distance };
  }
  // Off screen: say which way to turn. Bearing to the house compared with the camera heading.
  const bearing = (Math.atan2(centre[0], centre[1]) * 180) / Math.PI;
  const turn = ((bearing - camera.heading + 540) % 360) - 180;
  return { kind: "edge", side: turn < 0 ? "left" : "right", distance };
}
