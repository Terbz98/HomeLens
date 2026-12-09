// Turns building outlines (latitude, longitude) into SVG paths for the small map in the side panel.
//
// The map is drawn in metres around the house: x to the east, y to the south (SVG's y grows downward).
// Over a few hundred metres the earth is flat enough for this simple projection.

export const VIEW_WIDTH_M = 100;
export const VIEW_HEIGHT_M = 56;

export function toMetres(lat, lng, lat0, lng0) {
  return [(lng - lng0) * 111320 * Math.cos((lat0 * Math.PI) / 180), -(lat - lat0) * 110540];
}

function centre(points) {
  const lat = points.reduce((sum, p) => sum + p[0], 0) / points.length;
  const lng = points.reduce((sum, p) => sum + p[1], 0) / points.length;
  return [lat, lng];
}

// buildings: [{ points: [[lat, lng], ...], house: bool }]. Returns the view box and one path per building.
// The view is centred on the highlighted house, or on the house position when none is highlighted.
export function mapShapes(buildings, lat, lng) {
  const house = buildings.find((b) => b.house);
  const [lat0, lng0] = house ? centre(house.points) : [lat, lng];
  const paths = buildings.map((b) => ({
    house: Boolean(b.house),
    d: b.points.map((p, i) => {
      const [x, y] = toMetres(p[0], p[1], lat0, lng0);
      return (i === 0 ? "M" : "L") + x.toFixed(1) + " " + y.toFixed(1);
    }).join(" ") + " Z",
  }));
  const [pinX, pinY] = toMetres(lat, lng, lat0, lng0);
  return {
    viewBox: [-VIEW_WIDTH_M / 2, -VIEW_HEIGHT_M / 2, VIEW_WIDTH_M, VIEW_HEIGHT_M].join(" "),
    paths,
    pin: house ? null : [pinX, pinY],
  };
}
