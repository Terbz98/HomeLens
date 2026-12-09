// The small house map: projection and which shape is highlighted.
import assert from "node:assert/strict";
import { test } from "node:test";

import { mapShapes, toMetres } from "../lib/house_map.js";

test("about 111 m per 0.001 degree of latitude, and east is right, north is up", () => {
  const [x, y] = toMetres(47.657, -122.355, 47.656, -122.356);
  assert.ok(Math.abs(y + 110.5) < 1);          // north of the centre is negative y (up)
  assert.ok(Math.abs(x - 74.9) < 1);           // 0.001 degree of longitude at 47.656 N is about 75 m
});

test("the map centres on the highlighted house and draws every building", () => {
  const square = (lat, lng) => [[lat, lng], [lat, lng + 0.0001], [lat + 0.0001, lng + 0.0001], [lat + 0.0001, lng]];
  const shapes = mapShapes([{ points: square(47.656, -122.356), house: false },
                            { points: square(47.6562, -122.3562), house: true }], 47.6562, -122.3562);
  assert.equal(shapes.paths.length, 2);
  assert.deepEqual(shapes.paths.map((p) => p.house), [false, true]);
  assert.equal(shapes.pin, null);
  assert.match(shapes.paths[1].d, /^M-3\.\d -?[0-9.]+ L/);    // the house sits around the middle
  assert.equal(shapes.viewBox, "-50 -28 100 56");
});

test("without a highlighted outline a pin marks the house position", () => {
  const shapes = mapShapes([{ points: [[47.6, -122.3], [47.6, -122.2999], [47.6001, -122.3]], house: false }], 47.6, -122.3);
  assert.deepEqual(shapes.pin.map((v) => Math.abs(Math.round(v))), [0, 0]);
});
