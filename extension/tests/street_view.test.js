// Placing the house in Street View from the camera in the Google Maps address.
import assert from "node:assert/strict";
import { test } from "node:test";

import { SAMPLE_URLS } from "../dev/sample_urls.js";
import { convexHull, locateHouse, parseStreetViewCamera, projectPoint } from "../lib/street_view.js";

test("reads camera position, field of view, heading and tilt from a Street View address", () => {
  const camera = parseStreetViewCamera(SAMPLE_URLS["Seattle Street View, no address"]);
  assert.deepEqual(camera, { lat: 47.6563012, lng: -122.3562034, fov: 75, heading: 182.4, tilt: 88.1 });
  assert.equal(parseStreetViewCamera(SAMPLE_URLS["Seattle address selected"]), null);   // a normal map view
  // The form Google produced in a real Chrome session: no heading part means facing north.
  assert.deepEqual(parseStreetViewCamera("https://www.google.com/maps/@47.6563522,-122.3559788,54a,90y,90t/data=!3m7!1e1"),
                   { lat: 47.6563522, lng: -122.3559788, fov: 90, heading: 0, tilt: 90 });
});

test("a point straight ahead is in the middle; to the right is right; behind is not drawn", () => {
  const camera = { lat: 47, lng: -122, fov: 90, heading: 0, tilt: 90 };
  const [x, y] = projectPoint([0, 20, 0], camera, 800, 600);        // 20 m north, at camera height
  assert.equal(Math.round(x), 400);
  assert.equal(Math.round(y), 300);
  assert.ok(projectPoint([5, 20, 0], camera, 800, 600)[0] > 400);
  assert.equal(projectPoint([0, -20, 0], camera, 800, 600), null);
});

test("a house ahead becomes a shape on screen; a house behind becomes a turn hint", () => {
  const camera = { lat: 47.6560, lng: -122.3560, fov: 75, heading: 0, tilt: 90 };
  const ring = [[47.65630, -122.35610], [47.65630, -122.35590], [47.65645, -122.35590], [47.65645, -122.35610]];
  const ahead = locateHouse(camera, { lat: 47.65637, lng: -122.3560, outline: ring }, 800, 600);
  assert.equal(ahead.kind, "shape");
  assert.ok(ahead.points.length >= 4);
  assert.ok(ahead.points.every(([x, y]) => x > 0 && x < 800 && y > 0 && y < 600));
  const behind = locateHouse({ ...camera, heading: 180 }, { lat: 47.65637, lng: -122.3560, outline: ring }, 800, 600);
  assert.equal(behind.kind, "edge");
  const toTheRight = locateHouse({ ...camera, heading: -90 }, { lat: 47.65637, lng: -122.3560, outline: null }, 800, 600);
  assert.deepEqual([toTheRight.kind, toTheRight.side], ["edge", "right"]);
  assert.equal(locateHouse(camera, { lat: 47.66, lng: -122.356, outline: null }, 800, 600), null);   // 440 m away
  // A lower house reaches less high on screen (smaller y is higher up).
  const topOf = (shape) => Math.min(...shape.points.map((p) => p[1]));
  const low = locateHouse(camera, { lat: 47.65637, lng: -122.3560, outline: ring, heightM: 4.5 }, 800, 600);
  assert.ok(topOf(low) > topOf(ahead));
});

test("convex hull keeps the outside corners only", () => {
  assert.deepEqual(convexHull([[0, 0], [2, 0], [1, 1], [2, 2], [0, 2]]), [[0, 0], [2, 0], [2, 2], [0, 2]]);
});
