// Runs only on Google Maps pages (see "matches" in manifest.json).
//
// It reads one thing from the page: its address (URL). It does not read the map picture, Street View
// imagery, search text or anything else on the page, and it sends the URL only to the HomeLens side
// panel of this extension. Google Maps changes its URL without reloading the page, so the URL is
// checked on a short timer.
//
// It also draws one thing: when the side panel has priced a house and you look at it in Street View, a
// see-through outline over the spot where that house should be (see lib/street_view.js). The outline is
// placed from the camera position and direction in the URL and the house's building outline, not from
// the picture.
(() => {
  let lastUrl = null;
  let house = null;          // { lat, lng, outline, address } from the side panel, or null
  let geometry = null;       // lib/street_view.js, loaded when first needed
  let overlay = null;

  function report() {
    if (location.href === lastUrl) {
      return;
    }
    lastUrl = location.href;
    draw();
    try {
      // Fails harmlessly when the side panel is closed.
      chrome.runtime.sendMessage({ type: "homelens:url", url: lastUrl }).catch(() => {});
    } catch (error) {
      // The extension was reloaded. This old script stops quietly.
      clearInterval(timer);
      clear();
    }
  }

  function clear() {
    if (overlay) {
      overlay.remove();
      overlay = null;
    }
  }

  function svgElement(tag, attributes) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
    return node;
  }

  async function draw() {
    if (!house) {
      clear();
      return;
    }
    if (!geometry) {
      geometry = await import(chrome.runtime.getURL("lib/street_view.js"));
    }
    const camera = geometry.parseStreetViewCamera(location.href);
    const width = window.innerWidth;
    const height = window.innerHeight;
    const found = geometry.locateHouse(camera, house, width, height);
    clear();
    if (!found) {
      return;
    }
    overlay = document.createElement("div");
    overlay.id = "homelens-overlay";
    overlay.setAttribute("aria-hidden", "true");
    Object.assign(overlay.style, {
      position: "fixed", inset: "0", pointerEvents: "none", zIndex: "2147483000",
    });
    const svg = svgElement("svg", { width: String(width), height: String(height),
                                    viewBox: "0 0 " + width + " " + height });
    let labelX;
    let labelY;
    if (found.kind === "shape") {
      svg.append(svgElement("polygon", {
        points: found.points.map((p) => p[0].toFixed(1) + "," + p[1].toFixed(1)).join(" "),
        fill: "rgba(255, 196, 0, 0.18)", stroke: "#ffc400", "stroke-width": "3", "stroke-linejoin": "round",
      }));
      const top = found.points.reduce((best, p) => (p[1] < best[1] ? p : best), found.points[0]);
      labelX = Math.min(Math.max(top[0], 70), width - 70);
      labelY = Math.max(top[1] - 14, 24);
    } else {
      labelX = found.side === "left" ? 90 : width - 90;
      labelY = height / 2;
    }
    const text = found.kind === "shape" ? "HomeLens: priced house"
      : (found.side === "left" ? "← Priced house" : "Priced house →");
    const label = svgElement("text", { x: labelX.toFixed(0), y: labelY.toFixed(0), "text-anchor": "middle",
                                       "font-family": "system-ui, sans-serif", "font-size": "14",
                                       "font-weight": "700", fill: "#111", stroke: "#ffc400",
                                       "stroke-width": "6", "paint-order": "stroke" });
    label.textContent = text;
    svg.append(label);
    overlay.append(svg);
    document.documentElement.append(overlay);
  }

  chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
    if (!message) return;
    if (message.type === "homelens:get-url") {
      sendResponse({ url: location.href });
    } else if (message.type === "homelens:highlight") {
      house = message.house || null;
      draw();
      sendResponse({ ok: true });
    }
  });

  const timer = setInterval(report, 700);
  window.addEventListener("popstate", report);
  window.addEventListener("resize", () => draw());
  report();
})();
