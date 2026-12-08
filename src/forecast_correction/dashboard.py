"""Station forecast dashboard (#14): FastAPI app that only reads the dashboard cache (a Modal Dict).

A request never downloads weather or runs a model: the hourly predictor (#13) writes the cache and
this app serves it. Deployed by `modal_web.py`; `create_app` takes any mapping, so tests use a dict.

Cache contract (Dict `forecast-correction-dashboard`), written by #13:

- `"stations"`: `[{"station_id": "98230", "name": "..." or None, "lat": 59.3, "lon": 18.1}]`, the station
  selector and map (from `stations.parquet`; a station without `lat`/`lon` is left off the map).
- `"station:<station_id>"`: the station response (see `EXAMPLE`). `station_id` is a string.
  - `forecasts[]`: `target_at`, `horizon_h`, `temperature_c`, `precipitation_mm_h`; each variable has
    `raw`, `corrected` and `interval_90` (`[lo, hi]`; null or absent = not available yet).
  - `recent_history[]`: earlier issued forecasts, the same items plus `issued_at`, and each
    variable also has `observed` (null until the observation arrives).

Times are ISO 8601 in UTC with `Z` (a naive time breaks `stale` and the page). Numbers are finite or
null: JSON has no inf or NaN, so an infinite conformal half-width (`q = inf`) is written as a null interval.

The API adds `stale`: true when the forecast was issued more than `STALE_AFTER` ago.
"""

from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

DICT_NAME = "forecast-correction-dashboard"
STALE_AFTER = timedelta(hours=2)  # issued hourly, so two hours without a new forecast means the predictor is behind

# the example response agreed in #14 (numbers illustrative; production has all four horizons)
EXAMPLE = {
    "station_id": "98230",
    "issued_at": "2026-11-24T14:00:00Z",
    "model_version": "pilot-v1",
    "forecasts": [{
        "target_at": "2026-11-24T15:00:00Z",
        "horizon_h": 1,
        "temperature_c": {"raw": 3.2, "corrected": 2.8, "interval_90": [1.6, 4.0]},
        "precipitation_mm_h": {"raw": 0.2, "corrected": 0.1, "interval_90": [0.0, 0.6]},
    }],
    "recent_history": [],
}


def is_stale(issued_at: str, now: datetime) -> bool:
    return now - datetime.fromisoformat(issued_at) > STALE_AFTER


def create_app(cache: Mapping, now: Callable[[], datetime] = lambda: datetime.now(UTC)) -> FastAPI:
    """The dashboard over `cache` (a Modal Dict, or a dict in tests). Handlers are sync, so a blocking
    Dict read runs in FastAPI's threadpool."""
    app = FastAPI(title="Station forecast dashboard")

    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        return PAGE

    @app.get("/api/stations")
    def stations() -> list[dict]:
        return cache.get("stations", [])

    @app.get("/api/stations/{station_id}")
    def station(station_id: str) -> dict:
        entry = cache.get(f"station:{station_id}")
        if entry is None:
            raise HTTPException(404, "no forecast issued yet")
        return {**entry, "stale": is_stale(entry["issued_at"], now())}

    return app


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Station forecast</title>
<style>
  body { font: 15px/1.4 system-ui, sans-serif; max-width: 60rem; margin: 2rem auto; padding: 0 1rem; color: #222; }
  table { border-collapse: collapse; margin: .5rem 0 1.5rem; }
  th, td { padding: .25rem .75rem; border-bottom: 1px solid #ddd; text-align: right; white-space: nowrap; }
  th:first-child, td:first-child { text-align: left; }
  .banner { padding: .5rem .75rem; border-radius: 4px; margin: 1rem 0; }
  .stale { background: #fff3cd; } .missing { background: #f8d7da; }
  .pending { color: #888; font-style: italic; }
  .meta { color: #555; }
  svg { display: block; margin-bottom: .25rem; }
  #map { height: 420px; margin: 1rem 0; border-radius: 4px; }
</style>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"
  integrity="sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY=" crossorigin="">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"
  integrity="sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo=" crossorigin=""></script>
</head>
<body>
<h1>Station forecast</h1>
<label>Station <select id="station"></select></label>
<div id="map"></div>
<div id="out"></div>
<script>
const VARS = [["temperature_c", "Temperature (°C)"], ["precipitation_mm_h", "Precipitation (mm/h)"]];
const esc = s => String(s).replace(/[&<>"']/g, c => "&#" + c.charCodeAt(0) + ";");
const num = v => v == null ? '<span class="pending">pending</span>' : (+v).toFixed(1);
const iv = v => v && v.interval_90 ? num(v.interval_90[0]) + " – " + num(v.interval_90[1]) : '<span class="pending">pending</span>';
const time = t => new Date(t).toISOString().slice(0, 16).replace("T", " ") + " UTC";

function chart(fs, key) {  // raw and corrected across horizons, with the 90 % band where available
  const W = 360, H = 120, P = 24;
  const ys = fs.flatMap(f => [f[key].raw, f[key].corrected, ...(f[key].interval_90 || [])]).filter(v => v != null);
  if (!ys.length) return "";
  const lo = Math.min(...ys), hi = Math.max(...ys), span = hi - lo || 1;
  const x = i => fs.length < 2 ? W / 2 : P + i * (W - 2 * P) / (fs.length - 1);
  const y = v => H - P - (v - lo) / span * (H - 2 * P);
  const line = (k, style) => '<polyline fill="none" ' + style + ' points="' +
    fs.map((f, i) => f[key][k] == null ? "" : x(i) + "," + y(f[key][k])).join(" ") + '"/>' +
    fs.map((f, i) => f[key][k] == null ? "" : '<circle r="3" cx="' + x(i) + '" cy="' + y(f[key][k]) + '" ' + style + '/>').join("");
  const band = fs.map((f, i) => f[key].interval_90 ? '<line stroke="#cfe2ff" stroke-width="12" x1="' + x(i) + '" x2="' + x(i) +
    '" y1="' + y(f[key].interval_90[0]) + '" y2="' + y(f[key].interval_90[1]) + '"/>' : "").join("");
  const labels = fs.map((f, i) => '<text x="' + x(i) + '" y="' + (H - 6) + '" font-size="11" text-anchor="middle">+' + f.horizon_h + ' h</text>').join("");
  return '<svg width="' + W + '" height="' + H + '" role="img" aria-label="raw and corrected forecast by horizon">' + band +
    line("raw", 'stroke="#888" stroke-dasharray="4 3" fill="#888"') + line("corrected", 'stroke="#0d6efd" fill="#0d6efd"') +
    labels + '<text x="2" y="12" font-size="11">' + hi.toFixed(1) + '</text><text x="2" y="' + (H - P) + '" font-size="11">' + lo.toFixed(1) + '</text></svg>' +
    '<div class="meta">dashed grey: raw MEPS · blue: corrected · bar: 90 % interval</div>';
}

function render(d) {
  const fs = [...d.forecasts].sort((a, b) => a.horizon_h - b.horizon_h);
  let h = '<p class="meta">Issued ' + time(d.issued_at) + " · model " + esc(d.model_version) + "</p>";
  if (d.stale) h += '<div class="banner stale">Stale: no forecast issued since ' + time(d.issued_at) + ". The hourly update may have failed; this is the last successful forecast.</div>";
  for (const [key, label] of VARS) {
    h += "<h2>" + label + "</h2>" + chart(fs, key) + "<table><tr><th>Target</th><th>Horizon</th><th>Raw</th><th>Corrected</th><th>90 % interval</th></tr>" +
      fs.map(f => "<tr><td>" + time(f.target_at) + "</td><td>+" + f.horizon_h + " h</td><td>" + num(f[key].raw) + "</td><td>" + num(f[key].corrected) + "</td><td>" + iv(f[key]) + "</td></tr>").join("") + "</table>";
  }
  h += "<h2>Recent forecasts vs observations</h2>";
  if (!d.recent_history.length) h += '<p class="pending">No history yet: observations arrive after the target hour.</p>';
  else h += "<table><tr><th>Target</th><th>Horizon</th><th>Issued</th>" + VARS.map(([, l]) => '<th colspan="4">' + l + "</th>").join("") + "</tr>" +
    "<tr><th></th><th></th><th></th>" + VARS.map(() => "<th>Raw</th><th>Corrected</th><th>90 %</th><th>Observed</th>").join("") + "</tr>" +
    [...d.recent_history].sort((a, b) => b.target_at.localeCompare(a.target_at) || a.horizon_h - b.horizon_h).map(r => "<tr><td>" + time(r.target_at) + "</td><td>+" + r.horizon_h + " h</td><td>" + time(r.issued_at) + "</td>" +
      VARS.map(([k]) => "<td>" + num(r[k].raw) + "</td><td>" + num(r[k].corrected) + "</td><td>" + iv(r[k]) + "</td><td>" + num(r[k].observed) + "</td>").join("") + "</tr>").join("") + "</table>";
  return h;
}

const sel = document.getElementById("station"), out = document.getElementById("out");
const markers = {};
let map = null;
function mark(id) {  // highlight the selected station and bring it into view
  for (const [k, m] of Object.entries(markers)) m.setStyle(k === id ? { color: "#dc3545", fillColor: "#dc3545", radius: 8 } : { color: "#0d6efd", fillColor: "#0d6efd", radius: 5 });
  if (markers[id]) { markers[id].bringToFront(); if (!map.getBounds().contains(markers[id].getLatLng())) map.panTo(markers[id].getLatLng()); }
}
async function show(id) {
  if (map) mark(id);
  history.replaceState(null, "", "?station=" + encodeURIComponent(id));
  const r = await fetch("api/stations/" + encodeURIComponent(id));
  out.innerHTML = r.ok ? render(await r.json()) : '<div class="banner missing">No forecast issued yet for this station.</div>';
}
(async () => {
  const list = await (await fetch("api/stations")).json();
  if (!list.length) { out.innerHTML = '<div class="banner missing">No stations in the cache yet.</div>'; return; }
  list.sort((a, b) => (a.name || a.station_id).localeCompare(b.name || b.station_id));
  sel.innerHTML = list.map(s => '<option value="' + esc(s.station_id) + '">' + esc(s.name ? s.name + " (" + s.station_id + ")" : s.station_id) + "</option>").join("");
  const want = new URLSearchParams(location.search).get("station");
  if (want && list.some(s => s.station_id === want)) sel.value = want;
  sel.onchange = () => show(sel.value);
  const placed = list.filter(s => s.lat != null && s.lon != null);
  if (window.L && placed.length) {  // no map when Leaflet could not load or no station has coordinates
    map = L.map("map");
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 18, attribution: "&copy; OpenStreetMap contributors" }).addTo(map);
    for (const s of placed) markers[s.station_id] = L.circleMarker([s.lat, s.lon], { weight: 2, fillOpacity: .7 })
      .bindTooltip(esc(s.name || s.station_id)).on("click", () => { sel.value = s.station_id; show(s.station_id); }).addTo(map);
    map.fitBounds(placed.map(s => [s.lat, s.lon]), { padding: [20, 20], maxZoom: 8 });
  } else document.getElementById("map").remove();
  show(sel.value);
})();
</script>
</body>
</html>
"""
