"""Station forecast dashboard (#14): FastAPI app that only reads the dashboard cache (a Modal Dict).

A request never downloads weather or runs a model: the hourly predictor (#13) writes the cache and
this app serves it. Deployed by `modal_web.py`; `create_app` takes any mapping, so tests use a dict.

Cache contract (Dict `forecast-correction-dashboard`), written by #13:

- `"stations"`: `[{"station_id": "98230", "name": "..." or None, "lat": 59.3, "lon": 18.1, "corrected_temperature_c":
  {"1": -1.2, "6": ..., "12": ..., "24": ...}}]`, the station selector and map (from `stations.parquet`; a station
  without `lat`/`lon` is left off the map). `corrected_temperature_c` (by horizon) labels the map; absent = no label.
- `"station:<station_id>"`: the station response: `station_id` (a string), `issued_at`, `model_version`, and:
  - `forecasts[]`: `target_at`, `horizon_h`, `temperature_c`, `precipitation_mm_h`; each variable has
    `raw`, `corrected` and `interval_90` (`[lo, hi]`; null or absent = not available yet).
  - `recent_history[]`: earlier issued forecasts, the same items plus `issued_at`, and each
    variable also has `observed` (null until the observation arrives).
  - `performance`: `{"days": 7, "by_horizon": [{"horizon_h": 1, "temperature_c": {"n", "mae_raw",
    "mae_corrected", "coverage"}, "precipitation_mm_h": {...}}]}` over the forecasts verified in that window.
  - `timeline[]`: the +1 h forecasts of that window, as `recent_history` items (for the chart over time).
- `"performance"`: the same `performance` over all stations, plus `"stations"`: how many were scored.

WeatherNext 2 extension (#17), an offline evaluation written by `modal_wn2::wn2_dashboard` and refreshed daily
by `modal_wn2::refresh_dashboard` (`wn2/dashboard_entries.py`), not by the hourly predictor; the page hides the
section without it:

- `"wn2"`: `about` (text), `splits` (`{"val", "test"}` date ranges), `head` / `head_label` (the WN2 run shown),
  `models[]` (`key`, `label`, `val_score`, `test_score`, `shown`; score = the selection rule's mean RMSE skill),
  `effect` (per arm of `wn2/runs.py`: `{"label", "val" | "test": {"per_seed": [...], "mean", "seed_spread"}}`: head − control),
  `test_by_horizon[]` (`horizon_h`, and per variable `{"n", "raw", "transformer", "wn2"}`: test-year MAE),
  `stations`, `generated_at`.
- `"wn2:station:<station_id>"`: `{"station_id", "test_by_horizon": [...]}` for one station.

Times are ISO 8601 in UTC with `Z` (a naive time breaks `stale` and the page). Numbers are finite or
null: JSON has no inf or NaN, so an infinite conformal half-width (`q = inf`) is written as a null interval.

The API adds `stale`: true when the forecast was issued more than `STALE_AFTER` ago.
"""

from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
STALE_AFTER = timedelta(hours=2)  # issued hourly, so two hours without a new forecast means the predictor is behind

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

    @app.get("/api/performance")
    def performance() -> dict | None:
        return cache.get("performance")

    @app.get("/api/stations/{station_id}")
    def station(station_id: str) -> dict:
        entry = cache.get(f"station:{station_id}")
        if entry is None:
            raise HTTPException(404, "no forecast issued yet")
        return {**entry, "stale": is_stale(entry["issued_at"], now())}

    @app.get("/api/wn2")
    def wn2() -> dict | None:
        return cache.get("wn2")

    @app.get("/api/wn2/stations/{station_id}")
    def wn2_station(station_id: str) -> dict:
        entry = cache.get(f"wn2:station:{station_id}")
        if entry is None:
            raise HTTPException(404, "no WN2 evaluation for this station")
        return entry

    return app


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Corrected station forecasts</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600;700&family=Barlow+Condensed:wght@600;700&display=swap" rel="stylesheet">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"
  integrity="sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY=" crossorigin="">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"
  integrity="sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo=" crossorigin=""></script>
<style>
  :root { --navy: #0e3a5c; --navy-2: #164a72; --ink: #13202b; --muted: #55636f; --line: #dde3e8; --soft: #eef1f4;
    --mint: #9fe0b8; --mint-bg: #e3f3e9; --ours: #1f6fb2; --meps: #7d8b99; --amber: #8a5a00; --amber-bg: #fff1cc;
    --cond: "Barlow Condensed", "Arial Narrow", system-ui, sans-serif; }
  * { box-sizing: border-box; }
  html, body { margin: 0; height: 100%; }
  body { font: 15px/1.45 Barlow, system-ui, sans-serif; color: var(--ink); background: #fff; font-variant-numeric: tabular-nums; }
  ::selection { background: var(--mint); color: var(--ink); }
  :focus-visible { outline: 3px solid var(--mint); outline-offset: 2px; }
  .sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); white-space: nowrap; }
  .app { display: grid; grid-template-columns: minmax(0, 1fr) minmax(500px, 40%); height: 100dvh; }
  .mapcol { display: grid; grid-template-rows: auto 1fr auto; background: var(--navy); color: #fff; min-height: 0; }
  .maphead { display: flex; justify-content: space-between; align-items: center; gap: 1rem; padding: 18px 24px; }
  h1 { font: 700 30px/1 var(--cond); margin: 0; letter-spacing: .01em; }
  h1 span { display: block; font: 500 14px/1.3 Barlow, sans-serif; color: #bcd0df; margin-top: 6px; letter-spacing: 0; }
  .seg { display: inline-flex; background: rgba(255,255,255,.12); border-radius: 8px; padding: 4px; border: 0; margin: 0; }
  .seg label { position: relative; }
  .seg input { position: absolute; opacity: 0; inset: 0; margin: 0; cursor: pointer; }
  .seg span { display: block; font-weight: 600; padding: 6px 14px; border-radius: 6px; color: #dce8f1; transition: background .2s, color .2s; }
  .seg input:checked + span { background: #fff; color: var(--navy); }
  .seg input:focus-visible + span { outline: 3px solid var(--mint); outline-offset: 1px; }
  .seg.light { background: var(--soft); }
  .seg.light span { color: var(--muted); }
  .seg.light input:checked + span { background: var(--navy); color: #fff; }
  #map { min-height: 0; background: #d4e4ec; }
  .legend { display: flex; align-items: center; gap: 14px; padding: 12px 24px; font-size: 13px; color: #dce8f1; flex-wrap: wrap; }
  .scale { display: flex; border-radius: 4px; overflow: hidden; }
  .scale i { width: 30px; height: 10px; }
  .scale-labels { display: flex; gap: 0; font-size: 12px; }
  .tag { background: none; border: 0; }
  .tag b { position: absolute; transform: translate(-50%, -50%); display: block; min-width: 40px; padding: 3px 7px; border-radius: 8px;
    font: 700 19px/1.1 var(--cond); text-align: center; box-shadow: 0 1px 3px rgba(14,58,92,.35); cursor: pointer; white-space: nowrap; }
  .ready .tag b { transition: background .25s, color .25s; }  /* only on horizon changes, not the first paint */
  .tag.mini b { min-width: 0; width: 10px; height: 10px; padding: 0; border-radius: 50%; font-size: 0; box-shadow: 0 0 0 1.5px rgba(255,255,255,.8); }
  .tag.sel b { background: #fff !important; color: var(--navy) !important; font-size: 24px; border: 3px solid var(--mint); padding: 3px 9px; }
  .tag em { position: absolute; transform: translate(-50%, 15px); display: none; font: 700 12.5px/1 Barlow, sans-serif; font-style: normal; color: var(--navy);
    white-space: nowrap; paint-order: stroke; -webkit-text-stroke: 3px rgba(255,255,255,.92); pointer-events: none; }
  .tag.named em { display: block; }
  .tag.sel em { transform: translate(-50%, 22px); font-size: 14px; }
  .tag.mini em { display: none; }
  .tag.mini { z-index: 0 !important; }
  .tag:not(.mini) { z-index: 500 !important; }
  .tag.named:not(.mini) { z-index: 600 !important; }
  .tag.sel { z-index: 1000 !important; }
  .leaflet-container { font: inherit; }
  @media (prefers-reduced-motion: reduce) { .ready .tag b, .seg span { transition: none; } }

  .panel { overflow-y: auto; padding: 24px 28px 40px; scrollbar-color: #b6c3cc transparent; }
  .pick { display: flex; align-items: center; gap: 10px; font-size: 13px; font-weight: 600; color: var(--muted); }
  select { font: 500 15px Barlow, sans-serif; color: var(--ink); padding: 7px 10px; border: 1px solid #c5ced6; border-radius: 6px; background: #fff; flex: 1; min-width: 0; }
  .st { display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem; margin: 22px 0 16px; }
  h2 { font: 700 36px/1 var(--cond); margin: 0; }
  .st p { color: var(--muted); font-size: 13.5px; margin: 6px 0 0; }
  .chip { font-size: 12.5px; font-weight: 600; padding: 5px 11px; border-radius: 99px; white-space: nowrap; }
  .chip.ok { color: #1f6f43; background: var(--mint-bg); }
  .chip.stale { color: var(--amber); background: var(--amber-bg); }
  .banner { padding: 10px 14px; border-radius: 8px; margin: 0 0 16px; font-size: 14px; }
  .banner.stale { background: var(--amber-bg); color: #5c3c00; }
  .banner.missing { background: var(--soft); color: var(--ink); margin-top: 22px; }
  .strip { display: grid; grid-template-columns: repeat(4, 1fr); border: 1px solid var(--line); border-radius: 10px; overflow: hidden; }
  .strip > div { padding: 12px 14px; border-left: 1px solid var(--line); min-width: 0; }
  .strip > div:first-child { border-left: 0; background: #f2f7fb; }
  .strip small { display: block; color: var(--muted); font-size: 12.5px; font-weight: 600; }
  .strip b { display: block; font: 700 34px/1.1 var(--cond); color: var(--navy); margin: 2px 0 4px; }
  .strip span { display: block; font-size: 12.5px; color: var(--muted); }
  .strip .rg { color: #7d8b99; }
  .strip .nw { display: inline; white-space: nowrap; color: inherit; }
  .strip .pr { margin-top: 6px; padding-top: 6px; border-top: 1px solid var(--soft); color: var(--ink); }
  .how { background: var(--navy); color: #dce8f1; border-radius: 10px; padding: 16px 20px; margin: 18px 0 8px;
    display: grid; grid-template-columns: 1fr auto; gap: 16px; align-items: center; }
  .how p { margin: 0; max-width: 46ch; }
  .how b { font: 700 40px/1 var(--cond); color: var(--mint); text-align: right; }
  .how b small { display: block; font: 600 14px Barlow, sans-serif; color: #dce8f1; margin-top: 4px; }
  .bar { display: flex; justify-content: space-between; align-items: center; gap: 1rem; margin: 28px 0 10px; }
  h3 { font-size: 13px; font-weight: 700; text-transform: uppercase; letter-spacing: .07em; color: var(--muted); margin: 26px 0 8px; }
  .bar h3 { margin: 0; }
  h4 { font-size: 14px; font-weight: 600; margin: 16px 0 4px; }
  table { border-collapse: collapse; width: 100%; }
  th { font-size: 12.5px; color: var(--muted); font-weight: 600; text-align: right; padding: 6px 8px; border-bottom: 1px solid var(--line); }
  td { padding: 7px 8px; border-bottom: 1px solid var(--soft); text-align: right; white-space: nowrap; }
  th:first-child, td:first-child { text-align: left; }
  .m { color: var(--meps); }
  .c { color: var(--navy); font-weight: 700; }
  td small, .d { color: var(--meps); font-size: 12.5px; font-weight: 400; }
  td.w { background: var(--mint-bg); }
  td.w .m { color: var(--ink); font-weight: 700; }
  .better { color: #1f6f43; font-weight: 700; }
  .worse { color: #b3261e; }
  .pending { color: var(--meps); font-style: italic; font-weight: 400; }
  .note { color: var(--muted); font-size: 13px; margin: 6px 0 0; }
  .hist tbody { border-bottom: 2px solid var(--line); }
  .hist td.t, .hist td.o { vertical-align: top; border-bottom: 0; }
  .hist td.t b { display: block; font-weight: 700; }
  .hist td.o { font-weight: 700; border-right: 1px solid var(--line); }
  .hist td.h, .hist th:nth-child(3) { text-align: left; padding-left: 12px; }
  details summary { cursor: pointer; color: var(--navy); font-weight: 600; margin: 12px 0; }
  .chart { width: 100%; height: auto; display: block; }
  .wide { overflow-x: auto; }
  .wn2t td:first-child { white-space: normal; }  /* long run labels wrap, so the score columns stay in view */
  .key { display: flex; gap: 16px; flex-wrap: wrap; font-size: 13px; color: var(--muted); margin-top: 4px; }
  .key i { display: inline-block; width: 18px; height: 0; border-top: 2px solid; vertical-align: middle; margin-right: 6px; }

  @media (max-width: 960px) {
    .app { display: block; height: auto; }
    .mapcol { height: 78svh; }
    .maphead { flex-direction: column; align-items: flex-start; gap: 10px; padding: 12px 16px; }
    h1 { font-size: 24px; }
    h1 span { font-size: 13px; }
    h2 { font-size: 28px; }
    .legend { padding: 10px 16px; }
    .panel { overflow: visible; padding: 18px 16px 32px; }
    .strip { grid-template-columns: repeat(2, 1fr); }
    .strip > div:nth-child(3) { border-left: 0; }
    .strip > div:nth-child(n+3) { border-top: 1px solid var(--line); }
    .how { grid-template-columns: 1fr; }
    .how b { text-align: left; }
  }
</style>
</head>
<body>
<div class="app">
  <section class="mapcol" aria-label="Map of stations">
    <header class="maphead">
      <h1>Corrected forecast<span id="sub">SMHI stations · MEPS corrected by our model · Swedish time</span></h1>
      <fieldset class="seg" id="hz"><legend class="sr">Forecast horizon on the map</legend></fieldset>
    </header>
    <div id="map"></div>
    <div class="legend"><span>−15°</span><span class="scale" id="scale" aria-hidden="true"></span><span>15°</span><span id="legend-text"></span></div>
  </section>
  <main class="panel">
    <label class="pick">Station <select id="station"></select></label>
    <div id="out" aria-live="polite"></div>
  </main>
</div>
<script>
const HORIZONS = [1, 6, 12, 24];
const VARS = { temperature_c: { label: "Temperature", unit: "°C", d: 1 }, precipitation_mm_h: { label: "Precipitation", unit: "mm/h", d: 2 } };
const STEPS = [[-15, "#3b3a8f", "#fff"], [-10, "#2f55a8", "#fff"], [-5, "#3a78c2", "#fff"], [0, "#8cbbe3", "#0e2235"],
  [5, "#f3d36b", "#0e2235"], [10, "#f0a04b", "#0e2235"], [15, "#e06b3c", "#0e2235"], [Infinity, "#c8443a", "#fff"]];
const TZ = "Europe/Stockholm";
const fmt = (o) => new Intl.DateTimeFormat("en-GB", { timeZone: TZ, ...o });
const hm = fmt({ hour: "2-digit", minute: "2-digit" }), day = fmt({ weekday: "short", day: "numeric", month: "short" }), wd = fmt({ weekday: "short" });
const dayKey = t => fmt({ year: "numeric", month: "2-digit", day: "2-digit" }).format(new Date(t));
const clock = t => hm.format(new Date(t));
const when = (t, ref) => (ref && dayKey(t) === dayKey(ref) ? "" : day.format(new Date(t)) + ", ") + clock(t);
const esc = s => String(s).replace(/[&<>"']/g, c => "&#" + c.charCodeAt(0) + ";");
const minus = s => s.replace("-", "−");
const num = (v, d) => v == null ? '<span class="pending">pending</span>' : minus((+(+v).toFixed(d) === 0 ? 0 : +v).toFixed(d));  // no "−0.0"
const sgn = (v, d) => { const s = (+v).toFixed(d); return +s === 0 ? "±" + Math.abs(+s).toFixed(d) : (v > 0 ? "+" : "−") + Math.abs(v).toFixed(d); };
const step = v => STEPS.find(s => v < s[0]);
const deg = v => minus(String(Math.round(v) || 0)) + "°";

const ANCHORS = ["Abisko", "Gällivare", "Luleå", "Lycksele", "Storlien", "Sveg", "Mora", "Gävle", "Uppsala", "Stockholm", "Norrköping", "Göteborg", "Visby", "Växjö", "Malmö"];
let ANCHOR = {};  // station_id -> short city name for the tags that carry a name
let STATIONS = [], ALL = null, CUR = null, SEL = null, H = 1, VAR = "temperature_c", map = null;
let WN2 = null, WN2_STATION = null;  // the WeatherNext 2 extension's offline evaluation (null: not in the cache) and this station's part
const markers = {};
const sel = document.getElementById("station"), out = document.getElementById("out");

document.getElementById("hz").insertAdjacentHTML("beforeend", HORIZONS.map(h =>
  '<label><input type="radio" name="hz" value="' + h + '"' + (h === H ? " checked" : "") + '><span>+' + h + ' h</span></label>').join(""));
document.getElementById("hz").onchange = e => { H = +e.target.value; paintMap(); };
document.getElementById("scale").innerHTML = STEPS.map(s => '<i style="background:' + s[1] + '"></i>').join("");

function strip(d) {  // the issued forecast: corrected temperature large, MEPS and the 90 % range small, precipitation below
  const fs = [...d.forecasts].sort((a, b) => a.horizon_h - b.horizon_h);
  return '<div class="strip">' + fs.map(f => {
    const t = f.temperature_c || {}, p = f.precipitation_mm_h || {};
    const iv = t.interval_90 ? num(t.interval_90[0], 1) + " to " + num(t.interval_90[1], 1) : '<span class="pending">pending</span>';
    return "<div><small>+" + f.horizon_h + " h · " + (dayKey(f.target_at) === dayKey(d.issued_at) ? "" : wd.format(new Date(f.target_at)) + " ") + clock(f.target_at) + "</small><b>" + (t.corrected == null ? "–" : minus(t.corrected.toFixed(1)) + "°") +
      "</b><span>MEPS " + num(t.raw, 1) + ' °C</span><span class="rg">90 % range<br><span class="nw">' + iv + '</span></span><span class="pr">' + num(p.corrected, 2) + " mm/h</span><span>MEPS " + num(p.raw, 2) + "</span></div>";
  }).join("") + "</div>";
}

function how(p) {  // one sentence on the +1 h temperature at this station; the tables below have the rest
  const r = p && p.by_horizon && p.by_horizon.find(x => x.horizon_h === 1), s = r && r.temperature_c;
  if (!s || !s.mae_raw) return '<div class="how"><p>Nothing verified yet at this station: a forecast is scored once its target hour has been observed.</p></div>';
  const gain = (1 - s.mae_corrected / s.mae_raw) * 100;
  return '<div class="how"><p>Over the last ' + p.days + " days at this station, the corrected +1 h temperature was off by " + s.mae_corrected.toFixed(2) +
    " °C on average. MEPS was off by " + s.mae_raw.toFixed(2) + " °C.</p><b>" + Math.abs(gain).toFixed(0) + " %<small>" +
    (gain >= 0 ? "smaller error" : "larger error than MEPS") + "</small></b></div>";
}

function perfTable(p, k) {  // per horizon: mean absolute error of MEPS and of the corrected forecast, and 90 % interval coverage
  if (!p || !p.by_horizon || !p.by_horizon.length) return '<p class="pending">Nothing verified yet.</p>';
  const d = VARS[k].d;
  return "<table><tr><th>Horizon</th><th>MEPS error</th><th>Corrected error</th><th>Better by</th><th>In 90 %</th></tr>" +
    p.by_horizon.map(r => { const s = r[k];
      if (!s) return "<tr><td>+" + r.horizon_h + ' h</td><td colspan="4" class="pending">no data</td></tr>';
      const g = s.mae_raw ? (1 - s.mae_corrected / s.mae_raw) * 100 : null;
      return '<tr title="' + s.n + ' hours"><td>+' + r.horizon_h + " h</td><td>" + num(s.mae_raw, d) + "</td><td>" + num(s.mae_corrected, d) + '</td><td class="' +
        (g > 0 ? "better" : g < 0 ? "worse" : "") + '">' + (g == null ? "–" : (g > 0 ? "+" : "−") + Math.abs(g).toFixed(0) + " %") + "</td><td>" +
        (s.coverage == null ? "–" : (100 * s.coverage).toFixed(0) + " %") + "</td></tr>";
    }).join("") + "</table>";
}

function timeline(pts, k) {  // +1 h forecasts against the observation over the performance window
  const ok = pts.filter(p => p[k] && p[k].observed != null).sort((a, b) => a.target_at.localeCompare(b.target_at));
  if (ok.length < 2) return '<p class="pending">Not enough verified hours for a chart yet.</p>';
  const W = 640, H = 200, L = 40, R = 8, T = 10, B = 26, d = VARS[k].d;
  const ts = ok.map(p => Date.parse(p.target_at)), t0 = ts[0], t1 = ts[ts.length - 1];
  const ys = ok.flatMap(p => [p[k].raw, p[k].corrected, p[k].observed]).filter(v => v != null);
  const lo = Math.min(...ys), hi = Math.max(...ys), span = hi - lo || 1;
  const x = t => L + (t - t0) / ((t1 - t0) || 1) * (W - L - R), y = v => T + (hi - v) / span * (H - T - B);
  const line = (key, style) => '<polyline fill="none" stroke-linejoin="round" ' + style + ' points="' +
    ok.filter(p => p[k][key] != null).map(p => x(Date.parse(p.target_at)).toFixed(1) + "," + y(p[k][key]).toFixed(1)).join(" ") + '"/>';
  let ticks = "";
  for (let t = t0; t <= t1; t += 3600e3) if (clock(t) === "00:00") ticks += '<line x1="' + x(t) + '" x2="' + x(t) + '" y1="' + T + '" y2="' + (H - B) + '" stroke="#eef1f4"/><text x="' + x(t) + '" y="' + (H - 8) + '" font-size="12" text-anchor="middle" fill="#55636f">' + day.format(new Date(t)) + "</text>";
  const lab = (v, yy) => '<text x="' + (L - 6) + '" y="' + yy + '" font-size="12" text-anchor="end" fill="#55636f">' + minus(v.toFixed(d)) + "</text>";
  return '<svg class="chart" viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="+1 h forecasts and observations over the last days">' + ticks +
    lab(hi, T + 10) + lab(lo, H - B) + line("raw", 'stroke="#7d8b99" stroke-width="1.5" stroke-dasharray="4 3"') +
    line("corrected", 'stroke="#1f6fb2" stroke-width="1.75"') + line("observed", 'stroke="#13202b" stroke-width="2.25"') + "</svg>" +
    '<div class="key"><span><i style="border-color:#13202b"></i>Observed</span><span><i style="border-color:#7d8b99;border-top-style:dashed"></i>MEPS</span><span><i style="border-color:#1f6fb2"></i>Corrected</span></div>';
}

function cells(x, d) {  // MEPS and corrected with their error against the observation; the closer one shaded
  if (!x) return '<td class="pending">no data</td><td class="pending">no data</td>';
  const o = x.observed;
  if (o == null) return '<td><span class="m">' + num(x.raw, d) + '</span></td><td><span class="c">' + num(x.corrected, d) + "</span></td>";
  const er = x.raw == null ? null : x.raw - o, ec = x.corrected == null ? null : x.corrected - o;
  const a = er == null ? Infinity : +Math.abs(er).toFixed(d), b = ec == null ? Infinity : +Math.abs(ec).toFixed(d);
  const cell = (v, e, cls, win) => "<td" + (win ? ' class="w"' : "") + '><span class="' + cls + '">' + num(v, d) + "</span>" +
    (e == null ? "" : ' <span class="d">(' + sgn(e, d) + ")</span>") + (win ? '<span class="sr"> closer</span>' : "") + "</td>";
  return cell(x.raw, er, "m", a < b) + cell(x.corrected, ec, "c", b < a);
}

function historyTable(rows, k) {  // grouped by target hour: the observation once, then each horizon's MEPS and corrected forecast
  if (!rows.length) return '<p class="pending">No history yet: observations arrive after the target hour.</p>';
  const d = VARS[k].d, groups = {};
  for (const r of rows) (groups[r.target_at] = groups[r.target_at] || []).push(r);
  const keys = Object.keys(groups).sort().reverse();
  const head = "<tr><th>Target</th><th>Observed</th><th>Horizon</th><th>MEPS (Δ)</th><th>Corrected (Δ)</th></tr>";
  let prev = null;
  const body = ks => ks.map(t => { const dk = dayKey(t), showDay = dk !== prev; prev = dk; const g = groups[t].sort((a, b) => a.horizon_h - b.horizon_h), o = g[0][k] && g[0][k].observed;
    return "<tbody>" + g.map((r, i) => "<tr>" + (i ? "" : '<td class="t" rowspan="' + g.length + '"><b>' + clock(t) + "</b>" + (showDay ? "<small>" + day.format(new Date(t)) + "</small>" : "") +
      '</td><td class="o" rowspan="' + g.length + '">' + num(o, d) + "</td>") + '<td class="h">+' + r.horizon_h + " h</td>" + cells(r[k], d) + "</tr>").join("") + "</tbody>";
  }).join("");
  const first = keys.slice(0, 6), rest = keys.slice(6);
  return '<table class="hist">' + head + body(first) + "</table>" +
    (rest.length ? "<details><summary>Show " + rest.length + ' earlier hours</summary><table class="hist">' + head + body(rest) + "</table></details>" : "");
}

function wn2Table(rows, k) {  // test-year mean absolute error per horizon: MEPS, the selected Transformer, the WN2 head
  if (!rows || !rows.length) return '<p class="pending">No test-year rows.</p>';
  const d = VARS[k].d + 1;
  return '<div class="wide"><table><tr><th>Horizon</th><th>MEPS error</th><th>Transformer error</th><th>WN2 head error</th><th>WN2 vs Transformer</th></tr>' +
    rows.map(r => { const s = r[k];
      if (!s || s.transformer == null) return "<tr><td>+" + r.horizon_h + ' h</td><td colspan="4" class="pending">no data</td></tr>';
      const g = s.wn2 != null && s.transformer ? (1 - s.wn2 / s.transformer) * 100 : null;
      const cls = g == null || Math.abs(g) < 0.05 ? "" : g > 0 ? "better" : "worse";  // under 0.05 % is rounding
      return '<tr title="' + s.n + ' hours"><td>+' + r.horizon_h + " h</td><td>" + num(s.raw, d) + "</td><td>" + num(s.transformer, d) + "</td><td>" + num(s.wn2, d) +
        '</td><td class="' + cls + '">' + (g == null ? "–" : cls ? (g > 0 ? "+" : "−") + Math.abs(g).toFixed(1) + " %" : "±" + Math.abs(g).toFixed(1) + " %") + "</td></tr>";
    }).join("") + "</table></div>";
}

function wn2Section(k) {  // the WeatherNext 2 extension: an offline evaluation, never a live forecast
  if (!WN2) return "";
  const v = VARS[k], sc = x => x == null ? "–" : (+x).toFixed(4);
  const eff = (e, split) => !e || !e[split] ? "–" : e[split].per_seed.map(x => x == null ? "–" : sgn(x, 4)).join(", ") +
    "<br><small>seed spread " + sc(e[split].seed_spread) + "</small>";
  let h = '<h3>WeatherNext 2 extension (offline evaluation)</h3><p class="note">' + esc(WN2.about) + "</p>";
  h += '<h4>Scores</h4><div class="wide"><table class="wn2t"><tr><th>Model</th><th>Validation</th><th>Test year</th></tr>' +
    WN2.models.map(m => "<tr><td>" + (m.shown ? "<b>" + esc(m.label) + "</b>" : esc(m.label)) + "</td><td>" + sc(m.val_score) + "</td><td>" + sc(m.test_score) + "</td></tr>").join("") +
    '</table></div><p class="note">Mean RMSE skill over the 8 outputs; higher is better. The validation year (' + esc(WN2.splits.val) + ") decides; the test year (" +
    esc(WN2.splits.test) + ") is reported only.</p>";
  const effects = Object.values(WN2.effect || {});
  if (effects.length) h += '<h4>Effect of the latents (head − control, per seed)</h4><div class="wide"><table class="wn2t"><tr><th>Latents</th><th>Validation</th><th>Test year</th></tr>' +
    effects.map(e => "<tr><td>" + esc(e.label) + "</td><td>" + eff(e, "val") + "</td><td>" + eff(e, "test") + "</td></tr>").join("") + "</table></div>";
  h += "<h4>Test-year average error, this station, " + v.unit + "</h4>" + (WN2_STATION ? wn2Table(WN2_STATION.test_by_horizon, k) : '<p class="pending">No WN2 evaluation for this station.</p>');
  h += "<h4>Test-year average error, all stations" + (WN2.stations ? " (" + WN2.stations + ")" : "") + ", " + v.unit + "</h4>" + wn2Table(WN2.test_by_horizon, k);
  return h + '<p class="note">WN2 head shown: ' + esc(WN2.head_label) + ". Hover a row for the number of hours scored.</p>";
}

function render(d) {
  const s = STATIONS.find(x => x.station_id === d.station_id) || {};
  const k = VAR, v = VARS[k];
  let h = '<div class="st"><div><h2>' + esc(s.name || d.station_id) + "</h2><p>Issued " + when(d.issued_at) +
    '</p></div><span class="chip ' + (d.stale ? "stale" : "ok") + '">' + (d.stale ? "Stale" : "Up to date") + "</span></div>";
  if (d.stale) h += '<div class="banner stale">No forecast issued since ' + when(d.issued_at) + ". The hourly update may have failed; this is the last successful forecast.</div>";
  h += strip(d) + how(d.performance);
  h += '<div class="bar"><h3>Show</h3><fieldset class="seg light" id="var"><legend class="sr">Variable</legend>' + Object.entries(VARS).map(([key, x]) =>
    '<label><input type="radio" name="var" value="' + key + '"' + (key === k ? " checked" : "") + "><span>" + x.label + "</span></label>").join("") + "</fieldset></div>";
  h += "<h3>Recent forecasts vs observed, " + v.unit + '</h3><p class="note">(Δ) = forecast − observed. The shaded one was closer.</p>' + historyTable(d.recent_history || [], k);
  h += "<h3>+1 h forecasts, last " + ((d.performance || ALL || {}).days || 7) + " days</h3>" + timeline(d.timeline || [], k);
  h += "<h3>Average error, last " + ((d.performance || ALL || {}).days || 7) + " days, " + v.unit + "</h3><h4>This station</h4>" + perfTable(d.performance, k) +
    "<h4>All stations" + (ALL && ALL.stations ? " (" + ALL.stations + ")" : "") + "</h4>" + perfTable(ALL, k) +
    '<p class="note">Model ' + esc(d.model_version) + ". Hover a row for the number of hours scored.</p>";
  return h + wn2Section(k);
}
function paint() { if (CUR) { out.innerHTML = render(CUR); document.getElementById("var").onchange = e => { VAR = e.target.value; paint(); }; } }

function paintMap() {  // number tags at the chosen horizon; tags that would overlap shrink to dots
  if (!map) return;
  const any = STATIONS.find(s => s.corrected_temperature_c);
  document.getElementById("legend-text").textContent = !any ? "" : "Corrected temperature at +" + H + " h" + (CUR ? ", " + when(Date.parse(CUR.issued_at) + H * 3600e3) : "");
  for (const s of STATIONS) { const m = markers[s.station_id]; if (!m) continue;
    const v = s.corrected_temperature_c && s.corrected_temperature_c[String(H)], el = m.getElement().querySelector("b"), c = v == null ? ["", "#7d8b99", "#fff"] : step(v);
    el.textContent = v == null ? "" : deg(v); el.style.background = c[1]; el.style.color = c[2];
    const name = s.station_id === SEL ? s.name || s.station_id : ANCHOR[s.station_id];
    m.getElement().querySelector("em").textContent = name || "";
    m.getElement().classList.toggle("sel", s.station_id === SEL);
    m.getElement().classList.toggle("named", !!name);
  }
  declutter();
  requestAnimationFrame(() => document.getElementById("map").classList.add("ready"));
}
function declutter() {  // greedy: a tag (and its name) that would touch one already shown becomes a dot
  const ids = STATIONS.map(s => s.station_id).filter(i => markers[i]);
  const order = [SEL, ...ids.filter(i => ANCHOR[i] && i !== SEL), ...ids.filter(i => !ANCHOR[i] && i !== SEL)];
  for (const id of ids) markers[id].getElement().classList.remove("mini");
  const box = el => { const r = el.getBoundingClientRect(); return [r.left - 3, r.top - 3, r.right + 3, r.bottom + 3]; };
  const boxes = {};
  for (const id of ids) { const e = markers[id].getElement(), b = e.querySelector("b"), n = e.querySelector("em");
    boxes[id] = [box(b), ...(e.classList.contains("named") ? [box(n)] : [])]; }
  const placed = [], hit = (r, q) => r[0] < q[2] && r[2] > q[0] && r[1] < q[3] && r[3] > q[1];
  for (const id of order) { if (!markers[id]) continue;
    const st = STATIONS.find(s => s.station_id === id), has = st.corrected_temperature_c && st.corrected_temperature_c[String(H)] != null;
    const free = id === SEL || (has && !boxes[id].some(r => placed.some(q => hit(r, q))));
    if (free) placed.push(...boxes[id]);
    markers[id].getElement().classList.toggle("mini", !free);
  }
}

async function show(id) {
  SEL = id; sel.value = id;
  history.replaceState(null, "", "?station=" + encodeURIComponent(id));
  const [r, w] = await Promise.all([fetch("api/stations/" + encodeURIComponent(id)),
    WN2 ? fetch("api/wn2/stations/" + encodeURIComponent(id)).catch(() => null) : null]);
  const cur = r.ok ? await r.json() : null, wst = w && w.ok ? await w.json() : null;
  if (SEL !== id) return;  // another station was chosen while this one loaded: don't show the old one
  CUR = cur; WN2_STATION = wst;
  if (CUR) paint(); else out.innerHTML = '<div class="banner missing">No forecast issued yet for this station.</div>' + wn2Section(VAR);
  if (map) { paintMap(); const m = markers[id]; if (m && !map.getBounds().contains(m.getLatLng())) map.panTo(m.getLatLng()); }
}

(async () => {
  const [list, all, wn2] = await Promise.all([fetch("api/stations").then(r => r.json()), fetch("api/performance").then(r => r.json()),
    fetch("api/wn2").then(r => r.ok ? r.json() : null).catch(() => null)]);
  STATIONS = list; ALL = all; WN2 = wn2;
  if (!list.length) { out.innerHTML = '<div class="banner missing">No stations in the cache yet.</div>'; return; }
  document.getElementById("sub").textContent = list.length + " SMHI stations · MEPS corrected by our model · Swedish time";
  list.sort((a, b) => (a.name || a.station_id).localeCompare(b.name || b.station_id, "sv"));
  sel.innerHTML = list.map(s => '<option value="' + esc(s.station_id) + '">' + esc(s.name ? s.name + " (" + s.station_id + ")" : s.station_id) + "</option>").join("");
  const want = new URLSearchParams(location.search).get("station");
  const first = want && list.some(s => s.station_id === want) ? want : (list.find(s => s.station_id === "98230") || list[0]).station_id;
  sel.onchange = () => show(sel.value);
  for (const a of ANCHORS) { const s = list.find(x => x.name && x.name.startsWith(a) && x.lat != null); if (s) ANCHOR[s.station_id] = s.name.split(/[ -]/)[0]; }
  const placed = list.filter(s => s.lat != null && s.lon != null);
  if (window.L && placed.length) {  // no map when Leaflet could not load or no station has coordinates
    map = L.map("map", { zoomControl: false, attributionControl: true });
    L.control.zoom({ position: "bottomright" }).addTo(map);
    L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",  // no place names
      { maxZoom: 16, attribution: "Tiles &copy; Esri &mdash; Esri, HERE, Garmin, &copy; OpenStreetMap contributors" }).addTo(map);
    for (const s of placed) markers[s.station_id] = L.marker([s.lat, s.lon], { keyboard: false, riseOnHover: true,
      icon: L.divIcon({ className: "tag", iconSize: null, html: "<b></b><em></em>" }) })
      .bindTooltip(esc(s.name || s.station_id), { direction: "top", offset: [0, -14] }).on("click", () => show(s.station_id)).addTo(map);
    map.fitBounds(placed.map(s => [s.lat, s.lon]), { padding: [8, 8] });
    map.on("zoomend", declutter);
  } else document.getElementById("map").remove();
  await show(first);
})();
</script>
</body>
</html>
"""
