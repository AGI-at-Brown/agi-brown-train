#!/usr/bin/env python3
"""View a local Nsight Systems report in a browser."""

import argparse
import json
import sqlite3
import subprocess
import tempfile
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


PAGE = """<!doctype html>
<meta charset="utf-8">
<title>Nsight Systems Timeline</title>
<style>
body{font:15px system-ui;background:#111827;color:#e5e7eb;margin:24px}
button{padding:6px 12px;margin-right:6px}
canvas{display:block;width:100%;background:#172033;cursor:grab}
#viewport{max-height:75vh;overflow:auto}
#details{white-space:pre-wrap}
section{background:#172033;padding:16px;margin:16px 0;border-radius:8px}
h2{font-size:18px;margin-top:0}
table{width:100%;border-collapse:collapse}
th,td{text-align:right;padding:6px 10px;border-bottom:1px solid #35415a}
th:first-child,td:first-child{text-align:left;overflow-wrap:anywhere;max-width:55vw}
select{margin:0 12px 0 6px}
</style>
<h1>Nsight Systems Timeline</h1>
<section>
<h2>GPU activity</h2>
<p id="gpu-activity"></p>
<h2>Kernel hotspots</h2>
<p>Up to 20 kernels ranked by summed duration across GPUs and streams.</p>
<table><thead><tr><th>Kernel</th><th>Calls</th><th>Total</th><th>Average</th><th>Longest</th></tr></thead>
<tbody id="hotspots"></tbody></table>
<p id="highlight" hidden></p>
</section>
<h2>Timeline</h2>
<label>Tracks <select id="track-type">
<option value="gpu">GPU activity</option><option value="">All tracks</option>
<option value="NVTX">NVTX ranges</option><option value="CUDA">CUDA API</option>
</select></label>
<button id="in">Zoom in</button><button id="out">Zoom out</button>
<button id="reset">Fit tracks</button><button id="full">Full capture</button>
<p id="range">Loading trace…</p>
<div id="viewport"><canvas></canvas></div>
<p id="details">Scroll to zoom at the pointer. Drag to pan. Hover for event details.</p>
<script id="trace-data" type="application/json">__TRACE_DATA__</script>
<script>
function main() {
  const data = document.querySelector('#trace-data');
  const {tracks, duration, gpuActivity, hotspots} = JSON.parse(data.textContent);
  data.remove();
  const canvas = document.querySelector('canvas');
  const ctx = canvas.getContext('2d');
  const range = document.querySelector('#range');
  const details = document.querySelector('#details');
  const left = 235, row = 30, top = 28;
  const trackType = document.querySelector('#track-type');
  const blockSize = 256;
  const blockEnds = new WeakMap();
  let visibleTracks = [];
  let start = 0, span = duration, drag, selectedKernel;
  const width = () => Math.max(1, canvas.clientWidth - left);
  const ms = value => (value / 1e6).toLocaleString(undefined, {
    maximumFractionDigits: 6
  }) + ' ms';
  document.querySelector('#gpu-activity').textContent = gpuActivity.length
    ? gpuActivity.map(([device, busy]) =>
        `GPU ${device}: ${(100 * busy / duration).toFixed(1)}% of capture running kernels (${ms(busy)})`
      ).join(' · ')
    : 'No GPU kernel activity was captured.';
  const hotspotRows = document.querySelector('#hotspots');
  for (const [name, count, total, longest] of hotspots) {
    const tr = hotspotRows.insertRow();
    const button = document.createElement('button');
    button.textContent = name;
    button.onclick = () => {
      selectedKernel = selectedKernel === name ? undefined : name;
      const status = document.querySelector('#highlight');
      status.hidden = selectedKernel === undefined;
      status.textContent = selectedKernel ? 'Highlighted on timeline: ' + selectedKernel : '';
      if (selectedKernel && trackType.value !== 'gpu') {
        trackType.value = 'gpu';
        selectTracks();
      } else {
        draw();
      }
    };
    tr.insertCell().append(button);
    for (const value of [count.toLocaleString(), ms(total), ms(total / count), ms(longest)]) {
      tr.insertCell().textContent = value;
    }
  }
  if (!hotspots.length) hotspotRows.insertRow().insertCell().textContent = 'No kernels captured.';
  function selectTracks() {
    const type = trackType.value;
    visibleTracks = tracks.filter(([label]) =>
      type === 'gpu' ? label.startsWith('GPU ') : label.startsWith(type));
    for (const [, events] of visibleTracks) {
      if (blockEnds.has(events)) continue;
      const ends = [];
      for (let i = 0; i < events.length; i += blockSize) {
        let end = 0;
        for (let j = i; j < Math.min(i + blockSize, events.length); j++) {
          end = Math.max(end, events[j][1]);
        }
        ends.push(end);
      }
      blockEnds.set(events, ends);
    }
    fitTracks();
  }
  function fitTracks() {
    let first = duration, last = 0;
    for (const [, events] of visibleTracks) {
      first = Math.min(first, events[0][0]);
      for (const end of blockEnds.get(events)) last = Math.max(last, end);
    }
    if (visibleTracks.length) {
      const padding = (last - first) * 0.01;
      const begin = Math.max(0, first - padding);
      navigate(begin, Math.min(duration, last + padding) - begin);
    } else {
      navigate(0, duration);
    }
  }
  function draw() {
    const ratio = devicePixelRatio || 1;
    const height = top + visibleTracks.length * row;
    canvas.style.height = height + 'px';
    canvas.width = canvas.clientWidth * ratio;
    canvas.height = height * ratio;
    ctx.scale(ratio, ratio);
    ctx.font = '12px system-ui';
    ctx.fillStyle = '#e5e7eb';
    for (let i = 0; i <= 4; i++) {
      const x = left + (width() - 70) * i / 4;
      ctx.fillText(ms(start + (x - left) * span / width()), x, 18);
    }
    visibleTracks.forEach(([label, events], index) => {
      const y = top + index * row;
      ctx.fillStyle = index % 2 ? '#202b42' : '#182238';
      ctx.fillRect(0, y, canvas.clientWidth, row);
      ctx.fillStyle = '#e5e7eb';
      ctx.fillText(label, 8, y + 19, left - 16);
      ctx.save();
      ctx.beginPath();
      ctx.rect(left, y, width(), row);
      ctx.clip();
      const color = ['#5eead4', '#93c5fd', '#fbbf24', '#c4b5fd'][index % 4];
      const highlighting = selectedKernel !== undefined && label.startsWith('GPU kernels');
      ctx.fillStyle = color;
      const scale = width() / span;
      const ends = blockEnds.get(events);
      for (let block = 0; block < ends.length; block++) {
        const first = block * blockSize;
        if (events[first][0] > start + span) break;
        if (ends[block] < start) continue;
        for (let i = first; i < Math.min(first + blockSize, events.length); i++) {
          const [a, b, name] = events[i];
          if (a > start + span) break;
          if (b < start) continue;
          if (highlighting) ctx.fillStyle = name === selectedKernel ? '#fbbf24' : '#425471';
          ctx.fillRect(left + (a - start) * scale, y + 7,
                       Math.max(1, (b - a) * scale), 16);
        }
      }
      ctx.restore();
    });
    range.textContent = ms(start) + ' – ' + ms(start + span) + ' relative to first event';
    if (!visibleTracks.length) range.textContent += ' · No matching tracks';
  }
  function navigate(next, size) {
    span = Math.min(duration, Math.max(1, size));
    start = Math.max(0, Math.min(duration - span, next));
    draw();
  }
  document.querySelector('#in').onclick = () => navigate(start + span / 4, span / 2);
  document.querySelector('#out').onclick = () => navigate(start - span / 2, span * 2);
  document.querySelector('#reset').onclick = fitTracks;
  document.querySelector('#full').onclick = () => navigate(0, duration);
  trackType.onchange = selectTracks;
  canvas.addEventListener('wheel', event => {
    if (event.shiftKey) return;
    const x = event.clientX - canvas.getBoundingClientRect().left - left;
    if (x < 0) return;
    event.preventDefault();
    const anchor = Math.min(1, x / width());
    const nextSpan = Math.min(duration, Math.max(1, span * (event.deltaY < 0 ? 0.7 : 1.4)));
    navigate(start + anchor * (span - nextSpan), nextSpan);
  }, {passive: false});
  canvas.onpointerdown = event => {
    drag = [event.clientX, start];
    canvas.setPointerCapture(event.pointerId);
  };
  canvas.onpointerup = canvas.onpointercancel = () => { drag = undefined; };
  canvas.onpointermove = event => {
    if (drag) {
      navigate(drag[1] + (drag[0] - event.clientX) * span / width(), span);
      return;
    }
    const rect = canvas.getBoundingClientRect();
    const track = visibleTracks[Math.floor((event.clientY - rect.top - top) / row)];
    const x = event.clientX - rect.left - left;
    const time = start + x * span / width();
    const hit = x >= 0 && track?.[1].find(([a, b]) =>
      a <= time && Math.max(b, a + span / width()) >= time);
    details.textContent = hit
      ? hit[2] + ' | Start ' + ms(hit[0]) + ' | Duration ' + ms(hit[1] - hit[0])
      : 'Scroll to zoom at the pointer. Drag to pan. Hover for event details.';
  };
  window.addEventListener('resize', draw);
  if (!tracks.some(([label]) => label.startsWith('GPU '))) trackType.value = '';
  selectTracks();
}
try {
  main();
} catch (error) {
  document.querySelector('#range').textContent = 'Could not render trace: ' + error.message;
}
</script>
"""


TABLES = {
    "CUPTI_ACTIVITY_KIND_KERNEL": ("GPU kernels", ("deviceId", "streamId"), ("demangledName", "shortName")),
    "CUPTI_ACTIVITY_KIND_GRAPH_TRACE": ("GPU CUDA graphs", ("deviceId", "streamId"), ()),
    "CUPTI_ACTIVITY_KIND_MEMCPY": ("GPU copies", ("deviceId", "streamId"), ()),
    "CUPTI_ACTIVITY_KIND_MEMSET": ("GPU memory sets", ("deviceId", "streamId"), ()),
    "CUPTI_ACTIVITY_KIND_RUNTIME": ("CUDA runtime", ("globalTid",), ("nameId",)),
    "CUPTI_ACTIVITY_KIND_DRIVER": ("CUDA driver", ("globalTid",), ("nameId",)),
    "NVTX_EVENTS": ("NVTX", ("globalTid",), ("text", "textId")),
    "OSRT_API": ("OS runtime", ("globalTid",), ("nameId",)),
}


def load_trace(path):
    tracks = {}
    kernel_stats = {}
    gpu_activity = {}
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as db:
        tables = {name for (name,) in db.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )}
        strings = dict(db.execute("SELECT id, value FROM StringIds")) if "StringIds" in tables else {}
        for table, (label, groups, names) in TABLES.items():
            if table not in tables:
                continue
            columns = {row[1] for row in db.execute(f'PRAGMA table_info("{table}")')}
            if not {"start", "end"} <= columns:
                continue
            selected = ("start", "end", *groups, *names)
            fields = ", ".join(f'"{c}"' if c in columns else "NULL" for c in selected)
            for start, end, *values in db.execute(
                f'SELECT {fields} FROM "{table}" WHERE start IS NOT NULL ORDER BY start'
            ):
                suffix = " / ".join(str(v) for v in values[:len(groups)] if v is not None)
                track = f"{label} · {suffix}" if suffix else label
                name = next(
                    (v if isinstance(v, str) else strings[v]
                     for v in values[len(groups):] if isinstance(v, str) or v in strings),
                    label,
                )
                end = max(start, end or start)
                tracks.setdefault(track, []).append((start, end, name))
                if table == "CUPTI_ACTIVITY_KIND_KERNEL":
                    elapsed = end - start
                    stats = kernel_stats.setdefault(name, [0, 0, 0])
                    stats[0] += 1
                    stats[1] += elapsed
                    stats[2] = max(stats[2], elapsed)
                    device = values[0]
                    busy, previous_end = gpu_activity.get(device, (0, start))
                    gpu_activity[device] = (
                        busy + max(0, end - max(start, previous_end)),
                        max(previous_end, end),
                    )
    if not tracks:
        raise ValueError("The report contains no events in the supported timeline tables.")
    origin = min(events[0][0] for events in tracks.values())
    duration = max(b - origin for events in tracks.values() for _, b, _ in events)
    return json.dumps({
        "duration": max(1, duration),
        "gpuActivity": [[device, busy] for device, (busy, _) in gpu_activity.items()],
        "hotspots": [[name, *stats] for name, stats in
                     sorted(kernel_stats.items(), key=lambda item: item[1][1], reverse=True)[:20]],
        "tracks": [[label, [[a - origin, b - origin, name] for a, b, name in events]]
                   for label, events in tracks.items()],
    }).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Path to a .nsys-rep or exported .sqlite file")
    parser.add_argument("--port", type=int, default=0, help="Local port, default is automatic")
    parser.add_argument("--no-open", action="store_true", help="Print the URL without opening it")
    args = parser.parse_args()
    report = args.report.expanduser().resolve()
    if not report.is_file():
        parser.error(f"File does not exist: {report}")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            sqlite_export = report.with_suffix(".sqlite")
            if report.suffix.lower() == ".sqlite":
                trace = load_trace(report)
            elif sqlite_export.is_file() and sqlite_export.stat().st_mtime_ns >= report.stat().st_mtime_ns:
                print(f"Using SQLite export {sqlite_export}", flush=True)
                trace = load_trace(sqlite_export)
            else:
                sqlite_path = Path(tmp) / "trace.sqlite"
                subprocess.run(
                    ["nsys", "export", "--type", "sqlite", "--output", str(sqlite_path), str(report)],
                    check=True,
                )
                trace = load_trace(sqlite_path)
    except FileNotFoundError:
        parser.exit(1, "nsys was not found on PATH. Install Nsight Systems or supply an exported .sqlite file.\n")
    except (subprocess.CalledProcessError, sqlite3.Error, ValueError) as error:
        parser.exit(1, f"{error}\n")

    # Keep trace data inside the HTML response so it also works through path-prefixed proxies.
    # Escape '<' to keep event names from closing the JSON script element.
    page_start, page_end = PAGE.encode().split(b"__TRACE_DATA__", 1)
    page_parts = (page_start, trace.replace(b"<", b"\\u003c"), page_end)
    page_size = sum(map(len, page_parts))

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                parts, size, content_type = page_parts, page_size, "text/html; charset=utf-8"
            elif self.path == "/trace.json":
                parts, size, content_type = (trace,), len(trace), "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(size))
            self.end_headers()
            for part in parts:
                self.wfile.write(part)

    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, flush=True)
        if not args.no_open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
