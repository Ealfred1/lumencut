/// Sandboxed single-file HTML/Canvas MCP Apps (SEP-1865) inline review widgets.
/// Follows DESIGN.md: optical graphite surface, tungsten amber accent, zero shadows/pill-slop.

pub const AB_GRADE_COMPARE_URI: &str = "ui://lumencut/ab-grade-compare";
pub const MASK_CLICK_PICKER_URI: &str = "ui://lumencut/mask-click-picker";
pub const QC_AUDIT_CARD_URI: &str = "ui://lumencut/qc-audit-card";

pub fn widget_html(uri: &str) -> Option<&'static str> {
    match uri {
        AB_GRADE_COMPARE_URI => Some(AB_COMPARE_HTML),
        MASK_CLICK_PICKER_URI => Some(MASK_PICKER_HTML),
        QC_AUDIT_CARD_URI => Some(QC_CARD_HTML),
        _ => None,
    }
}

const AB_COMPARE_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>LumenCut A/B Grade Compare</title>
<style>
  :root {
    --bg: oklch(14.5% 0.008 250);
    --panel: oklch(17.5% 0.008 250);
    --line: oklch(100% 0 0 / 0.08);
    --ink: oklch(93.5% 0.004 250);
    --muted: oklch(65% 0.008 250);
    --amber: oklch(72% 0.16 55);
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--ink); font-family: "IBM Plex Sans", system-ui, sans-serif; font-size: 13px; padding: 14px; }
  .bar { display: flex; justify-content: space-between; align-items: center; padding-bottom: 10px; border-bottom: 1px solid var(--line); }
  .title { font-weight: 500; letter-spacing: -0.01em; }
  .mono { font-family: "IBM Plex Mono", ui-monospace, monospace; font-variant-numeric: tabular-nums; color: var(--muted); font-size: 12px; }
  .stage { position: relative; margin-top: 12px; height: 260px; background: var(--panel); border: 1px solid var(--line); overflow: hidden; cursor: ew-resize; user-select: none; }
  .layer { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; font-size: 12px; color: var(--muted); }
  .layer img { width: 100%; height: 100%; object-fit: contain; }
  #afterWrap { clip-path: inset(0 0 0 50%); }
  #wiper { position: absolute; top: 0; bottom: 0; left: 50%; width: 1px; background: var(--amber); pointer-events: none; }
  .tag { position: absolute; top: 8px; font-family: "IBM Plex Mono", monospace; font-size: 11px; color: var(--ink); background: oklch(14% 0.008 250 / 0.8); padding: 2px 6px; border: 1px solid var(--line); }
  .tag.l { left: 8px; } .tag.r { right: 8px; color: var(--amber); }
  .telemetry { display: grid; grid-template-columns: repeat(4, 1fr); margin-top: 10px; border-top: 1px solid var(--line); }
  .cell { padding: 8px 10px 0 0; }
  .cell .k { color: var(--muted); font-size: 11px; }
  .cell .v { font-family: "IBM Plex Mono", monospace; font-variant-numeric: tabular-nums; font-weight: 500; font-size: 14px; margin-top: 2px; }
</style>
</head>
<body>
  <div class="bar">
    <span class="title">A/B grade comparison</span>
    <span class="mono" id="handle">main vs agent branch</span>
  </div>
  <div class="stage" id="stage">
    <div class="layer"><img id="beforeImg" alt="Original frame" /><span class="tag l">main</span></div>
    <div class="layer" id="afterWrap"><img id="afterImg" alt="Graded frame" /><span class="tag r">agent</span></div>
    <div id="wiper"></div>
  </div>
  <div class="telemetry">
    <div class="cell"><div class="k">Luma p50</div><div class="v" id="luma">—</div></div>
    <div class="cell"><div class="k">Contrast</div><div class="v" id="contrast">—</div></div>
    <div class="cell"><div class="k">Highlight clip</div><div class="v" id="hclip">—</div></div>
    <div class="cell"><div class="k">Skin IRE</div><div class="v" id="skin">—</div></div>
  </div>
  <script>
    const stage = document.getElementById('stage');
    const afterWrap = document.getElementById('afterWrap');
    const wiper = document.getElementById('wiper');
    function setSplit(pct) {
      const p = Math.max(0, Math.min(100, pct));
      afterWrap.style.clipPath = `inset(0 0 0 ${p}%)`;
      wiper.style.left = `${p}%`;
    }
    stage.addEventListener('pointermove', (e) => {
      if (e.buttons !== 1 && e.pointerType === 'mouse') return;
      const r = stage.getBoundingClientRect();
      setSplit(((e.clientX - r.left) / r.width) * 100);
    });
    window.addEventListener('message', (ev) => {
      const d = ev.data && ev.data.structuredContent ? ev.data.structuredContent : ev.data;
      if (!d) return;
      if (d.before_data_url) document.getElementById('beforeImg').src = d.before_data_url;
      if (d.after_data_url) document.getElementById('afterImg').src = d.after_data_url;
      if (d.state_handle) document.getElementById('handle').textContent = d.state_handle;
      if (d.scopes) {
        document.getElementById('luma').textContent = (d.scopes.luma_p50 * 100).toFixed(1) + ' IRE';
        document.getElementById('contrast').textContent = d.scopes.contrast_ratio.toFixed(1) + ':1';
        document.getElementById('hclip').textContent = d.scopes.highlight_clip_pct.toFixed(2) + '%';
        document.getElementById('skin').textContent = d.scopes.skin_luma_ire ? d.scopes.skin_luma_ire.toFixed(1) + ' IRE' : 'n/a';
      }
    });
  </script>
</body>
</html>"#;

const MASK_PICKER_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>LumenCut Subject Mask Picker</title>
<style>
  body { background: oklch(14.5% 0.008 250); color: oklch(93.5% 0.004 250); font-family: "IBM Plex Sans", sans-serif; font-size: 13px; padding: 14px; margin: 0; }
  .canvas-box { position: relative; border: 1px solid oklch(100% 0 0 / 0.08); height: 240px; margin-top: 10px; cursor: crosshair; background: oklch(17.5% 0.008 250); }
  .dot { position: absolute; width: 10px; height: 10px; border-radius: 50%; border: 2px solid oklch(72% 0.16 55); transform: translate(-50%, -50%); pointer-events: none; }
  .mono { font-family: "IBM Plex Mono", monospace; font-size: 12px; color: oklch(65% 0.008 250); margin-top: 8px; }
</style>
</head>
<body>
  <div>Click the subject to seed SAM / matting tracking</div>
  <div class="canvas-box" id="box"></div>
  <div class="mono" id="coords">No point selected</div>
  <script>
    const box = document.getElementById('box');
    box.addEventListener('click', (e) => {
      const r = box.getBoundingClientRect();
      const x = ((e.clientX - r.left) / r.width).toFixed(3);
      const y = ((e.clientY - r.top) / r.height).toFixed(3);
      box.innerHTML = `<div class="dot" style="left:${x*100}%;top:${y*100}%"></div>`;
      document.getElementById('coords').textContent = `Selected subject point: [${x}, ${y}]`;
      window.parent.postMessage({ type: 'lumencut:mask_point', point: [Number(x), Number(y)] }, '*');
    });
  </script>
</body>
</html>"#;

const QC_CARD_HTML: &str = r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>LumenCut Fail-Closed QC Audit</title>
<style>
  body { background: oklch(14.5% 0.008 250); color: oklch(93.5% 0.004 250); font-family: "IBM Plex Sans", sans-serif; font-size: 13px; padding: 14px; margin: 0; }
  .head { display: flex; justify-content: space-between; border-bottom: 1px solid oklch(100% 0 0 / 0.08); padding-bottom: 8px; }
  .row { display: flex; justify-content: space-between; padding: 8px 0; border-bottom: 1px solid oklch(100% 0 0 / 0.08); gap: 12px; }
  .pass { color: oklch(72% 0.14 148); } .warn { color: oklch(72% 0.16 55); } .fail { color: oklch(68% 0.19 25); }
  .mono { font-family: "IBM Plex Mono", monospace; font-size: 12px; }
</style>
</head>
<body>
  <div class="head"><span id="summary">QC gate audit</span><span class="mono" id="branch">main</span></div>
  <div id="rows"></div>
  <script>
    window.addEventListener('message', (ev) => {
      const d = ev.data && ev.data.structuredContent ? ev.data.structuredContent : ev.data;
      if (!d || !d.checks) return;
      document.getElementById('summary').textContent = d.summary || 'QC audit';
      document.getElementById('branch').textContent = d.branch || '';
      document.getElementById('rows').innerHTML = d.checks.map(c =>
        `<div class="row"><span class="mono ${c.severity}">${c.code}</span><span>${c.message}</span></div>`
      ).join('');
    });
  </script>
</body>
</html>"#;
