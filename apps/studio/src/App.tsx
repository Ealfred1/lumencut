import { createSignal, createEffect, onMount, For, Show } from "solid-js";
import { invoke } from "@tauri-apps/api/core";
import { open, save } from "@tauri-apps/plugin-dialog";

type ScopesTelemetry = {
  width: number;
  height: number;
  luma_p10: number;
  luma_p50: number;
  luma_p90: number;
  contrast_ratio: number;
  avg_saturation: number;
  shadow_clip_pct: number;
  highlight_clip_pct: number;
  skin_pixel_pct: number;
  skin_luma_ire: number | null;
  skin_hue_delta_deg: number | null;
  hist_r_64: number[];
  hist_g_64: number[];
  hist_b_64: number[];
  hist_luma_64: number[];
};

type QcCheck = {
  code: string;
  severity: "pass" | "warning" | "fail";
  message: string;
  timestamp_s: number | null;
};

type QcReport = {
  passed: boolean;
  branch: string;
  checks: QcCheck[];
  summary: string;
};

type CraftSkill = {
  name: string;
  description: string;
  body: string;
};

type BranchInfo = {
  name: string;
  revision: number;
  handle: string;
  last_message: string;
};

type StudioSnapshot = {
  active_branch: string;
  branches: BranchInfo[];
  project: any;
  gpu_adapter: string;
  mcp_binary: string;
  mcp_http_url: string;
  skills: CraftSkill[];
};

const isTauri = () => typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;

export default function App() {
  const [snap, setSnap] = createSignal<StudioSnapshot | null>(null);
  const [compareBranch, setCompareBranch] = createSignal("main");
  const [viewMode, setViewMode] = createSignal<"graded" | "false_color" | "normals" | "raw">("graded");
  const [inspectorTab, setInspectorTab] = createSignal<"color" | "scopes" | "qc">("color");
  const [splitPct, setSplitPct] = createSignal(50);
  const [playheadS, setPlayheadS] = createSignal(0);

  // Live preview + scopes
  const [beforeImg, setBeforeImg] = createSignal("");
  const [afterImg, setAfterImg] = createSignal("");
  const [scopes, setScopes] = createSignal<ScopesTelemetry | null>(null);
  const [qcReport, setQcReport] = createSignal<QcReport | null>(null);

  // Primary color controls
  const [exposure, setExposure] = createSignal(0.0);
  const [contrast, setContrast] = createSignal(1.0);
  const [tempK, setTempK] = createSignal(6500);
  const [tint, setTint] = createSignal(0.0);
  const [saturation, setSaturation] = createSignal(1.0);
  const [rolloff, setRolloff] = createSignal(0.15);

  // Tier-1 Relight controls
  const [relightEnabled, setRelightEnabled] = createSignal(false);
  const [relightKind, setRelightKind] = createSignal("point");
  const [lightX, setLightX] = createSignal(0.28);
  const [lightY, setLightY] = createSignal(0.25);
  const [lightIntensity, setLightIntensity] = createSignal(0.7);
  const [lightKelvin, setLightKelvin] = createSignal(4200);

  // Modals & status
  const [showMcpModal, setShowMcpModal] = createSignal(false);
  const [selectedSkill, setSelectedSkill] = createSignal<CraftSkill | null>(null);
  const [statusMsg, setStatusMsg] = createSignal("Ready");

  let scopeCanvasRef: HTMLCanvasElement | undefined;
  let stageRef: HTMLDivElement | undefined;

  const activeClip = () => {
    const p = snap()?.project;
    if (!p) return null;
    for (const tr of p.timeline.tracks) {
      for (const it of tr.items) {
        if (it.item_type === "clip" && (!p.selected_clip_id || it.id === p.selected_clip_id)) {
          return it;
        }
      }
    }
    return null;
  };

  async function refreshState() {
    if (!isTauri()) {
      setStatusMsg("Browser preview mode (launch via Tauri for native Metal GPU)");
      return;
    }
    const s = await invoke<StudioSnapshot>("studio_get_state");
    setSnap(s);
    const clip = s.project.timeline.tracks[0]?.items?.[0];
    if (clip?.color_dag?.nodes?.[0]) {
      const n = clip.color_dag.nodes[0];
      setExposure(n.exposure_stops);
      setContrast(n.contrast);
      setTempK(n.temperature_k);
      setTint(n.tint);
      setSaturation(n.saturation);
      setRolloff(n.highlight_rolloff);
    }
    if (clip?.vfx_dag?.relight_lights?.[0]) {
      const l = clip.vfx_dag.relight_lights[0];
      setRelightEnabled(l.enabled);
      setRelightKind(l.kind);
      setLightX(l.position[0]);
      setLightY(l.position[1]);
      setLightIntensity(l.intensity);
      setLightKelvin(l.color_kelvin);
    }
    await renderPreview(s.active_branch);
  }

  async function renderPreview(branchOverride?: string) {
    if (!isTauri()) return;
    const branch = branchOverride ?? snap()?.active_branch ?? "main";
    try {
      const res = await invoke<any>("studio_render_preview", {
        branch,
        compareBranch: compareBranch(),
        timeS: playheadS(),
        viewMode: viewMode(),
      });
      setBeforeImg(res.before_data_url);
      setAfterImg(res.after_data_url);
      setScopes(res.scopes);
    } catch (e: any) {
      setStatusMsg(String(e));
    }
  }

  async function pushGrade() {
    const clip = activeClip();
    const s = snap();
    if (!clip || !s || !isTauri()) return;
    await invoke<StudioSnapshot>("studio_update_grade", {
      args: {
        branch: s.active_branch,
        clip_id: clip.id,
        exposure_stops: exposure(),
        contrast: contrast(),
        temperature_k: tempK(),
        tint: tint(),
        saturation: saturation(),
        highlight_rolloff: rolloff(),
      },
    });
    await renderPreview(s.active_branch);
  }

  async function pushRelight() {
    const clip = activeClip();
    const s = snap();
    if (!clip || !s || !isTauri()) return;
    await invoke<StudioSnapshot>("studio_update_relight", {
      args: {
        branch: s.active_branch,
        clip_id: clip.id,
        enabled: relightEnabled(),
        kind: relightKind(),
        x: lightX(),
        y: lightY(),
        z: 0.65,
        intensity: lightIntensity(),
        color_kelvin: lightKelvin(),
      },
    });
    await renderPreview(s.active_branch);
  }

  async function handleImport(isReference: boolean) {
    if (!isTauri()) return;
    const picked = await open({
      multiple: false,
      filters: [{ name: "Video / Audio", extensions: ["mp4", "mov", "mkv", "webm", "wav", "mp3"] }],
    });
    if (typeof picked === "string") {
      setStatusMsg(isReference ? "Importing reference reel..." : "Importing footage...");
      const next = await invoke<StudioSnapshot>("studio_import_media", {
        path: picked,
        isReference,
      });
      setSnap(next);
      setStatusMsg(`Imported ${picked.split("/").pop()}`);
      await renderPreview(next.active_branch);
    }
  }

  async function handleForkBranch() {
    if (!isTauri()) return;
    const count = (snap()?.branches.length ?? 1);
    const name = `agent/look-${count}`;
    const next = await invoke<StudioSnapshot>("studio_fork_branch", { newBranch: name });
    setSnap(next);
    setCompareBranch("main");
    setStatusMsg(`Forked ${name} from main`);
    await renderPreview(name);
  }

  async function handleCheckout(branch: string) {
    if (!isTauri()) return;
    const next = await invoke<StudioSnapshot>("studio_checkout_branch", { branch });
    setSnap(next);
    await renderPreview(branch);
  }

  async function handleMerge() {
    const s = snap();
    if (!s || s.active_branch === "main" || !isTauri()) return;
    const next = await invoke<StudioSnapshot>("studio_merge_branch", { sourceBranch: s.active_branch });
    setSnap(next);
    setStatusMsg(`Merged ${s.active_branch} into main`);
    await renderPreview("main");
  }

  async function handleRunQc() {
    const s = snap();
    if (!s || !isTauri()) return;
    const rep = await invoke<QcReport>("studio_run_qc", { branch: s.active_branch });
    setQcReport(rep);
    setInspectorTab("qc");
    setStatusMsg(rep.summary);
  }

  async function handleInstallMcp(client: string) {
    if (!isTauri()) return;
    try {
      const res = await invoke<any>("studio_install_mcp", { client });
      setStatusMsg(`Connected MCP to ${client}: ${res.config_path}`);
    } catch (e: any) {
      setStatusMsg(String(e));
    }
  }

  async function handleExport() {
    const s = snap();
    if (!s || !isTauri()) return;
    const target = await save({
      defaultPath: "lumencut_master_10bit.mp4",
      filters: [{ name: "MP4 Video", extensions: ["mp4"] }],
    });
    if (target) {
      try {
        setStatusMsg("Running fail-closed QC & exporting 10-bit master...");
        const msg = await invoke<string>("studio_export_master", {
          branch: s.active_branch,
          outputPath: target,
          use10bit: true,
        });
        setStatusMsg(msg);
      } catch (e: any) {
        setStatusMsg(String(e));
      }
    }
  }

  // Draw live GPU RGB Parade onto scopes canvas whenever telemetry updates
  createEffect(() => {
    const sc = scopes();
    const canvas = scopeCanvasRef;
    if (!sc || !canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    // Subtle 25/50/75 IRE calibration lines
    ctx.strokeStyle = "rgba(255,255,255,0.08)";
    ctx.lineWidth = 1;
    for (const frac of [0.25, 0.5, 0.75]) {
      const y = Math.round(h * frac) + 0.5;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    const channels: [number[], string, number][] = [
      [sc.hist_r_64, "rgba(235, 88, 72, 0.85)", 0],
      [sc.hist_g_64, "rgba(92, 206, 132, 0.85)", w / 3],
      [sc.hist_b_64, "rgba(86, 152, 240, 0.85)", (2 * w) / 3],
    ];
    const colW = w / 3;
    for (const [bins, color, ox] of channels) {
      const maxVal = Math.max(1, ...bins);
      ctx.fillStyle = color;
      const barW = colW / bins.length;
      for (let i = 0; i < bins.length; i++) {
        const bh = (bins[i] / maxVal) * (h - 8);
        ctx.fillRect(ox + i * barW, h - bh, Math.max(1, barW - 0.5), bh);
      }
    }
  });

  onMount(() => {
    refreshState();
  });

  function formatTimecode(s: number) {
    const mins = Math.floor(s / 60);
    const secs = Math.floor(s % 60);
    const frames = Math.floor((s % 1) * 30);
    return `00:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}:${String(frames).padStart(2, "0")}`;
  }

  return (
    <div class="studio-shell">
      {/* Top Studio Bar */}
      <header class="topbar">
        <div class="brand">
          <span class="wordmark">LumenCut</span>
          <span class="gpu-label mono">{snap()?.gpu_adapter ?? "Metal wgpu"}</span>
          <select
            class="branch-select"
            value={snap()?.active_branch ?? "main"}
            onChange={(e) => handleCheckout(e.currentTarget.value)}
            aria-label="Active CRDT branch"
          >
            <For each={snap()?.branches ?? [{ name: "main", revision: 1, handle: "", last_message: "" }]}>
              {(b) => (
                <option value={b.name}>
                  {b.name} (r{b.revision})
                </option>
              )}
            </For>
          </select>
          <button onClick={handleForkBranch}>Fork branch</button>
          <Show when={(snap()?.active_branch ?? "main") !== "main"}>
            <button class="primary" onClick={handleMerge}>
              Merge to main
            </button>
          </Show>
        </div>

        <div class="topbar-group">
          <div class="seg-group" role="group" aria-label="Monitor view mode">
            {(["graded", "false_color", "normals", "raw"] as const).map((m) => (
              <button
                class={viewMode() === m ? "active" : ""}
                onClick={() => {
                  setViewMode(m);
                  renderPreview();
                }}
              >
                {m === "false_color" ? "False color" : m[0].toUpperCase() + m.slice(1)}
              </button>
            ))}
          </div>
          <button onClick={handleRunQc}>Run QC</button>
          <button class="primary" onClick={() => setShowMcpModal(true)}>
            Connect AI (MCP)
          </button>
          <button onClick={handleExport}>Export 10-bit</button>
        </div>
      </header>

      {/* Main 3-Column Bench */}
      <main class="bench">
        {/* Left Media & Craft Skills Rail */}
        <aside class="rail">
          <div class="section-head">
            <span>Media bin</span>
            <button onClick={() => handleImport(false)}>Import</button>
          </div>
          <div class="ledger">
            <For each={Object.values(snap()?.project?.media_assets ?? {}) as any[]}>
              {(asset) => (
                <div class="ledger-row">
                  <div>
                    <div class="row-title">{asset.name}</div>
                    <div class="row-sub mono">
                      {asset.width}×{asset.height} · {asset.bit_depth}b · {asset.duration_s.toFixed(1)}s
                    </div>
                  </div>
                </div>
              )}
            </For>
            <Show when={Object.keys(snap()?.project?.media_assets ?? {}).length === 0}>
              <div class="ledger-row" onClick={() => handleImport(false)}>
                <div>
                  <div class="row-title">Studio Reference Shot</div>
                  <div class="row-sub">Click Import to load local footage</div>
                </div>
              </div>
            </Show>
          </div>

          <div class="section-head">
            <span>Reference styles</span>
            <button onClick={() => handleImport(true)}>Analyze reel</button>
          </div>
          <div class="ledger">
            <For each={Object.values(snap()?.project?.style_blueprints ?? {}) as any[]}>
              {(bp) => (
                <div class="ledger-row">
                  <div>
                    <div class="row-title">{bp.name}</div>
                    <div class="row-sub mono">{bp.color.look_notes}</div>
                  </div>
                </div>
              )}
            </For>
            <Show when={Object.keys(snap()?.project?.style_blueprints ?? {}).length === 0}>
              <div class="ledger-row">
                <div class="row-sub">Drop a reference Reel via MCP or Analyze reel</div>
              </div>
            </Show>
          </div>

          <div class="section-head">
            <span>Craft skills ({snap()?.skills.length ?? 6})</span>
          </div>
          <div class="ledger">
            <For each={snap()?.skills ?? []}>
              {(sk) => (
                <div
                  class={`ledger-row ${selectedSkill()?.name === sk.name ? "active" : ""}`}
                  onClick={() => setSelectedSkill(sk)}
                >
                  <div>
                    <div class="row-title">{sk.name}</div>
                    <div class="row-sub">{sk.description.slice(0, 56)}…</div>
                  </div>
                </div>
              )}
            </For>
          </div>
        </aside>

        {/* Center Monitor with Live A/B Wiper & Relight Gizmo */}
        <section class="monitor-col">
          <div
            class="monitor-stage"
            ref={stageRef}
            onPointerMove={(e) => {
              if (e.buttons !== 1 || !stageRef) return;
              const r = stageRef.getBoundingClientRect();
              const pct = ((e.clientX - r.left) / r.width) * 100;
              setSplitPct(Math.max(0, Math.min(100, pct)));
            }}
          >
            <span class="monitor-tag left">
              {snap()?.active_branch === compareBranch() ? "raw" : compareBranch()}
            </span>
            <span class="monitor-tag right">{snap()?.active_branch ?? "main"}</span>

            <div class="monitor-layer">
              <Show when={beforeImg()}>
                <img src={beforeImg()} alt="Before comparison frame" />
              </Show>
            </div>
            <div
              class="monitor-layer"
              style={{ "clip-path": `inset(0 0 0 ${splitPct()}%)` }}
            >
              <Show when={afterImg()}>
                <img src={afterImg()} alt="Graded and relit frame" />
              </Show>
            </div>

            <div class="ab-wiper" style={{ left: `${splitPct()}%` }}>
              <div class="ab-handle">AB</div>
            </div>

            <Show when={relightEnabled()}>
              <div
                class="relight-gizmo"
                title="Drag to move Tier-1 3D virtual light"
                style={{ left: `${lightX() * 100}%`, top: `${lightY() * 100}%` }}
                onPointerDown={(e) => e.stopPropagation()}
                onPointerMove={(e) => {
                  e.stopPropagation();
                  if (e.buttons !== 1 || !stageRef) return;
                  const r = stageRef.getBoundingClientRect();
                  setLightX(Math.max(0.05, Math.min(0.95, (e.clientX - r.left) / r.width)));
                  setLightY(Math.max(0.05, Math.min(0.95, (e.clientY - r.top) / r.height)));
                  pushRelight();
                }}
              />
            </Show>
          </div>

          <div class="transport">
            <span class="timecode">{formatTimecode(playheadS())}</span>
            <input
              type="range"
              min="0"
              max="8"
              step="0.1"
              value={playheadS()}
              onInput={(e) => {
                setPlayheadS(parseFloat(e.currentTarget.value));
                renderPreview();
              }}
              aria-label="Timeline playhead scrub"
            />
            <span class="row-sub mono">{statusMsg()}</span>
          </div>
        </section>

        {/* Right Inspector: Color/Relight, Live GPU Scopes, QC Audit */}
        <aside class="inspector">
          <div class="tabs">
            <button class={inspectorTab() === "color" ? "active" : ""} onClick={() => setInspectorTab("color")}>
              Color & light
            </button>
            <button class={inspectorTab() === "scopes" ? "active" : ""} onClick={() => setInspectorTab("scopes")}>
              Scopes
            </button>
            <button class={inspectorTab() === "qc" ? "active" : ""} onClick={() => setInspectorTab("qc")}>
              QC audit
            </button>
          </div>

          <Show when={inspectorTab() === "color"}>
            <div class="control-group">
              <div class="group-label">ACES 2.0 primary grade</div>
              <div class="slider-row">
                <div class="slider-meta">
                  <span>Exposure</span>
                  <span class="mono">{exposure().toFixed(2)} stops</span>
                </div>
                <input
                  type="range" min="-2" max="2" step="0.05" value={exposure()}
                  onInput={(e) => { setExposure(parseFloat(e.currentTarget.value)); pushGrade(); }}
                />
              </div>
              <div class="slider-row">
                <div class="slider-meta">
                  <span>Contrast</span>
                  <span class="mono">{contrast().toFixed(2)}</span>
                </div>
                <input
                  type="range" min="0.5" max="1.8" step="0.02" value={contrast()}
                  onInput={(e) => { setContrast(parseFloat(e.currentTarget.value)); pushGrade(); }}
                />
              </div>
              <div class="slider-row">
                <div class="slider-meta">
                  <span>Temperature</span>
                  <span class="mono">{Math.round(tempK())} K</span>
                </div>
                <input
                  type="range" min="3200" max="9500" step="50" value={tempK()}
                  onInput={(e) => { setTempK(parseFloat(e.currentTarget.value)); pushGrade(); }}
                />
              </div>
              <div class="slider-row">
                <div class="slider-meta">
                  <span>Tint</span>
                  <span class="mono">{tint().toFixed(2)}</span>
                </div>
                <input
                  type="range" min="-0.6" max="0.6" step="0.02" value={tint()}
                  onInput={(e) => { setTint(parseFloat(e.currentTarget.value)); pushGrade(); }}
                />
              </div>
              <div class="slider-row">
                <div class="slider-meta">
                  <span>Saturation</span>
                  <span class="mono">{saturation().toFixed(2)}</span>
                </div>
                <input
                  type="range" min="0" max="2" step="0.02" value={saturation()}
                  onInput={(e) => { setSaturation(parseFloat(e.currentTarget.value)); pushGrade(); }}
                />
              </div>
              <div class="slider-row">
                <div class="slider-meta">
                  <span>Highlight roll-off</span>
                  <span class="mono">{rolloff().toFixed(2)}</span>
                </div>
                <input
                  type="range" min="0" max="0.45" step="0.01" value={rolloff()}
                  onInput={(e) => { setRolloff(parseFloat(e.currentTarget.value)); pushGrade(); }}
                />
              </div>
            </div>

            <div class="control-group">
              <div style={{ display: "flex", "justify-content": "space-between", "align-items": "center" }}>
                <span class="group-label">Tier-1 3D relight (60 fps)</span>
                <button
                  class={relightEnabled() ? "primary" : ""}
                  onClick={() => {
                    setRelightEnabled(!relightEnabled());
                    pushRelight();
                  }}
                >
                  {relightEnabled() ? "Active" : "Enable"}
                </button>
              </div>
              <div class="slider-row">
                <div class="slider-meta">
                  <span>Light intensity</span>
                  <span class="mono">{lightIntensity().toFixed(2)}</span>
                </div>
                <input
                  type="range" min="0" max="1.6" step="0.05" value={lightIntensity()}
                  onInput={(e) => { setLightIntensity(parseFloat(e.currentTarget.value)); pushRelight(); }}
                />
              </div>
              <div class="slider-row">
                <div class="slider-meta">
                  <span>Light Kelvin</span>
                  <span class="mono">{Math.round(lightKelvin())} K</span>
                </div>
                <input
                  type="range" min="2600" max="8500" step="100" value={lightKelvin()}
                  onInput={(e) => { setLightKelvin(parseFloat(e.currentTarget.value)); pushRelight(); }}
                />
              </div>
              <div class="seg-group">
                {(["point", "directional", "spot", "rim"] as const).map((k) => (
                  <button
                    class={relightKind() === k ? "active" : ""}
                    onClick={() => { setRelightKind(k); pushRelight(); }}
                  >
                    {k}
                  </button>
                ))}
              </div>
            </div>
          </Show>

          <Show when={inspectorTab() === "scopes"}>
            <div class="control-group">
              <div class="group-label">GPU RGB parade</div>
              <canvas ref={scopeCanvasRef} class="scope-canvas" width="288" height="124" />
            </div>
            <div class="telemetry-strip">
              <div class="telemetry-cell">
                <div class="telemetry-k">Luma p50</div>
                <div class="telemetry-v">{scopes() ? (scopes()!.luma_p50 * 100).toFixed(1) + " IRE" : "—"}</div>
              </div>
              <div class="telemetry-cell">
                <div class="telemetry-k">Contrast</div>
                <div class="telemetry-v">{scopes() ? scopes()!.contrast_ratio.toFixed(1) + ":1" : "—"}</div>
              </div>
              <div class="telemetry-cell">
                <div class="telemetry-k">Highlight clip</div>
                <div class={`telemetry-v ${(scopes()?.highlight_clip_pct ?? 0) > 5 ? "status-fail" : "status-ok"}`}>
                  {scopes() ? scopes()!.highlight_clip_pct.toFixed(2) + "%" : "—"}
                </div>
              </div>
              <div class="telemetry-cell">
                <div class="telemetry-k">Skin luminance</div>
                <div class="telemetry-v">
                  {scopes()?.skin_luma_ire ? scopes()!.skin_luma_ire!.toFixed(1) + " IRE" : "n/a"}
                </div>
              </div>
            </div>
          </Show>

          <Show when={inspectorTab() === "qc"}>
            <div class="control-group">
              <div style={{ display: "flex", "justify-content": "space-between", "align-items": "center" }}>
                <span class="group-label">Fail-closed QC gate</span>
                <button onClick={handleRunQc}>Re-check</button>
              </div>
              <Show when={qcReport()}>
                <div class={`mono ${qcReport()!.passed ? "status-ok" : "status-fail"}`}>
                  {qcReport()!.summary}
                </div>
                <div class="ledger">
                  <For each={qcReport()!.checks}>
                    {(c) => (
                      <div class="ledger-row">
                        <div>
                          <div class={`mono status-${c.severity === "pass" ? "ok" : c.severity === "warning" ? "warn" : "fail"}`}>
                            {c.code}
                          </div>
                          <div class="row-sub">{c.message}</div>
                        </div>
                      </div>
                    )}
                  </For>
                </div>
              </Show>
            </div>
          </Show>
        </aside>
      </main>

      {/* Bottom Magnetic Multi-Track Timeline */}
      <section class="timeline">
        <div class="timeline-ruler">
          <span>00:00</span>
          <span>00:02</span>
          <span>00:04</span>
          <span>00:06</span>
          <span>00:08</span>
          <span>00:10</span>
        </div>
        <div class="tracks-wrap">
          <For each={snap()?.project?.timeline?.tracks ?? []}>
            {(track: any) => (
              <div class="track-row">
                <div class="track-head">
                  <span>{track.name}</span>
                  <span class="mono">{track.items.length}</span>
                </div>
                <div class="track-lane">
                  <For each={track.items}>
                    {(item: any) => (
                      <Show when={item.item_type === "clip"}>
                        <div
                          class={`clip-block ${snap()?.project?.selected_clip_id === item.id ? "selected" : ""}`}
                          style={{
                            left: `${(item.timeline_start.value / item.timeline_start.rate) * 42}px`,
                            width: `${Math.max(48, (item.source_range.duration.value / item.source_range.duration.rate) * 42)}px`,
                          }}
                        >
                          {item.name}
                        </div>
                      </Show>
                    )}
                  </For>
                </div>
              </div>
            )}
          </For>
        </div>
      </section>

      {/* 1-Click MCP Connection Modal */}
      <Show when={showMcpModal()}>
        <div class="modal-backdrop" onClick={() => setShowMcpModal(false)}>
          <div class="modal" onClick={(e) => e.stopPropagation()}>
            <div style={{ display: "flex", "justify-content": "space-between", "align-items": "center" }}>
              <span class="wordmark">Connect AI client via MCP</span>
              <button onClick={() => setShowMcpModal(false)}>Close</button>
            </div>
            <p class="row-sub">
              One click writes the local stdio MCP config so your AI client can read scopes, fork CRDT branches, grade ACES 2.0, relight, and apply Craft Skills live.
            </p>
            <div style={{ display: "grid", "grid-template-columns": "1fr 1fr", gap: "8px" }}>
              <button class="primary" onClick={() => handleInstallMcp("antigravity")}>
                Install for Antigravity
              </button>
              <button onClick={() => handleInstallMcp("claude-desktop")}>
                Install for Claude Desktop
              </button>
              <button onClick={() => handleInstallMcp("claude-code")}>
                Install for Claude Code
              </button>
              <button onClick={() => handleInstallMcp("cursor")}>
                Install for Cursor
              </button>
            </div>
            <pre>{JSON.stringify(
              {
                mcpServers: {
                  lumencut: {
                    command: snap()?.mcp_binary ?? "/Users/eric/lumencut/target/debug/lumencut-mcp",
                    args: ["--stdio"],
                  },
                },
                streamableHttpEndpoint: snap()?.mcp_http_url ?? "http://127.0.0.1:47290/mcp",
              },
              null,
              2
            )}</pre>
          </div>
        </div>
      </Show>

      {/* Craft Skill Viewer Modal */}
      <Show when={selectedSkill()}>
        <div class="modal-backdrop" onClick={() => setSelectedSkill(null)}>
          <div class="modal" onClick={(e) => e.stopPropagation()}>
            <div style={{ display: "flex", "justify-content": "space-between", "align-items": "center" }}>
              <span class="wordmark">Craft skill: {selectedSkill()!.name}</span>
              <button onClick={() => setSelectedSkill(null)}>Close</button>
            </div>
            <pre style={{ "white-space": "pre-wrap", "max-height": "360px", "overflow-y": "auto" }}>
              {selectedSkill()!.body}
            </pre>
          </div>
        </div>
      </Show>
    </div>
  );
}
