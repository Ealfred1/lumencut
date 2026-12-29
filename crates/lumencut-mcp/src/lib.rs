#![recursion_limit = "256"]
pub mod installer;
pub mod server;
pub mod skills;
pub mod widgets;

pub use installer::{install_mcp_for_client, resolve_mcp_binary_path, McpInstallResult};
pub use server::McpServer;
pub use skills::{load_craft_skills, CraftSkill};

#[cfg(test)]
mod tests {
    use super::*;
    use lumencut_scene::{Clip, Project, RationalTime, TimeRange, TimelineItem};
    use serde_json::json;

    #[tokio::test]
    async fn mcp_end_to_end_handshake_skills_branch_grade_relight_and_qc() {
        let mut proj = Project::new("MCP E2E", 1080, 1920, 30.0);
        let clip = Clip::new(
            "Intro",
            "asset_demo",
            TimeRange::from_seconds(0.0, 4.0, 30.0),
            RationalTime::from_seconds(0.0, 30.0),
            "bus_dialogue",
        );
        let clip_id = clip.id.clone();
        proj.selected_clip_id = Some(clip_id.clone());
        proj.timeline.tracks[0].items.push(TimelineItem::Clip(clip));

        let work = std::env::temp_dir().join("lumencut_mcp_test");
        let srv = McpServer::new(proj, "http://127.0.0.1:47291".to_string(), work).unwrap();

        // 1. Initialize handshake
        let init = srv
            .handle_jsonrpc(json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": { "protocolVersion": "2025-03-26" } }))
            .await
            .unwrap();
        assert_eq!(init["result"]["protocolVersion"], "2025-03-26");

        // 2. Craft Skill Prompts loaded
        let prompts = srv
            .handle_jsonrpc(json!({ "jsonrpc": "2.0", "id": 2, "method": "prompts/list", "params": {} }))
            .await
            .unwrap();
        assert!(prompts["result"]["prompts"].as_array().unwrap().len() >= 6);

        // 3. Fork branch -> Grade -> Tier-1 Relight -> Readback Color Graph -> Scopes -> QC Gate
        let _ = srv
            .handle_jsonrpc(json!({
                "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": { "name": "workflow.fork_branch", "arguments": { "new_branch": "agent/cinematic" } }
            }))
            .await
            .unwrap();

        let _ = srv
            .handle_jsonrpc(json!({
                "jsonrpc": "2.0", "id": 4, "method": "tools/call",
                "params": {
                    "name": "color_light.upsert_grade_node",
                    "arguments": {
                        "branch": "agent/cinematic",
                        "clip_id": clip_id,
                        "exposure_stops": 0.25,
                        "temperature_k": 5500.0,
                        "contrast": 1.15
                    }
                }
            }))
            .await
            .unwrap();

        let _ = srv
            .handle_jsonrpc(json!({
                "jsonrpc": "2.0", "id": 5, "method": "tools/call",
                "params": {
                    "name": "color_light.relight_tier1_shader",
                    "arguments": {
                        "branch": "agent/cinematic",
                        "clip_id": clip_id,
                        "lights": [{ "label": "Warm Key", "kind": "point", "position": [0.25, 0.25, 0.65], "intensity": 0.65, "color_kelvin": 4200.0 }]
                    }
                }
            }))
            .await
            .unwrap();

        let graph = srv
            .handle_jsonrpc(json!({
                "jsonrpc": "2.0", "id": 6, "method": "tools/call",
                "params": { "name": "color_light.get_node_graph", "arguments": { "branch": "agent/cinematic", "clip_id": clip_id } }
            }))
            .await
            .unwrap();
        assert_eq!(graph["result"]["structuredContent"]["vfx_dag"]["relight_lights"].as_array().unwrap().len(), 1);

        let qc = srv
            .handle_jsonrpc(json!({
                "jsonrpc": "2.0", "id": 7, "method": "tools/call",
                "params": { "name": "workflow.run_qc_gate", "arguments": { "branch": "agent/cinematic" } }
            }))
            .await
            .unwrap();
        assert_eq!(qc["result"]["structuredContent"]["passed"], true);

        // 4. MCP App widget HTML readable
        let widget = srv
            .handle_jsonrpc(json!({
                "jsonrpc": "2.0", "id": 8, "method": "resources/read",
                "params": { "uri": "ui://lumencut/ab-grade-compare" }
            }))
            .await
            .unwrap();
        assert!(widget["result"]["contents"][0]["text"].as_str().unwrap().contains("A/B grade comparison"));

        // 5. Keyframe animation + GPU Transition + Motion Template via MCP
        let anim = srv
            .handle_jsonrpc(json!({
                "jsonrpc": "2.0", "id": 9, "method": "tools/call",
                "params": { "name": "edit_animate_clip", "arguments": { "branch": "agent/cinematic", "clip_id": clip_id, "preset": "spring_zoom_punch", "peak_scale": 1.12 } }
            }))
            .await
            .unwrap();
        assert!(anim["result"]["content"][0]["text"].as_str().unwrap().contains("spring_zoom_punch"));

        let tr = srv
            .handle_jsonrpc(json!({
                "jsonrpc": "2.0", "id": 10, "method": "tools/call",
                "params": { "name": "edit_set_transition", "arguments": { "branch": "agent/cinematic", "clip_id": clip_id, "kind": "film_burn", "duration_s": 0.35 } }
            }))
            .await
            .unwrap();
        assert!(tr["result"]["content"][0]["text"].as_str().unwrap().contains("film_burn"));

        let tpl = srv
            .handle_jsonrpc(json!({
                "jsonrpc": "2.0", "id": 11, "method": "tools/call",
                "params": { "name": "edit_apply_motion_template", "arguments": { "branch": "agent/cinematic", "clip_id": clip_id, "template_id": "viral-hook-pill", "text": "LumenCut v1" } }
            }))
            .await
            .unwrap();
        assert!(tpl["result"]["content"][0]["text"].as_str().unwrap().contains("viral-hook-pill"));
    }

    #[tokio::test]
    async fn mcp_exposes_all_38_tools_and_executes_v130_audio_speed_rag_tools() {
        let mut proj = Project::new("MCP v1.3.0 Audit", 1080, 1920, 30.0);
        let clip = Clip::new(
            "TestClip",
            "asset_1",
            TimeRange::from_seconds(0.0, 4.0, 30.0),
            RationalTime::from_seconds(0.0, 30.0),
            "bus_dialogue",
        );
        let cid = clip.id.clone();
        proj.timeline.tracks[0].items.push(TimelineItem::Clip(clip));

        let work = std::env::temp_dir().join(format!("lumencut_mcp_v130_{}", uuid::Uuid::new_v4()));
        let srv = McpServer::new(proj, "http://127.0.0.1:47291".to_string(), work.clone()).unwrap();

        let listed = srv
            .handle_jsonrpc(json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {} }))
            .await
            .unwrap();
        let tools = listed["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 45, "Expected 45 live MCP tools (v1.4.0), got {}", tools.len());

        for (idx, (name, args)) in [
            ("vfx_audio_isolate_voice", json!({ "bus_id": "bus_dialogue", "attenuation_db": 25.0 })),
            ("vfx_audio_match_dialogue", json!({ "bus_id": "bus_dialogue", "strength": 0.75, "fill_room_tone": true })),
            ("edit_apply_speed_ramp", json!({ "clip_id": cid, "preset": "hero_bullet_time", "optical_flow": true })),
        ]
        .into_iter()
        .enumerate()
        {
            let r = srv
                .handle_jsonrpc(json!({ "jsonrpc": "2.0", "id": idx + 10, "method": "tools/call", "params": { "name": name, "arguments": args } }))
                .await
                .unwrap();
            assert!(r.get("error").is_none(), "Tool {name} failed: {r:?}");
        }

        let srch = srv
            .handle_jsonrpc(json!({ "jsonrpc": "2.0", "id": 20, "method": "tools/call", "params": { "name": "rag_search_edit_blueprints", "arguments": { "query": "commercial drama", "top_k": 3 } } }))
            .await
            .unwrap();
        let top_bp_id = srch["result"]["structuredContent"]["hits"][0]["blueprint"]["blueprint_id"]
            .as_str()
            .expect("Expected at least 1 blueprint hit")
            .to_string();
        let applied = srv
            .handle_jsonrpc(json!({ "jsonrpc": "2.0", "id": 21, "method": "tools/call", "params": { "name": "edit_apply_rag_blueprint", "arguments": { "blueprint_id": top_bp_id } } }))
            .await
            .unwrap();
        assert!(applied.get("error").is_none(), "edit_apply_rag_blueprint failed: {applied:?}");
        let _ = std::fs::remove_dir_all(&work);
    }

    #[tokio::test]
    async fn mcp_v140_ar_hud_layers_3d_transform_shaders_and_event_sfx_work() {
        let mut proj = Project::new("MCP v1.4.0 AR/VFX", 960, 540, 30.0);
        let clip = Clip::new(
            "DeskPlate",
            "asset_desk",
            TimeRange::from_seconds(0.0, 4.0, 30.0),
            RationalTime::from_seconds(0.0, 30.0),
            "bus_dialogue",
        );
        proj.timeline.tracks[0].items.push(TimelineItem::Clip(clip));

        let work = std::env::temp_dir().join(format!("lumencut_mcp_v140_{}", uuid::Uuid::new_v4()));
        let srv = McpServer::new(proj, "http://127.0.0.1:47291".to_string(), work.clone()).unwrap();

        let lyr = srv
            .handle_jsonrpc(json!({
                "jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {
                    "name": "edit_upsert_video_layer",
                    "arguments": {
                        "layer_id": "hud_cc",
                        "track_index": 2,
                        "z_index": 10,
                        "media_path": "/tmp/nonexistent_seq",
                        "in_s": 0.0,
                        "out_s": 2.0,
                        "blend_mode": "normal",
                        "opacity": 0.95,
                        "light_wrap_strength": 0.45
                    }
                }
            }))
            .await
            .unwrap();
        assert!(lyr.get("error").is_none(), "edit_upsert_video_layer failed: {lyr:?}");

        let t3d = srv
            .handle_jsonrpc(json!({
                "jsonrpc": "2.0", "id": 2, "method": "tools/call",
                "params": {
                    "name": "edit_set_layer_3d_transform",
                    "arguments": {
                        "layer_id": "hud_cc",
                        "frosted_glass": true,
                        "fov_deg": 50.0,
                        "keyframes_3d": [
                            { "time_s": 0.0, "x": 0.0, "y": 0.1, "z": 0.0, "rx_deg": 38.0, "sx": 0.72, "sy": 0.55, "opacity": 1.0 },
                            { "time_s": 1.5, "x": 0.0, "y": 0.05, "z": -0.1, "rx_deg": 32.0, "sx": 0.78, "sy": 0.58, "opacity": 1.0 }
                        ]
                    }
                }
            }))
            .await
            .unwrap();
        assert!(t3d.get("error").is_none(), "edit_set_layer_3d_transform failed: {t3d:?}");

        let fx = srv
            .handle_jsonrpc(json!({
                "jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": {
                    "name": "vfx_add_ar_shader_fx",
                    "arguments": {
                        "fx_type": "saber_outline",
                        "in_s": 1.0,
                        "out_s": 3.0,
                        "params_json": { "intensity": 2.0, "particle_density": 0.85 }
                    }
                }
            }))
            .await
            .unwrap();
        assert!(fx.get("error").is_none(), "vfx_add_ar_shader_fx failed: {fx:?}");

        let sfx = srv
            .handle_jsonrpc(json!({
                "jsonrpc": "2.0", "id": 4, "method": "tools/call",
                "params": {
                    "name": "edit_trigger_sfx_from_events",
                    "arguments": {
                        "events_source": [
                            { "type": "tap", "time_s": 0.8 },
                            { "type": "swipe_left", "time_s": 1.6 },
                            { "type": "lightning", "time_s": 2.4 }
                        ],
                        "gain_db": -5.0
                    }
                }
            }))
            .await
            .unwrap();
        assert!(sfx.get("error").is_none(), "edit_trigger_sfx_from_events failed: {sfx:?}");
        assert_eq!(sfx["result"]["structuredContent"]["inserted_count"], 3);
        let _ = std::fs::remove_dir_all(&work);
    }

    #[tokio::test]
    async fn mcp_v140_renders_transparent_html_ui_sequence_and_caches_by_hash() {
        let proj = Project::new("MCP HTML UI Cache", 960, 540, 30.0);
        let work = std::env::temp_dir().join(format!("lumencut_mcp_html_{}", uuid::Uuid::new_v4()));
        let srv = McpServer::new(proj, "http://127.0.0.1:47291".to_string(), work.clone()).unwrap();

        let args = json!({
            "html_template_or_path": "lid_typography",
            "width": 640,
            "height": 360,
            "fps": 10.0,
            "duration_s": 0.3,
            "params_json": { "title": "LumenCut v1.4" }
        });
        let r1 = srv
            .handle_jsonrpc(json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": { "name": "graphics_render_html_ui_sequence", "arguments": args } }))
            .await
            .unwrap();
        assert!(r1.get("error").is_none(), "HTML UI render failed: {r1:?}");
        let h1 = r1["result"]["structuredContent"]["content_hash"].as_str().unwrap().to_string();
        let dir1 = r1["result"]["structuredContent"]["sequence_dir"].as_str().unwrap().to_string();
        assert!(std::path::Path::new(&dir1).join("frame_0000.png").exists());

        let r2 = srv
            .handle_jsonrpc(json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": { "name": "graphics_render_html_ui_sequence", "arguments": args } }))
            .await
            .unwrap();
        assert_eq!(r2["result"]["structuredContent"]["status"], "cached");
        assert_eq!(r2["result"]["structuredContent"]["content_hash"], h1);
        let _ = std::fs::remove_dir_all(&work);
    }
}
