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
        assert_eq!(tools.len(), 38, "Expected 38 live MCP tools, got {}", tools.len());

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
}
