pub mod animation;
pub mod crdt;
pub mod ir;
pub mod otio;
pub mod rag;
pub mod style_blueprint;
pub mod templates;

pub use animation::{AnimatedTransform, ClipTransition, EasingKind, GpuTransitionKind, Keyframe, KeyframeTrack};
pub use crdt::{BranchDiff, BranchInfo, CrdtProjectStore, StateHandle};
pub use ir::*;
pub use otio::{export_otio_json, import_otio_tracks};
pub use rag::{
    default_rag_db_path, embed_blueprint_features, get_blueprint_by_id, open_rag_db,
    search_blueprints, upsert_blueprint, BlueprintAudioProfile, BlueprintCaptionGrammar,
    BlueprintColorDna, BlueprintSearchHit, BlueprintShot, ViralEditBlueprint,
};
pub use style_blueprint::StyleBlueprint;
pub use templates::{builtin_templates, instantiate_motion_template, MotionTemplateInfo};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crdt_fork_mutate_diff_and_merge() {
        let mut project = Project::new("Test Reel", 1080, 1920, 30.0);
        let clip = Clip::new(
            "Interview A",
            "asset_1",
            TimeRange::from_seconds(0.0, 10.0, 30.0),
            RationalTime::from_seconds(0.0, 30.0),
            "bus_dialogue",
        );
        let clip_id = clip.id.clone();
        project.timeline.tracks[0].items.push(TimelineItem::Clip(clip));

        let mut store = CrdtProjectStore::new(project).unwrap();
        let h_fork = store.fork_branch("main", "agent/warm-grade").unwrap();
        assert!(h_fork.handle.contains("agent/warm-grade"));

        store
            .mutate_branch("agent/warm-grade", "Warm grade + key light", |p| {
                let c = p.find_clip_mut(&clip_id).unwrap();
                c.color_dag.nodes[0].temperature_k = 5600.0;
                c.color_dag.nodes[0].contrast = 1.15;
                c.vfx_dag.relight_lights.push(VirtualLight::key_light_default());
                Ok(())
            })
            .unwrap();

        let diff = store.diff_branches("main", "agent/warm-grade").unwrap();
        assert_eq!(diff.clips_modified.len(), 1);
        assert_eq!(diff.color_nodes_changed, 1);
        assert_eq!(diff.relight_lights_changed, 1);

        // Main remains untouched before merge
        let main_proj = store.get_project("main").unwrap();
        assert!(main_proj.find_clip(&clip_id).unwrap().vfx_dag.relight_lights.is_empty());

        // Merge brings CRDT updates cleanly into main
        store.merge_branch("agent/warm-grade", "main").unwrap();
        let merged = store.get_project("main").unwrap();
        assert_eq!(merged.find_clip(&clip_id).unwrap().vfx_dag.relight_lights.len(), 1);
    }

    #[test]
    fn otio_roundtrip_preserves_color_and_relight_dag() {
        let mut project = Project::new("OTIO Test", 1920, 1080, 24.0);
        let mut clip = Clip::new(
            "Hero Shot",
            "asset_hero",
            TimeRange::from_seconds(1.0, 4.0, 24.0),
            RationalTime::from_seconds(0.0, 24.0),
            "bus_dialogue",
        );
        clip.color_dag.nodes[0].cdl_slope = [1.08, 1.0, 0.94];
        clip.vfx_dag.relight_lights.push(VirtualLight::key_light_default());
        let clip_id = clip.id.clone();
        project.timeline.tracks[0].items.push(TimelineItem::Clip(clip));

        let otio = export_otio_json(&project).unwrap();
        assert_eq!(otio["OTIO_SCHEMA"], "Timeline.1");

        let imported = import_otio_tracks(&otio, 24.0).unwrap();
        let TimelineItem::Clip(roundtripped) = &imported[0].items[0] else {
            panic!("Expected Clip");
        };
        assert_eq!(roundtripped.id, clip_id);
        assert_eq!(roundtripped.color_dag.nodes[0].cdl_slope, [1.08, 1.0, 0.94]);
        assert_eq!(roundtripped.vfx_dag.relight_lights.len(), 1);
    }

    #[test]
    fn speed_ramp_and_handheld_drift_math_are_monotonic_and_bounded() {
        let remap = TimeRemapTrack::from_preset("montage_drop_dip", 4.0, true);
        let v0 = remap.velocity_at(0.0);
        let v_dip = remap.velocity_at(1.12);
        assert!(v0 > 2.0 && v_dip < 0.6, "Expected fast entry then slow dip: {v0} -> {v_dip}");
        let t1 = remap.source_time_at(1.0);
        let t2 = remap.source_time_at(2.5);
        assert!(t2 > t1 && t1 > 0.0, "Source time must increase monotonically: {t1} -> {t2}");

        let hh = AnimatedTransform::handheld_drift(1.05, 1.0, 4.0);
        let s = hh.sample(1.5, &Transform2D::default());
        assert!(s.scale_x >= 1.045, "Overscan scale must prevent black edges: {}", s.scale_x);
        assert!(s.x.abs() <= 12.0 && s.y.abs() <= 10.0);
    }

    #[test]
    fn viral_rag_sqlite_seeding_upsert_and_cosine_ranking_work() {
        let tmp = std::env::temp_dir().join(format!("lumencut_rag_test_{}.db", uuid::Uuid::new_v4()));
        let hits = search_blueprints(&tmp, "automotive bmw phonk speed ramp", Some(5), Some(131.0), 3).unwrap();
        assert!(!hits.is_empty());
        assert_eq!(hits[0].blueprint.blueprint_id, "bp_automotive_phonk_131");

        let hits2 = search_blueprints(&tmp, "moody netflix commercial fintech dialogue", Some(4), Some(85.0), 3).unwrap();
        assert_eq!(hits2[0].blueprint.blueprint_id, "bp_netflix_story_ad_60");
        let _ = std::fs::remove_file(&tmp);
    }
}
