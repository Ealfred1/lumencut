use crate::ir::{Project, TimelineItem};
use anyhow::{anyhow, Context, Result};
use loro::{ExportMode, LoroDoc};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StateHandle {
    pub project_id: String,
    pub branch: String,
    pub revision: u64,
    pub handle: String,
}

impl StateHandle {
    pub fn build(project_id: &str, branch: &str, revision: u64) -> Self {
        let short_id = &project_id[..project_id.len().min(8)];
        Self {
            project_id: project_id.to_string(),
            branch: branch.to_string(),
            revision,
            handle: format!("proj_{short_id}@branch:{branch}@rev:{revision}"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BranchInfo {
    pub name: String,
    pub parent: Option<String>,
    pub revision: u64,
    pub handle: String,
    pub last_message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BranchDiff {
    pub base_branch: String,
    pub target_branch: String,
    pub clips_added: Vec<String>,
    pub clips_removed: Vec<String>,
    pub clips_modified: Vec<String>,
    pub color_nodes_changed: usize,
    pub relight_lights_changed: usize,
    pub graphic_layers_changed: usize,
    pub audio_buses_changed: Vec<String>,
}

struct BranchState {
    doc: LoroDoc,
    parent: Option<String>,
    revision: u64,
    last_message: String,
}

/// Dual-control Loro CRDT store managing isolated branches (e.g. `main`, `agent/warm-grade`)
/// so human editors and AI agents never lock or overwrite each other's active timeline.
pub struct CrdtProjectStore {
    project_id: String,
    active_branch: String,
    branches: HashMap<String, BranchState>,
}

impl CrdtProjectStore {
    pub fn new(initial: Project) -> Result<Self> {
        let project_id = initial.id.clone();
        let doc = LoroDoc::new();
        write_project_to_loro(&doc, &initial)?;
        let mut branches = HashMap::new();
        branches.insert(
            "main".to_string(),
            BranchState {
                doc,
                parent: None,
                revision: 1,
                last_message: "Initial project state".to_string(),
            },
        );
        Ok(Self {
            project_id,
            active_branch: "main".to_string(),
            branches,
        })
    }

    pub fn active_branch(&self) -> &str {
        &self.active_branch
    }

    pub fn state_handle(&self, branch: &str) -> Result<StateHandle> {
        let st = self
            .branches
            .get(branch)
            .ok_or_else(|| anyhow!("Branch '{branch}' not found"))?;
        Ok(StateHandle::build(&self.project_id, branch, st.revision))
    }

    pub fn list_branches(&self) -> Vec<BranchInfo> {
        let mut out: Vec<BranchInfo> = self
            .branches
            .iter()
            .map(|(name, st)| BranchInfo {
                name: name.clone(),
                parent: st.parent.clone(),
                revision: st.revision,
                handle: StateHandle::build(&self.project_id, name, st.revision).handle,
                last_message: st.last_message.clone(),
            })
            .collect();
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }

    pub fn get_project(&self, branch: &str) -> Result<Project> {
        let st = self
            .branches
            .get(branch)
            .ok_or_else(|| anyhow!("Branch '{branch}' not found"))?;
        read_project_from_loro(&st.doc)
    }

    pub fn checkout(&mut self, branch: &str) -> Result<StateHandle> {
        if !self.branches.contains_key(branch) {
            return Err(anyhow!("Branch '{branch}' not found"));
        }
        self.active_branch = branch.to_string();
        self.state_handle(branch)
    }

    pub fn fork_branch(&mut self, from_branch: &str, new_branch: &str) -> Result<StateHandle> {
        if self.branches.contains_key(new_branch) {
            return Err(anyhow!("Branch '{new_branch}' already exists"));
        }
        let parent = self
            .branches
            .get(from_branch)
            .ok_or_else(|| anyhow!("Parent branch '{from_branch}' not found"))?;

        let snapshot = parent
            .doc
            .export(ExportMode::Snapshot)
            .map_err(|e| anyhow!("Loro snapshot export failed: {e}"))?;
        let forked = LoroDoc::new();
        forked
            .import(&snapshot)
            .map_err(|e| anyhow!("Loro snapshot import failed: {e}"))?;

        self.branches.insert(
            new_branch.to_string(),
            BranchState {
                doc: forked,
                parent: Some(from_branch.to_string()),
                revision: 1,
                last_message: format!("Forked from {from_branch}"),
            },
        );
        self.state_handle(new_branch)
    }

    pub fn mutate_branch<F>(&mut self, branch: &str, message: impl Into<String>, f: F) -> Result<StateHandle>
    where
        F: FnOnce(&mut Project) -> Result<()>,
    {
        let st = self
            .branches
            .get_mut(branch)
            .ok_or_else(|| anyhow!("Branch '{branch}' not found"))?;
        let mut project = read_project_from_loro(&st.doc)?;
        f(&mut project)?;
        write_project_to_loro(&st.doc, &project)?;
        st.revision += 1;
        st.last_message = message.into();
        Ok(StateHandle::build(&self.project_id, branch, st.revision))
    }

    pub fn diff_branches(&self, base_branch: &str, target_branch: &str) -> Result<BranchDiff> {
        let base = self.get_project(base_branch)?;
        let target = self.get_project(target_branch)?;

        let base_clips = collect_clips(&base);
        let target_clips = collect_clips(&target);

        let base_ids: HashSet<&String> = base_clips.keys().collect();
        let target_ids: HashSet<&String> = target_clips.keys().collect();

        let clips_added: Vec<String> = target_ids
            .difference(&base_ids)
            .map(|s| (*s).clone())
            .collect();
        let clips_removed: Vec<String> = base_ids
            .difference(&target_ids)
            .map(|s| (*s).clone())
            .collect();

        let mut clips_modified = Vec::new();
        let mut color_nodes_changed = 0usize;
        let mut relight_lights_changed = 0usize;
        let mut graphic_layers_changed = 0usize;

        for id in base_ids.intersection(&target_ids) {
            let bc = base_clips[*id];
            let tc = target_clips[*id];
            let b_json = serde_json::to_string(bc)?;
            let t_json = serde_json::to_string(tc)?;
            if b_json != t_json {
                clips_modified.push((*id).clone());
                if serde_json::to_string(&bc.color_dag)? != serde_json::to_string(&tc.color_dag)? {
                    color_nodes_changed += tc.color_dag.nodes.len().max(1);
                }
                if serde_json::to_string(&bc.vfx_dag.relight_lights)?
                    != serde_json::to_string(&tc.vfx_dag.relight_lights)?
                {
                    relight_lights_changed += tc.vfx_dag.relight_lights.len().max(1);
                }
                if serde_json::to_string(&bc.vfx_dag.graphic_layers)?
                    != serde_json::to_string(&tc.vfx_dag.graphic_layers)?
                {
                    graphic_layers_changed += tc.vfx_dag.graphic_layers.len().max(1);
                }
            }
        }

        let mut audio_buses_changed = Vec::new();
        for (bus_id, tbus) in &target.audio_buses {
            let changed = match base.audio_buses.get(bus_id) {
                None => true,
                Some(bbus) => serde_json::to_string(bbus)? != serde_json::to_string(tbus)?,
            };
            if changed {
                audio_buses_changed.push(bus_id.clone());
            }
        }

        Ok(BranchDiff {
            base_branch: base_branch.to_string(),
            target_branch: target_branch.to_string(),
            clips_added,
            clips_removed,
            clips_modified,
            color_nodes_changed,
            relight_lights_changed,
            graphic_layers_changed,
            audio_buses_changed,
        })
    }

    pub fn merge_branch(&mut self, source_branch: &str, target_branch: &str) -> Result<StateHandle> {
        let source_bytes = {
            let src = self
                .branches
                .get(source_branch)
                .ok_or_else(|| anyhow!("Source branch '{source_branch}' not found"))?;
            src.doc
                .export(ExportMode::Snapshot)
                .map_err(|e| anyhow!("Loro export failed: {e}"))?
        };
        let target = self
            .branches
            .get_mut(target_branch)
            .ok_or_else(|| anyhow!("Target branch '{target_branch}' not found"))?;
        target
            .doc
            .import(&source_bytes)
            .map_err(|e| anyhow!("Loro CRDT merge failed: {e}"))?;
        target.revision += 1;
        target.last_message = format!("Merged branch '{source_branch}'");
        Ok(StateHandle::build(&self.project_id, target_branch, target.revision))
    }

    pub fn save_to_file(&self, path: &Path) -> Result<()> {
        let project = self.get_project(&self.active_branch)?;
        let json = serde_json::to_string_pretty(&project)?;
        std::fs::write(path, json).with_context(|| format!("Failed to write {}", path.display()))?;
        Ok(())
    }

    pub fn load_from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read {}", path.display()))?;
        let project: Project = serde_json::from_str(&raw)?;
        Self::new(project)
    }
}

fn write_project_to_loro(doc: &LoroDoc, project: &Project) -> Result<()> {
    let root = doc.get_map("project");
    let serialized = serde_json::to_string(project)?;
    root.insert("ir_json", serialized)
        .map_err(|e| anyhow!("Loro insert ir_json failed: {e}"))?;
    root.insert("project_name", project.name.clone())
        .map_err(|e| anyhow!("Loro insert project_name failed: {e}"))?;
    doc.commit();
    Ok(())
}

fn read_project_from_loro(doc: &LoroDoc) -> Result<Project> {
    let root = doc.get_map("project");
    let deep = root.get_deep_value();
    let map = deep
        .as_map()
        .ok_or_else(|| anyhow!("Loro project root is not a map"))?;
    let json_val = map
        .get("ir_json")
        .and_then(|v| v.as_string())
        .ok_or_else(|| anyhow!("Missing ir_json in Loro CRDT"))?;
    let project: Project = serde_json::from_str(json_val.as_str())?;
    Ok(project)
}

fn collect_clips(project: &Project) -> HashMap<String, &crate::ir::Clip> {
    let mut map = HashMap::new();
    for track in &project.timeline.tracks {
        for item in &track.items {
            if let TimelineItem::Clip(clip) = item {
                map.insert(clip.id.clone(), clip);
            }
        }
    }
    map
}
