use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CraftSkill {
    pub name: String,
    pub description: String,
    pub body: String,
    pub source_path: String,
}

/// Discover bundled Craft Skill Packs (`skills/*/SKILL.md`) plus user custom skills (`~/.lumencut/skills/*/SKILL.md`).
pub fn load_craft_skills(extra_dirs: &[PathBuf]) -> Vec<CraftSkill> {
    let mut search_roots: Vec<PathBuf> = extra_dirs.to_vec();
    if let Ok(cwd) = std::env::current_dir() {
        search_roots.push(cwd.join("skills"));
    }
    search_roots.push(PathBuf::from("/Users/eric/lumencut/skills"));
    if let Some(home) = dirs::home_dir() {
        search_roots.push(home.join(".lumencut").join("skills"));
    }

    let mut skills = Vec::new();
    let mut seen = std::collections::HashSet::new();

    for root in search_roots {
        if !root.is_dir() {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(&root) else {
            continue;
        };
        for entry in entries.flatten() {
            let skill_file = entry.path().join("SKILL.md");
            if !skill_file.is_file() {
                continue;
            }
            if let Some(skill) = parse_skill_md(&skill_file) {
                if seen.insert(skill.name.clone()) {
                    skills.push(skill);
                }
            }
        }
    }
    skills.sort_by(|a, b| a.name.cmp(&b.name));
    skills
}

fn parse_skill_md(path: &Path) -> Option<CraftSkill> {
    let raw = std::fs::read_to_string(path).ok()?;
    let mut name = path
        .parent()
        .and_then(|p| p.file_name())
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "skill".to_string());
    let mut description = String::new();
    let mut body = raw.clone();

    if let Some(rest) = raw.strip_prefix("---\n") {
        if let Some((fm, md)) = rest.split_once("\n---\n") {
            for line in fm.lines() {
                if let Some(v) = line.strip_prefix("name:") {
                    name = v.trim().to_string();
                } else if let Some(v) = line.strip_prefix("description:") {
                    description = v.trim().to_string();
                }
            }
            body = md.trim().to_string();
        }
    }

    Some(CraftSkill {
        name,
        description,
        body,
        source_path: path.to_string_lossy().to_string(),
    })
}
