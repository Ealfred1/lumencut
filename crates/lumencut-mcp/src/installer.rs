use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpInstallResult {
    pub client: String,
    pub config_path: String,
    pub binary_path: String,
    pub installed: bool,
    pub snippet: Value,
}

/// Resolve the local `lumencut-mcp` executable path (compiled release/debug or sibling binary).
pub fn resolve_mcp_binary_path() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            let sibling = parent.join("lumencut-mcp");
            if sibling.exists() {
                return sibling;
            }
        }
    }
    let release = PathBuf::from("/Users/eric/lumencut/target/release/lumencut-mcp");
    if release.exists() {
        return release;
    }
    PathBuf::from("/Users/eric/lumencut/target/debug/lumencut-mcp")
}

/// One-click local MCP installer for Antigravity, Claude Desktop, Claude Code, and Cursor.
pub fn install_mcp_for_client(client: &str) -> Result<McpInstallResult> {
    let home = dirs::home_dir().ok_or_else(|| anyhow!("Could not resolve home directory"))?;
    let bin = resolve_mcp_binary_path();
    let bin_str = bin.to_string_lossy().to_string();

    let (config_path, root_key) = match client {
        "antigravity" => (home.join(".gemini/config/mcp_config.json"), "mcpServers"),
        "claude-desktop" => (
            home.join("Library/Application Support/Claude/claude_desktop_config.json"),
            "mcpServers",
        ),
        "claude-code" => (home.join(".claude.json"), "mcpServers"),
        "cursor" => (home.join(".cursor/mcp.json"), "mcpServers"),
        other => {
            return Err(anyhow!(
                "Unknown MCP client '{other}'. Supported: antigravity, claude-desktop, claude-code, cursor"
            ))
        }
    };

    let server_entry = json!({
        "command": bin_str,
        "args": ["--stdio"],
        "env": {
            "LUMENCUT_SKILLS_DIR": "/Users/eric/lumencut/skills"
        }
    });

    if let Some(parent) = config_path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let mut doc: Value = if config_path.exists() {
        let raw = std::fs::read_to_string(&config_path)
            .with_context(|| format!("Read {}", config_path.display()))?;
        serde_json::from_str(&raw).unwrap_or_else(|_| json!({}))
    } else {
        json!({})
    };

    if !doc.is_object() {
        doc = json!({});
    }
    let obj = doc.as_object_mut().unwrap();
    if !obj.contains_key(root_key) || !obj[root_key].is_object() {
        obj.insert(root_key.to_string(), json!({}));
    }
    obj[root_key]
        .as_object_mut()
        .unwrap()
        .insert("lumencut".to_string(), server_entry.clone());

    std::fs::write(&config_path, serde_json::to_string_pretty(&doc)?)
        .with_context(|| format!("Write {}", config_path.display()))?;

    Ok(McpInstallResult {
        client: client.to_string(),
        config_path: config_path.to_string_lossy().to_string(),
        binary_path: bin_str,
        installed: true,
        snippet: json!({
            "mcpServers": {
                "lumencut": server_entry
            }
        }),
    })
}
