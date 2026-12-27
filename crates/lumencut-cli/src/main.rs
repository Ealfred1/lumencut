use anyhow::Result;
use lumencut_engine::{validate_all_wgsl_shaders, GpuRenderer, OcioManager};
use lumencut_mcp::{install_mcp_for_client, load_craft_skills};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("doctor") => {
            validate_all_wgsl_shaders()?;
            let gpu = GpuRenderer::new_headless()?;
            let ocio = OcioManager::aces_2_0()?;
            let skills = load_craft_skills(&[]);
            println!("LumenCut System Doctor");
            println!("  GPU adapter : {}", gpu.adapter_name());
            println!("  WGSL shaders: 6/6 validated (primary_grade, relight_tier1, cas_sharpen, vfx_pack, scopes_compute, transitions)");
            println!("  Color engine: ocio-rs {} (ACES 2.0 ready)", ocio.ocio_version());
            println!("  Craft skills: {} loaded", skills.len());
            for s in skills {
                println!("    - {}", s.name);
            }
        }
        Some("install-mcp") => {
            let client = args.get(2).map(String::as_str).unwrap_or("antigravity");
            let res = install_mcp_for_client(client)?;
            println!("Installed LumenCut MCP for '{}'", res.client);
            println!("  Config : {}", res.config_path);
            println!("  Binary : {}", res.binary_path);
        }
        _ => {
            println!("LumenCut CLI");
            println!("  lumencut doctor                                  Verify Metal/wgpu, OCIO ACES 2.0, WGSL & Craft Skills");
            println!("  lumencut install-mcp <antigravity|claude-desktop|claude-code|cursor>  One-click MCP client registration");
        }
    }
    Ok(())
}
