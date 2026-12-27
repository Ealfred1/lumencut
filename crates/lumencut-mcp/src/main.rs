use anyhow::Result;
use axum::{extract::State, routing::post, Json, Router};
use lumencut_mcp::McpServer;
use lumencut_scene::Project;
use serde_json::Value;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tower_http::cors::CorsLayer;

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let http_addr = args
        .windows(2)
        .find(|w| w[0] == "--http")
        .map(|w| w[1].clone());

    let project = Project::new("LumenCut Session", 1080, 1920, 30.0);
    let work_dir = dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".lumencut")
        .join("work");
    let server = Arc::new(McpServer::new(
        project,
        std::env::var("LUMENCUT_SIDECAR_URL").unwrap_or_else(|_| "http://127.0.0.1:47291".to_string()),
        work_dir,
    )?);

    if let Some(addr) = http_addr {
        let app = Router::new()
            .route("/mcp", post(http_mcp_handler))
            .layer(CorsLayer::permissive())
            .with_state(server);
        let listener = tokio::net::TcpListener::bind(&addr).await?;
        eprintln!("lumencut-mcp Streamable HTTP listening on http://{addr}/mcp");
        axum::serve(listener, app).await?;
    } else {
        // Default zero-network local stdio MCP transport
        let stdin = BufReader::new(tokio::io::stdin());
        let mut lines = stdin.lines();
        let mut stdout = tokio::io::stdout();

        while let Some(line) = lines.next_line().await? {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(req) = serde_json::from_str::<Value>(trimmed) else {
                continue;
            };
            if let Some(resp) = server.handle_jsonrpc(req).await {
                let mut out = serde_json::to_string(&resp)?;
                out.push('\n');
                stdout.write_all(out.as_bytes()).await?;
                stdout.flush().await?;
            }
        }
    }
    Ok(())
}

async fn http_mcp_handler(
    State(server): State<Arc<McpServer>>,
    Json(req): Json<Value>,
) -> Json<Value> {
    match server.handle_jsonrpc(req).await {
        Some(resp) => Json(resp),
        None => Json(serde_json::json!({ "ok": true })),
    }
}
