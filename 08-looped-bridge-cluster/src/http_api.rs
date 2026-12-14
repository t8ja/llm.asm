//! Minimal loopback HTTP/1.1 JSON control bridge (`loopbridge serve --bind 127.0.0.1:7331`).
//!
//! Zero external HTTP framework dependencies; loopback-bound by default with optional
//! `LOOPBRIDGE_API_TOKEN` bearer authentication.

use crate::cluster::{ClusterNodeSpec, ClusterPlanner};
use crate::inhabit::InhabitationPlan;
use crate::silicon::SiliconAssessment;
use anyhow::Result;
use serde_json::json;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use sysopt::SystemProfile;

pub fn serve_http(bind_addr: &str, max_requests: Option<usize>) -> Result<()> {
    let listener = TcpListener::bind(bind_addr)?;
    let token = std::env::var("LOOPBRIDGE_API_TOKEN")
        .ok()
        .filter(|s| !s.is_empty());
    let mut handled = 0usize;

    for incoming in listener.incoming() {
        let mut stream = incoming?;
        let _ = handle_http_conn(&mut stream, token.as_deref());
        handled += 1;
        if let Some(limit) = max_requests {
            if handled >= limit {
                break;
            }
        }
    }
    Ok(())
}

fn handle_http_conn(stream: &mut TcpStream, required_token: Option<&str>) -> Result<()> {
    let mut buf = [0u8; 8192];
    let n = stream.read(&mut buf)?;
    if n == 0 {
        return Ok(());
    }
    let req = String::from_utf8_lossy(&buf[..n]);
    let mut lines = req.lines();
    let first = lines.next().unwrap_or("");
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or("GET");
    let path = parts.next().unwrap_or("/");

    if let Some(tok) = required_token {
        let authorized = req.lines().any(|l| {
            let Some((name, val)) = l.split_once(':') else {
                return false;
            };
            if !name.trim().eq_ignore_ascii_case("authorization") {
                return false;
            }
            let Some((scheme, provided)) = val.trim().split_once(' ') else {
                return false;
            };
            scheme.eq_ignore_ascii_case("bearer") && provided.trim() == tok
        });
        if !authorized {
            return write_json(
                stream,
                "401 Unauthorized",
                &json!({ "error": "unauthorized" }),
            );
        }
    }

    match (method, path) {
        ("GET", "/health") => write_json(
            stream,
            "200 OK",
            &json!({ "status": "ok", "service": "loopbridge", "version": env!("CARGO_PKG_VERSION") }),
        ),
        ("GET", "/v1/silicon") => {
            let p = SystemProfile::detect(Path::new("."), Path::new("."));
            let a = SiliconAssessment::assess(&p, 75.0);
            write_json(stream, "200 OK", &serde_json::to_value(a)?)
        }
        ("GET", "/v1/plan") => {
            let p = SystemProfile::detect(Path::new("."), Path::new("."));
            let a = SiliconAssessment::assess(&p, 75.0);
            let plan = InhabitationPlan::build(a, None);
            write_json(stream, "200 OK", &serde_json::to_value(plan)?)
        }
        ("GET", "/v1/cluster/edge-preset") => {
            let host = ClusterNodeSpec::from_local_host("local-host", "127.0.0.1:7332");
            let edge = ClusterNodeSpec::edge_arm64_4gb("127.0.0.1:7333");
            let plan = ClusterPlanner::plan_pipeline(
                "SenseNova-Loop-9B-Q4",
                32,
                5_800,
                4096,
                &[host, edge],
            )?;
            write_json(stream, "200 OK", &serde_json::to_value(plan)?)
        }
        ("GET", "/v1/bridge/architectures") => write_json(
            stream,
            "200 OK",
            &serde_json::to_value(crate::bridge::verified_architecture_catalog())?,
        ),
        _ => write_json(stream, "404 Not Found", &json!({ "error": "not found" })),
    }
}

fn write_json(stream: &mut TcpStream, status: &str, body: &serde_json::Value) -> Result<()> {
    let payload = serde_json::to_vec_pretty(body)?;
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        payload.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(&payload)?;
    stream.flush()?;
    Ok(())
}
