"""One-click launcher for the ApplyForge Web Control Center GUI (with Secure TLS + Mobile Remote)."""

from __future__ import annotations

import os
import threading
import webbrowser

import uvicorn

from core.config import load_app_config, resolve_path
from core.remote_access import (
    RemoteAuthManager,
    build_remote_urls,
    ensure_tls_certificate,
    get_lan_ipv4,
    get_tailscale_info,
)


def launch_gui(
    host: str | None = None,
    port: int | None = None,
    open_browser: bool = True,
) -> None:
    """Start the local/remote ApplyForge GUI over HTTPS+WSS (when TLS enabled) and print mobile link."""
    cfg = load_app_config()
    r_cfg = cfg.remote_access

    default_host = r_cfg.bind_host if r_cfg.enabled else "127.0.0.1"
    eff_host = os.getenv("APPLYFORGE_GUI_HOST", host or default_host)
    eff_port = int(os.getenv("APPLYFORGE_GUI_PORT", str(port or r_cfg.port or 8765)))
    eff_browser = open_browser and os.getenv("APPLYFORGE_GUI_NO_BROWSER", "").lower() not in {
        "1",
        "true",
        "yes",
    }
    disable_tls = os.getenv("APPLYFORGE_GUI_NO_TLS", "").lower() in {"1", "true", "yes"}
    use_tls = bool(r_cfg.use_tls and not disable_tls)

    uvicorn_kwargs: dict[str, object] = {
        "host": eff_host,
        "port": eff_port,
        "log_level": "info",
    }
    scheme = "http"
    if use_tls:
        lan_ip = get_lan_ipv4()
        ts = get_tailscale_info()
        extra_ips = [ip for ip in (lan_ip, ts.get("ip", "")) if ip]
        extra_dns = [d for d in (ts.get("dns_name", ""),) if d]
        cert_file, key_file = ensure_tls_certificate(
            cert_path=resolve_path(r_cfg.cert_file),
            key_path=resolve_path(r_cfg.key_file),
            extra_ips=extra_ips,
            extra_dns=extra_dns,
        )
        uvicorn_kwargs["ssl_certfile"] = str(cert_file)
        uvicorn_kwargs["ssl_keyfile"] = str(key_file)
        scheme = "https"

    auth = RemoteAuthManager(
        state_path=resolve_path(r_cfg.auth_state_file),
        session_ttl_hours=r_cfg.session_ttl_hours,
    )
    info = build_remote_urls(cfg, auth, running_scheme=scheme)

    local_url = f"{scheme}://127.0.0.1:{eff_port}"
    if eff_browser:
        threading.Timer(1.2, lambda: webbrowser.open(local_url)).start()

    print(f"ApplyForge Control Center ({scheme.upper()} + WSS) running at {local_url} (Ctrl+C to stop)")
    if r_cfg.enabled:
        print("Mobile Remote Control Links (token-authenticated):")
        for link in info["links"]:
            if link["label"] != "Local Desktop":
                print(f"  - {link['label']}: {link['url']}")

    uvicorn.run("ui.server:app", **uvicorn_kwargs)  # type: ignore[arg-type]


if __name__ == "__main__":
    launch_gui()
