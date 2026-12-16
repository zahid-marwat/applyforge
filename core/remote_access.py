"""Secure TLS socket, pairing authentication, Tailscale detection, and WebSocket hub for mobile UI control."""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import secrets
import shutil
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

from core.config import AppConfig, load_app_config, resolve_path

logger = logging.getLogger(__name__)

SESSION_COOKIE_NAME = "applyforge_remote_session"


def find_tailscale_exe() -> str | None:
    """Locate Tailscale CLI binary across PATH and default Windows installation path."""
    found = shutil.which("tailscale")
    if found:
        return found
    win_default = Path(r"C:\Program Files\Tailscale\tailscale.EXE")
    if win_default.exists():
        return str(win_default)
    return None


def get_lan_ipv4() -> str:
    """Detect the host's active LAN IPv4 address without sending external traffic."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        if ip and not ip.startswith("127."):
            return ip
    except Exception:
        pass
    finally:
        sock.close()

    try:
        candidate = socket.gethostbyname(socket.gethostname())
        if candidate and not candidate.startswith("127."):
            return candidate
    except Exception:
        pass
    return "127.0.0.1"


def get_tailscale_info() -> dict[str, Any]:
    """Inspect local Tailscale status for MagicDNS hostname, IPv4, and HTTPS Serve status."""
    exe = find_tailscale_exe()
    info: dict[str, Any] = {
        "installed": bool(exe),
        "running": False,
        "ip": "",
        "dns_name": "",
        "serve_active": False,
    }
    if not exe:
        return info

    try:
        res = subprocess.run(
            [exe, "status", "--json"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            data = json.loads(res.stdout)
            info["running"] = str(data.get("BackendState", "")).lower() == "running"
            ips = [ip for ip in (data.get("TailscaleIPs") or []) if ":" not in str(ip)]
            if ips:
                info["ip"] = str(ips[0])
            self_node = data.get("Self") or {}
            dns = str(self_node.get("DNSName", "")).rstrip(".")
            info["dns_name"] = dns
    except Exception as exc:
        logger.debug("Tailscale status lookup failed: %s", exc)

    if info["running"]:
        try:
            serve_res = subprocess.run(
                [exe, "serve", "status", "--json"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if serve_res.returncode == 0 and serve_res.stdout.strip():
                serve_data = json.loads(serve_res.stdout)
                info["serve_active"] = bool(serve_data.get("Web") or serve_data.get("TCP"))
        except Exception:
            pass
    return info


def ensure_tls_certificate(
    *,
    cert_path: Path,
    key_path: Path,
    extra_ips: list[str] | None = None,
    extra_dns: list[str] | None = None,
) -> tuple[Path, Path]:
    """
    Generate or refresh an RSA-2048 SHA-256 self-signed TLS certificate with SAN entries
    for localhost, LAN IP, and Tailscale IP/DNS so mobile HTTPS + WSS sockets stay encrypted.
    """
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    san_ips: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = [
        ipaddress.ip_address("127.0.0.1"),
        ipaddress.ip_address("::1"),
    ]
    for raw_ip in extra_ips or []:
        try:
            parsed = ipaddress.ip_address(raw_ip.strip())
            if parsed not in san_ips:
                san_ips.append(parsed)
        except Exception:
            continue

    san_dns: list[str] = ["localhost", "applyforge.local"]
    for raw_dns in extra_dns or []:
        clean = raw_dns.strip().rstrip(".")
        if clean and clean not in san_dns:
            san_dns.append(clean)

    # Reuse existing valid cert if it still has >14 days validity and covers current SANs
    if cert_path.exists() and key_path.exists():
        try:
            existing = x509.load_pem_x509_certificate(cert_path.read_bytes())
            now_utc = dt.datetime.now(dt.timezone.utc)
            if existing.not_valid_after_utc > now_utc + dt.timedelta(days=14):
                ext = existing.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
                existing_ips = set(ext.get_values_for_type(x509.IPAddress))
                existing_dns = set(ext.get_values_for_type(x509.DNSName))
                if set(san_ips).issubset(existing_ips) and set(san_dns).issubset(existing_dns):
                    return cert_path, key_path
        except Exception:
            pass

    cert_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.parent.mkdir(parents=True, exist_ok=True)

    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    now_utc = dt.datetime.now(dt.timezone.utc)
    subject = issuer = x509.Name(
        [
            x509.NameAttribute(NameOID.COMMON_NAME, "ApplyForge Remote UI"),
            x509.NameAttribute(NameOID.ORGANIZATION_NAME, "ApplyForge Local Control"),
        ]
    )

    san_entries: list[x509.GeneralName] = [x509.DNSName(d) for d in san_dns] + [
        x509.IPAddress(ip) for ip in san_ips
    ]

    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(private_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now_utc - dt.timedelta(minutes=5))
        .not_valid_after(now_utc + dt.timedelta(days=365))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .sign(private_key, hashes.SHA256())
    )

    key_bytes = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    cert_bytes = cert.public_bytes(serialization.Encoding.PEM)

    key_path.write_bytes(key_bytes)
    cert_path.write_bytes(cert_bytes)
    return cert_path, key_path


class RemoteAuthManager:
    """Manages pairing tokens, HMAC-signed session cookies, and brute-force lockouts."""

    def __init__(self, state_path: Path, session_ttl_hours: int = 24) -> None:
        self.state_path = state_path
        self.session_ttl_seconds = max(1, session_ttl_hours) * 3600
        self._failed_attempts: dict[str, list[float]] = {}
        self._state = self._load_or_init()

    def _load_or_init(self) -> dict[str, str]:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        if self.state_path.exists():
            try:
                data = json.loads(self.state_path.read_text(encoding="utf-8"))
                if data.get("pairing_token") and data.get("cookie_secret"):
                    return {
                        "pairing_token": str(data["pairing_token"]),
                        "cookie_secret": str(data["cookie_secret"]),
                        "created_at": str(data.get("created_at", "")),
                    }
            except Exception:
                pass
        return self.rotate_token()

    def rotate_token(self) -> dict[str, str]:
        state = {
            "pairing_token": secrets.token_urlsafe(24),
            "cookie_secret": secrets.token_hex(32),
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        self._state = state
        return state

    @property
    def pairing_token(self) -> str:
        return self._state["pairing_token"]

    def is_locked_out(self, client_ip: str, now_ts: float | None = None) -> bool:
        now = now_ts if now_ts is not None else time.time()
        recent = [ts for ts in self._failed_attempts.get(client_ip, []) if now - ts < 60.0]
        self._failed_attempts[client_ip] = recent
        return len(recent) >= 5

    def verify_pairing_token(self, candidate: str, client_ip: str = "unknown") -> bool:
        if not candidate or self.is_locked_out(client_ip):
            return False
        if hmac.compare_digest(candidate.strip(), self.pairing_token):
            self._failed_attempts.pop(client_ip, None)
            return True
        self._failed_attempts.setdefault(client_ip, []).append(time.time())
        return False

    def create_session_cookie(self, now_ts: float | None = None) -> str:
        now = int(now_ts if now_ts is not None else time.time())
        exp = now + self.session_ttl_seconds
        payload = f"{exp}.{secrets.token_hex(8)}"
        sig = hmac.new(
            self._state["cookie_secret"].encode("utf-8"),
            payload.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return f"{payload}.{sig}"

    def verify_session_cookie(self, cookie_val: str | None, now_ts: float | None = None) -> bool:
        if not cookie_val or cookie_val.count(".") != 2:
            return False
        exp_str, nonce, sig = cookie_val.split(".", 2)
        if not exp_str.isdigit():
            return False
        now = int(now_ts if now_ts is not None else time.time())
        if int(exp_str) < now:
            return False
        payload = f"{exp_str}.{nonce}"
        expected = hmac.new(
            self._state["cookie_secret"].encode("utf-8"),
            payload.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return hmac.compare_digest(sig, expected)

    @staticmethod
    def is_localhost(client_host: str | None) -> bool:
        host = (client_host or "").strip().lower()
        return host in {"127.0.0.1", "::1", "localhost", "testclient"}

    def authorize_request(
        self,
        *,
        client_host: str | None,
        headers: dict[str, str] | Any,
        cookies: dict[str, str],
        query_params: dict[str, str] | Any,
        require_token_on_localhost: bool = False,
    ) -> tuple[bool, bool]:
        """
        Validate remote/local authentication.
        Returns `(authorized, issue_new_session_cookie)`.
        Traffic proxied via X-Forwarded-For/X-Forwarded-Host is treated as remote even if TCP peer is 127.0.0.1.
        """
        header_low = {str(k).lower(): str(v) for k, v in dict(headers).items()}
        proxied = bool(header_low.get("x-forwarded-for") or header_low.get("x-forwarded-host"))
        is_direct_local = self.is_localhost(client_host) and not proxied

        client_ip = header_low.get("x-forwarded-for", "").split(",")[0].strip() or (client_host or "unknown")

        # 1. Explicit pairing token via query (?pair=...) -> authorize and issue session cookie
        pair_param = str(query_params.get("pair", "")).strip()
        if pair_param and self.verify_pairing_token(pair_param, client_ip=client_ip):
            return True, True

        # 2. Explicit token header (Bearer / X-ApplyForge-Token)
        auth_hdr = header_low.get("authorization", "")
        bearer = auth_hdr[7:].strip() if auth_hdr.lower().startswith("bearer ") else ""
        token_hdr = bearer or header_low.get("x-applyforge-token", "").strip()
        if token_hdr and self.verify_pairing_token(token_hdr, client_ip=client_ip):
            return True, False

        # 3. Signed HttpOnly session cookie
        if self.verify_session_cookie(cookies.get(SESSION_COOKIE_NAME)):
            return True, False

        # 4. Direct local desktop access (unless user turned on localhost lock)
        if is_direct_local and not require_token_on_localhost:
            return True, False

        return False, False


def build_remote_urls(cfg: AppConfig, auth: RemoteAuthManager, *, running_scheme: str | None = None) -> dict[str, Any]:
    """Assemble ready-to-open local, Wi-Fi LAN, and Tailscale mobile pairing URLs."""
    r_cfg = cfg.remote_access
    scheme = running_scheme or ("https" if r_cfg.use_tls else "http")
    ws_scheme = "wss" if scheme == "https" else "ws"
    port = int(os.getenv("APPLYFORGE_GUI_PORT", str(r_cfg.port or 8765)))
    token = auth.pairing_token

    lan_ip = get_lan_ipv4()
    ts = get_tailscale_info()
    links: list[dict[str, str]] = []

    if ts["running"] and ts["ip"]:
        links.append(
            {
                "label": "Tailscale Mobile HTTPS (Recommended Anywhere)",
                "url": f"{scheme}://{ts['ip']}:{port}/?pair={token}",
                "ws_url": f"{ws_scheme}://{ts['ip']}:{port}/ws/remote",
                "base": f"{scheme}://{ts['ip']}:{port}",
            }
        )
    if ts["running"] and ts["serve_active"] and ts["dns_name"]:
        links.append(
            {
                "label": "Tailscale Serve Domain HTTPS (Trusted Green Padlock)",
                "url": f"https://{ts['dns_name']}/?pair={token}",
                "ws_url": f"wss://{ts['dns_name']}/ws/remote",
                "base": f"https://{ts['dns_name']}",
            }
        )
    if lan_ip and lan_ip != "127.0.0.1":
        links.append(
            {
                "label": "Home Wi-Fi / LAN HTTPS",
                "url": f"{scheme}://{lan_ip}:{port}/?pair={token}",
                "ws_url": f"{ws_scheme}://{lan_ip}:{port}/ws/remote",
                "base": f"{scheme}://{lan_ip}:{port}",
            }
        )

    links.append(
        {
            "label": "Local Desktop",
            "url": f"{scheme}://127.0.0.1:{port}/",
            "ws_url": f"{ws_scheme}://127.0.0.1:{port}/ws/remote",
            "base": f"{scheme}://127.0.0.1:{port}",
        }
    )

    return {
        "enabled": r_cfg.enabled,
        "bind_host": r_cfg.bind_host,
        "port": port,
        "use_tls": scheme == "https",
        "ws_scheme": ws_scheme,
        "require_token_on_localhost": r_cfg.require_token_on_localhost,
        "pairing_token": token,
        "lan_ip": lan_ip,
        "tailscale": ts,
        "links": links,
    }


def toggle_tailscale_serve(*, enable: bool, local_port: int, local_tls: bool) -> dict[str, Any]:
    """Enable or disable `tailscale serve --bg` HTTPS reverse proxy to the local GUI port."""
    exe = find_tailscale_exe()
    if not exe:
        raise RuntimeError("Tailscale CLI not found on this system.")
    if not enable:
        res = subprocess.run(
            [exe, "serve", "reset"],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(res.stderr.strip() or res.stdout.strip() or "Failed to reset tailscale serve.")
        return {"serve_active": False, "message": "Tailscale Serve stopped."}

    upstream = f"https+insecure://127.0.0.1:{local_port}" if local_tls else f"http://127.0.0.1:{local_port}"
    res = subprocess.run(
        [exe, "serve", "--bg", upstream],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(res.stderr.strip() or res.stdout.strip() or "Failed to start tailscale serve.")
    ts = get_tailscale_info()
    return {
        "serve_active": True,
        "dns_name": ts.get("dns_name", ""),
        "message": f"Tailscale Serve HTTPS active for https://{ts.get('dns_name', '')}",
    }


class RemoteSocketHub:
    """Tracks live authenticated WebSocket mobile/desktop clients and broadcasts updates."""

    def __init__(self) -> None:
        self._clients: set[Any] = set()

    @property
    def client_count(self) -> int:
        return len(self._clients)

    async def connect(self, websocket: Any) -> None:
        self._clients.add(websocket)

    def disconnect(self, websocket: Any) -> None:
        self._clients.discard(websocket)

    async def broadcast(self, message: dict[str, Any]) -> None:
        dead: list[Any] = []
        payload = json.dumps(message)
        for ws in list(self._clients):
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)
