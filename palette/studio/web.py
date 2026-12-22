"""Loopback HTTP interface for one local workspace."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import threading
import shutil
import secrets
from urllib.parse import parse_qs, unquote, urlsplit
from http.cookies import SimpleCookie
import webbrowser

from PIL import Image

from ..images.backend import executable
from .app import Busy, Studio
from ..images.images import FORMATS, MAX_BYTES, file_for, opened

STATIC = Path(__file__).with_name("static")
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
    "/assets.js": ("assets.js", "text/javascript"),
    "/model-viewer.min.js": ("model-viewer.min.js", "text/javascript"),
    "/art.svg": ("art.svg", "image/svg+xml"),
    "/logo.svg": ("logo.svg", "image/svg+xml"),
}


class Handler(BaseHTTPRequestHandler):
    def log_request(self, *args):
        pass

    def send(self, code, body, mime="application/json", size=None):
        if isinstance(body, dict):
            body = json.dumps(body, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body) if size is None else size))
        # Thumbnail IDs include the file size and modification time.
        caching = "private, max-age=300" if code == 200 and self.path.startswith("/thumb/") else "no-store"
        self.send_header("Cache-Control", caching)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' blob: data:; connect-src 'self' blob: data:; "
            "script-src 'self' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; worker-src 'self' blob:; base-uri 'none'; frame-ancestors 'none'; object-src 'none'; form-action 'self'",
        )
        self.end_headers()
        if size is None:
            self.wfile.write(body)
        else:
            shutil.copyfileobj(body, self.wfile, 65536)

    def handle_api(self):
        host = self.headers.get("Host")
        port = self.server.server_port
        suffix = "" if port == 80 else f":{port}"
        if host not in (f"127.0.0.1{suffix}", f"localhost{suffix}"):
            return self.send(403, {"error": "Use the local address printed in the terminal."})
        if self.headers.get("Sec-Fetch-Site") not in (None, "same-origin", "none"):
            return self.send(403, {"error": "Local requests only."})
        app = self.server.studio
        route = urlsplit(self.path)
        path = route.path
        params = parse_qs(route.query, max_num_fields=10)

        def arg(key, default=None):
            return params.get(key, [default])[0]

        secret = getattr(self.server, "secret", None)
        if secret:
            cookie = SimpleCookie(self.headers.get("Cookie", "")).get("palette")
            if (
                path == "/"
                and self.command == "GET"
                and secrets.compare_digest(arg("access", "").encode(), secret.encode())
            ):
                self.send_response(303)
                self.send_header("Location", "/")
                self.send_header("Set-Cookie", f"palette={secret}; HttpOnly; SameSite=Strict; Path=/")
                self.send_header("Referrer-Policy", "no-referrer")
                self.end_headers()
                return
            if not cookie or not secrets.compare_digest(cookie.value.encode(), secret.encode()):
                return self.send(403, {"error": "Use the private link printed in the terminal."})
        if self.command == "POST":
            if self.headers.get("Origin") != f"http://{host}" or "Transfer-Encoding" in self.headers:
                return self.send(403, {"error": "Use the local interface."})
            size = int(self.headers.get("Content-Length", "0"))
            revision = self.headers.get("X-Palette-Revision", "")
            mime = self.headers.get_content_type()
            if path == "/api/upload":
                suffix = arg("ext")
                if suffix not in FORMATS or FORMATS[suffix] != mime:
                    raise ValueError("Choose a PNG, JPEG or WebP image.")
                if not 0 < size <= MAX_BYTES:
                    return self.send(413, {"error": "Choose a file up to 48 MiB."})
                feather = int(arg("feather")) if "feather" in params else None
                return self.send(200, app.upload(self.rfile, size, suffix, revision, feather))
            if mime != "application/json":
                return self.send(403, {"error": "Use the local interface."})
            if not 0 < size <= 32768:
                return self.send(413, {"error": "Invalid request size."})
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("Invalid request.")
            if path == "/api/generate":
                return self.send(202, app.submit(data, revision))
            if path == "/api/assets":
                return self.send(202, app.build_assets(data, revision))
            if path == "/api/assets/delete":
                return self.send(200, app.delete_asset(data.get("id"), revision))
            if path == "/api/assets/rename":
                return self.send(200, app.rename_asset(data.get("id"), data.get("name"), revision))
            if path == "/api/assets/discard":
                return self.send(200, app.discard_build(data.get("id"), revision))
            if path == "/api/assets/tags":
                return self.send(200, {"tags": app.batches.tag(data.get("id"), data.get("tags"))})
            if path == "/api/replay":
                return self.send(
                    202,
                    app.replay(
                        data.get("id"),
                        revision,
                        enqueue=data.get("enqueue", False),
                        resume=data.get("resume", False),
                    ),
                )
            if path == "/api/star":
                return self.send(200, app.star(data.get("ids"), data.get("starred")))
            if path == "/api/delete":
                return self.send(200, app.delete(data.get("id"), revision))
            if path == "/api/tags":
                if "ids" in data:
                    return self.send(200, app.retag(data["ids"], data.get("add", []), data.get("remove", [])))
                return self.send(200, app.tag(data.get("id"), data.get("tags")))
            if path == "/api/settings":
                app.configure(data, revision=revision)
                return self.send(200, {})
            if path == "/api/cancel":
                return self.send(200, app.cancel(data.get("id")))
            if path == "/api/unload":
                return self.send(200, app.unload())
        elif path in ASSETS:
            filename, mime = ASSETS[path]
            return self.send(200, (STATIC / filename).read_bytes(), mime)
        elif path == "/api/gallery":
            return self.send(
                200,
                app.snapshot(
                    arg("group"),
                    int(arg("offset", 0)),
                    int(arg("limit", 36)),
                    arg("tag") or None,
                    arg("starred") == "1",
                ),
            )
        elif path == "/api/assets":
            return self.send(200, app.asset_snapshot())
        elif path.startswith("/asset/"):
            key, _, name = unquote(path).removeprefix("/asset/").partition("/")
            file, mime = app.batches.file(key, name)
            with file.open("rb") as stream:
                return self.send(200, stream, mime, os.fstat(stream.fileno()).st_size)
        elif path.startswith("/build/"):
            log = app.batches.log(path.removeprefix("/build/"))
            return self.send(200, log.read_bytes(), "text/plain; charset=utf-8")
        elif path == "/api/memory":
            return self.send(200, app.memory.read() | {"engine": app.engine.status()})
        elif path == "/api/status":
            return self.send(200, app.progress(arg("id")))
        elif path.startswith("/api/picture/"):
            return self.send(200, app.describe(path.split("/")[-1]))
        elif path.startswith("/mask/"):
            mask = app.mask_file(path.split("/")[-1])
            return self.send(200, mask.read_bytes(), "image/png")
        elif path.startswith(("/image/", "/thumb/")):
            pic = app.picture(path.split("/", 2)[2])
            if path.startswith("/thumb/"):
                with opened(pic.path, stamp=pic.stamp, edge=480) as source:
                    stream = io.BytesIO()
                    source.convert("RGBA").save(stream, format="WEBP", quality=86)
                return self.send(200, stream.getvalue(), "image/webp")
            with opened(pic.path, stamp=pic.stamp):
                pass
            with file_for(pic.path, pic.stamp) as stream:
                return self.send(200, stream, FORMATS[pic.path.suffix.lower()], pic.stamp[2])
        self.send(404, {"error": "Not found."})

    def do_GET(self):
        try:
            self.handle_api()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Busy as exc:
            self.send(409, {"error": str(exc)})
        except (OSError, ValueError, RecursionError, Image.DecompressionBombError) as exc:
            self.send(400, {"error": str(exc)})

    do_POST = do_GET


def serve(*, port, sd_cli, no_open, private=False, **paths):
    if not 0 <= port <= 65535:
        raise ValueError("Choose a port between 0 and 65535.")
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        server.studio = Studio(binary=executable(sd_cli), **paths)
        url = f"http://127.0.0.1:{server.server_port}/"
        server.secret = secrets.token_urlsafe(32) if private else None
        if private:
            url += "?access=" + server.secret
        print(f"Palette is running at {url}  •  Ctrl+C to stop", flush=True)
        try:
            if not no_open:
                threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.studio.close()
