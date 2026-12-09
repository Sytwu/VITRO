"""download.sh against a fake file:// host: subsets and single scenes, resume, checksum failure, skip if extracted."""

import hashlib
import http.server
import io
import subprocess
import tarfile
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
UNITS = {
    "synthetic/Cube-GrassPuffer": "scene.json",
    "controlled/Burj-Al-Arab": ("scene.json", "clean/scene.json"),  # a unit brings its clean/ too
    "controlled/Eiffel-Tower": "scene.json",
    "wild/HippocampusTrimaculatus": "scene.json",
    "capture_example/HippocampusTrimaculatus": "photos/0001.jpg",
    "wild_reneus/sample04": "overlay.json",
    "datagen_assets/objects/fish/grass_puffer": None,  # the archive holds grass_puffer.glb
}


def make_tar(unit: str, member: str | tuple | None) -> bytes:
    names = [f"{unit}/{m}" for m in ((member,) if isinstance(member, str) else member)] if member else [f"{unit}.glb"]
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for path, data in [(n, unit.encode() * 1000) for n in names] + [("ATTRIBUTION.md", b"credits")]:
            info = tarfile.TarInfo(path)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


@pytest.fixture
def host(tmp_path, monkeypatch):
    """A fake file:// mirror with one archive per unit, and download.sh pointed at it."""
    base = tmp_path / "host"
    sums = []
    for unit, member in UNITS.items():
        data = make_tar(unit, member)
        (base / unit).parent.mkdir(parents=True, exist_ok=True)
        (base / f"{unit}.tar").write_bytes(data)
        sums.append(f"{hashlib.sha256(data).hexdigest()}  {unit}.tar\n")
    (base / "SHA256SUMS").write_text("".join(sums))
    monkeypatch.setenv("VITRO_BASE_URL", base.as_uri())
    return base, ROOT / "download.sh", tmp_path / "data"


def run(script: Path, data: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(script), "--dir", str(data), *args], capture_output=True, text=True)


def test_subset_and_scene(host):
    base, script, data = host
    result = run(script, data, "controlled", "datagen_assets/objects/fish/grass_puffer")
    assert result.returncode == 0, result.stderr
    assert (data / "controlled/Burj-Al-Arab/scene.json").exists() and (data / "controlled/Eiffel-Tower/scene.json").exists()
    assert (data / "controlled/Burj-Al-Arab/clean/scene.json").exists()
    assert (data / "datagen_assets/objects/fish/grass_puffer.glb").exists()
    assert not (data / "wild_reneus").exists()
    assert not (data / "wild").exists()
    assert not list((data / ".download").rglob("*.tar"))  # archives removed without --keep

    result = run(script, data, "wild_reneus/sample04", "capture_example", "--keep")
    assert result.returncode == 0, result.stderr
    assert (data / "wild_reneus/sample04/overlay.json").exists()
    assert (data / "capture_example/HippocampusTrimaculatus/photos/0001.jpg").exists()
    assert "reneus_to_scene.py" in result.stdout
    assert (data / ".download/wild_reneus/sample04.tar").exists()


def test_skip_if_extracted(host):
    base, script, data = host
    (data / "controlled/Burj-Al-Arab").mkdir(parents=True)
    (data / "controlled/Burj-Al-Arab/scene.json").write_text("mine")
    result = run(script, data, "controlled/Burj-Al-Arab")
    assert result.returncode == 0, result.stderr
    assert "already there" in result.stdout
    assert (data / "controlled/Burj-Al-Arab/scene.json").read_text() == "mine"


def test_resume(host):
    base, script, data = host
    full = (base / "controlled/Eiffel-Tower.tar").read_bytes()
    partial = data / ".download/controlled/Eiffel-Tower.tar"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(full[: len(full) // 3])
    result = run(script, data, "controlled/Eiffel-Tower")
    assert result.returncode == 0, result.stderr
    assert "mismatch" not in result.stderr  # a broken resume would fail the checksum and download again
    assert (data / "controlled/Eiffel-Tower/scene.json").read_bytes() == b"controlled/Eiffel-Tower" * 1000


def test_corrupt_partial_is_downloaded_again(host):
    base, script, data = host
    partial = data / ".download/controlled/Eiffel-Tower.tar"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(b"garbage" * 100)
    result = run(script, data, "controlled/Eiffel-Tower")
    assert result.returncode == 0, result.stderr
    assert "downloading again" in result.stderr
    assert (data / "controlled/Eiffel-Tower/scene.json").exists()


def test_checksum_failure(host):
    base, script, data = host
    (base / "controlled/Burj-Al-Arab.tar").write_bytes(make_tar("controlled/Burj-Al-Arab", "other.json"))
    result = run(script, data, "controlled/Burj-Al-Arab")
    assert result.returncode != 0
    assert "checksum mismatch" in result.stderr
    assert not (data / "controlled/Burj-Al-Arab").exists()


def test_list_and_unknown(host):
    base, script, data = host
    result = run(script, data, "--list")
    assert result.returncode == 0, result.stderr
    assert "Burj-Al-Arab Eiffel-Tower" in result.stdout and "objects/fish/grass_puffer" in result.stdout
    result = run(script, data, "controlled/Nowhere")
    assert result.returncode != 0 and "unknown subset or scene" in result.stderr


def test_hugging_face_token_and_errors(tmp_path, monkeypatch):
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.path, self.headers.get("Authorization")))
            self.send_response(404 if self.headers.get("Authorization") != "Bearer secret" else 410)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("VITRO_BASE_URL", raising=False)
    for name in ("HF_HOME", "HF_TOKEN_PATH", "XDG_CACHE_HOME"):  # the user's own login must not leak in (or be printed)
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HF_TOKEN", "")
    host = f"http://127.0.0.1:{server.server_port}"
    script, data = ROOT / "download.sh", tmp_path / "data"
    text = script.read_text().replace("https://huggingface.co", host)
    patched = tmp_path / "download.sh"
    patched.write_text(text)
    monkeypatch.setenv("VITRO_HF_REPO", "me/vitro")
    result = run(patched, data, "controlled")  # no token: the clear message
    assert result.returncode == 1 and "hf auth login" in result.stderr and "me/vitro" in result.stderr
    assert seen[-1] == ("/datasets/me/vitro/resolve/main/SHA256SUMS", None)
    token = tmp_path / ".cache/huggingface/token"  # the cached login is used
    token.parent.mkdir(parents=True)
    token.write_text("secret\n")
    result = run(patched, data, "controlled")
    assert seen[-1][1] == "Bearer secret" and "410" in result.stderr
    monkeypatch.setenv("HF_TOKEN", "other")  # the variable wins
    run(patched, data, "controlled")
    assert seen[-1][1] == "Bearer other"
    server.shutdown()


def test_list_without_access(tmp_path, monkeypatch):
    monkeypatch.setenv("VITRO_BASE_URL", "http://127.0.0.1:9")  # nothing listens: like being offline
    result = run(ROOT / "download.sh", tmp_path / "data", "--list")
    assert result.returncode == 0 and "synthetic" in result.stdout


def test_all(host):
    base, script, data = host
    result = run(script, data, "all")
    assert result.returncode == 0, result.stderr
    assert (data / "wild/HippocampusTrimaculatus/scene.json").exists()
    assert (data / "capture_example/HippocampusTrimaculatus/photos/0001.jpg").exists()
    assert (data / "datagen_assets/objects/fish/grass_puffer.glb").exists()
