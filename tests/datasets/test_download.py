from __future__ import annotations

import hashlib
import http.server
import threading
import urllib.error

import pytest

from specter3.datasets.download import (
    ChecksumMismatch,
    CorruptDownload,
    DownloadError,
    FileSpec,
    fetch,
)

PAYLOAD = bytes(range(256)) * 64


class RangeHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        start = 0
        header = self.headers.get("Range")
        if header:
            start = int(header.removeprefix("bytes=").split("-")[0])
            self.send_response(206)
        else:
            self.send_response(200)
        body = PAYLOAD[start:]
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        self.server.requests.append(header)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    httpd = http.server.HTTPServer(("127.0.0.1", 0), RangeHandler)
    httpd.requests = []
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd
    httpd.shutdown()


def _spec(url, sha256=None):
    return FileSpec(
        url=url,
        filename="payload.bin",
        sha256=sha256 or hashlib.sha256(PAYLOAD).hexdigest(),
        size=len(PAYLOAD),
    )


def test_http_download_resumes_partial_file(server, tmp_path):
    url = f"http://127.0.0.1:{server.server_port}/payload.bin"
    (tmp_path / "payload.bin.part").write_bytes(PAYLOAD[:1000])
    path = fetch(_spec(url), tmp_path, quiet=True)
    assert path.read_bytes() == PAYLOAD
    assert server.requests == ["bytes=1000-"]
    assert not (tmp_path / "payload.bin.part").exists()


def test_cached_file_is_reused(server, tmp_path):
    url = f"http://127.0.0.1:{server.server_port}/payload.bin"
    fetch(_spec(url), tmp_path, quiet=True)
    fetch(_spec(url), tmp_path, quiet=True)
    assert len(server.requests) == 1


def test_checksum_mismatch_discards_download(server, tmp_path):
    url = f"http://127.0.0.1:{server.server_port}/payload.bin"
    with pytest.raises(ChecksumMismatch):
        fetch(_spec(url, sha256="0" * 64), tmp_path, quiet=True)
    assert list(tmp_path.iterdir()) == []


def test_local_override_must_match_checksum(tmp_path):
    override = tmp_path / "local.bin"
    override.write_bytes(PAYLOAD)
    assert (
        fetch(_spec("https://unused.invalid/x"), tmp_path / "cache", override=override) == override
    )
    override.write_bytes(b"other")
    with pytest.raises(ChecksumMismatch):
        fetch(_spec("https://unused.invalid/x"), tmp_path / "cache", override=override)
    with pytest.raises(DownloadError):
        fetch(
            _spec("https://unused.invalid/x"), tmp_path / "cache", override=tmp_path / "absent.bin"
        )


class TruncatingHandler(http.server.BaseHTTPRequestHandler):
    """Promises the whole payload but drops the connection on the first request."""

    calls = 0

    def do_POST(self):
        type(self).calls += 1
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.send_response(200)
        self.send_header("Content-Length", str(len(PAYLOAD)))
        self.end_headers()
        self.wfile.write(PAYLOAD if type(self).calls > 1 else PAYLOAD[:100])

    def log_message(self, *args):
        pass


def test_truncated_post_response_is_retried(tmp_path, monkeypatch):
    monkeypatch.setattr("specter3.datasets.download.time.sleep", lambda seconds: None)
    httpd = http.server.HTTPServer(("127.0.0.1", 0), TruncatingHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        spec = FileSpec(
            url=f"http://127.0.0.1:{httpd.server_port}/efetch",
            filename="batch.txt",
            sha256=hashlib.sha256(PAYLOAD).hexdigest(),
            post_data="id=1,2,3",
        )
        assert fetch(spec, tmp_path, quiet=True).read_bytes() == PAYLOAD
        assert TruncatingHandler.calls == 2
    finally:
        httpd.shutdown()


def test_bad_request_is_retried_only_for_eutils():
    from specter3.datasets.download import _retryable

    error = urllib.error.HTTPError("https://x", 400, "Bad Request", None, None)
    assert _retryable(error, "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi")
    assert not _retryable(error, "https://huggingface.co/datasets/x")


class SplicingHandler(http.server.BaseHTTPRequestHandler):
    """Answers 200 with an error spliced into the body on the first request."""

    calls = 0

    def do_POST(self):
        type(self).calls += 1
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        body = PAYLOAD if type(self).calls > 1 else PAYLOAD[:100] + b"Error: proxy_stream()"
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def _payload_check(path):
    if path.read_bytes() != PAYLOAD:
        raise CorruptDownload(f"{path.name}: unexpected body")


def test_corrupt_body_is_retried_and_corrupt_cache_refetched(tmp_path, monkeypatch):
    monkeypatch.setattr("specter3.datasets.download.time.sleep", lambda seconds: None)
    httpd = http.server.HTTPServer(("127.0.0.1", 0), SplicingHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        spec = FileSpec(
            url=f"http://127.0.0.1:{httpd.server_port}/efetch",
            filename="batch.txt",
            post_data="id=1,2,3",
            check=_payload_check,
        )
        assert fetch(spec, tmp_path, quiet=True).read_bytes() == PAYLOAD
        assert SplicingHandler.calls == 2
        (tmp_path / "batch.txt").write_bytes(b"corrupt from an older run")
        assert fetch(spec, tmp_path, quiet=True).read_bytes() == PAYLOAD
        assert SplicingHandler.calls == 3
    finally:
        httpd.shutdown()


class MirrorHandler(http.server.BaseHTTPRequestHandler):
    """``/gone`` is 404, ``/changed`` serves other bytes, anything else the payload."""

    def do_GET(self):
        if self.path == "/gone":
            self.send_response(404)
            self.end_headers()
            return
        body = b"replaced upstream" if self.path == "/changed" else PAYLOAD
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def mirror_server():
    httpd = http.server.HTTPServer(("127.0.0.1", 0), MirrorHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def _mirrored(primary, *mirrors):
    return FileSpec(
        url=primary,
        filename="payload.bin",
        sha256=hashlib.sha256(PAYLOAD).hexdigest(),
        size=len(PAYLOAD),
        mirrors=mirrors,
    )


@pytest.mark.parametrize("primary", ["/gone", "/changed"])
def test_mirror_is_used_when_upstream_is_gone_or_changed(mirror_server, tmp_path, primary):
    spec = _mirrored(
        f"{mirror_server}{primary}", f"{mirror_server}/gone", f"{mirror_server}/mirror"
    )
    assert fetch(spec, tmp_path, quiet=True).read_bytes() == PAYLOAD
    assert sorted(path.name for path in tmp_path.iterdir()) == ["payload.bin"]


def test_every_source_failing_names_each_one(mirror_server, tmp_path):
    spec = _mirrored(f"{mirror_server}/gone", f"{mirror_server}/changed")
    with pytest.raises(DownloadError, match="every source failed") as raised:
        fetch(spec, tmp_path, quiet=True)
    assert f"{mirror_server}/gone" in str(raised.value) and "expected" in str(raised.value)
    assert list(tmp_path.iterdir()) == []


def test_mirrors_require_a_pinned_checksum():
    with pytest.raises(ValueError, match="pinned sha256"):
        FileSpec(
            url="https://example.org/x", filename="x", mirrors=("https://mirror.example.org/x",)
        )
