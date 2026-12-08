"""Local browser interface for the existing CodeLens indexes."""
import json
import subprocess
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
import io
import tokenize
from functools import lru_cache

from .ui_repos import ROOT, add_repo, get_repo, git_files, public_repositories


@lru_cache(maxsize=32)
def snapshot_commit(path, modified):
    return json.loads(path.read_text(encoding="utf-8"))["commit_sha"]


class Handler(BaseHTTPRequestHandler):
    def send_data(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(Path(__file__).with_name("ui.html").read_bytes())
            return
        if url.path == "/repos":
            return self.send_data(public_repositories())
        args = parse_qs(url.query)
        repo = args.get("repo", [""])[0]
        entry = get_repo(repo)
        if entry is None:
            return self.send_data({"error": "Unknown repository."}, 404)
        try:
            snapshot = ROOT / entry["snapshot"]
            commit = snapshot_commit(snapshot, snapshot.stat().st_mtime_ns)
            files = git_files(entry["checkout"], commit)
        except (OSError, subprocess.SubprocessError):
            return self.send_data({"error": "Could not read the pinned repository tree."}, 502)
        if url.path == "/files":
            return self.send_data({"commit": commit, "files": list(files)})
        if url.path == "/source":
            path = args.get("path", [""])[0]
            if path in files:
                cmd = ["git", "-C", str(ROOT / entry["checkout"]), "cat-file"]
                try:
                    size = int(subprocess.check_output(cmd + ["-s", files[path]], timeout=10))
                    if size > 1024 * 1024:
                        return self.send_data({"error": "This file exceeds the 1 MB preview limit."}, 413)
                    raw = subprocess.check_output(cmd + ["blob", files[path]], timeout=10)
                    if b"\0" in raw:
                        return self.send_data({"error": "This file is binary."}, 415)
                    encoding = tokenize.detect_encoding(io.BytesIO(raw).readline)[0] if path.endswith(".py") else "utf-8-sig"
                    return self.send_data({"path": path, "text": raw.decode(encoding).replace("\r\n", "\n").replace("\r", "\n")})
                except (UnicodeError, SyntaxError):
                    return self.send_data({"error": "This file cannot be previewed as text."}, 415)
                except (OSError, subprocess.SubprocessError):
                    return self.send_data({"error": "Could not read this source file."}, 502)
        return self.send_data({"error": "Source not found."}, 404)

    def do_POST(self):
        if self.path not in {"/ask", "/repos"}:
            return self.send_data({"error": "Unknown endpoint."}, 404)
        if self.headers.get("Content-Type") != "application/json":
            return self.send_data({"error": "Expected JSON."}, 415)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 1 <= length <= 16000:
                raise ValueError
            request = json.loads(self.rfile.read(length))
            if self.path == "/repos":
                return self.send_data({"name": add_repo(request["url"])}, 202)
            repo, question = request["repo"], request["question"].strip()
            entry = get_repo(repo)
            if entry is None or not 1 <= len(question) <= 1500:
                raise ValueError
        except ValueError as exc:
            return self.send_data({"error": str(exc) if self.path == "/repos" and str(exc)
                                   else "Choose a repository and enter a question."}, 400)
        except (ValueError, KeyError, TypeError, AttributeError):
            return self.send_data({"error": "Choose a repository and enter a question."}, 400)
        snapshot, index = entry["snapshot"], entry["index"]
        with tempfile.TemporaryDirectory(dir=ROOT / "artifacts") as directory:
            output = Path(directory) / "answer.json"
            try:
                subprocess.run(
                    [sys.executable, "-X", "utf8", "-m", "codelens.ask", "--query=" + question,
                     "--snapshot", snapshot, "--index-dir", index, "--output", str(output)],
                    cwd=ROOT, capture_output=True, timeout=120, check=False,
                )
            except subprocess.TimeoutExpired:
                return self.send_data({"error": "The answer request timed out."}, 504)
            if not output.exists():
                return self.send_data({"error": "CodeLens could not start the answer pipeline. Check the index and Groq key."}, 502)
            result = json.loads(output.read_text(encoding="utf-8"))
        response = result["response"]
        files = {block["id"]: block["file_path"] for block in result["context"]["blocks"]}
        claims = []
        for claim in response.get("structured_answer", {}).get("claims", []):
            citations = [{**citation, "path": files[citation["evidence_id"]]} for citation in claim["citations"]]
            claims.append({"text": claim["text"], "citations": citations})
        return self.send_data({"status": response["status"], "text": response["text"], "claims": claims})


def main():
    with ThreadingHTTPServer(("127.0.0.1", 8765), Handler) as server:
        print("CodeLens UI http://127.0.0.1:8765", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
