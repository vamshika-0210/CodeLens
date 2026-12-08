"""Persistent repository catalog and background indexing for the local UI."""
import json
import os
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from threading import Lock, Thread
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
CATALOG = ROOT / "artifacts/ui-repositories.json"
LOCK = Lock()
BUILTINS = {
    "OpenWorker": ("repos/openworker", "artifacts/snapshot.json", "artifacts/code-aware"),
    "ItsDangerous": ("repos/itsdangerous", "artifacts/itsdangerous/snapshot.json", "artifacts/itsdangerous/index"),
}
JOBS = {}


def catalog():
    data = {name: {"checkout": checkout, "snapshot": snapshot, "index": index, "state": "ready"}
            for name, (checkout, snapshot, index) in BUILTINS.items()
            if (ROOT / index / "index.json").is_file() and (ROOT / snapshot).is_file()}
    if CATALOG.exists():
        data.update(json.loads(CATALOG.read_text(encoding="utf-8")))
    return data


def get_repo(name):
    with LOCK:
        return catalog().get(name)


def public_repositories():
    with LOCK:
        return [{"name": name, "state": "ready"} for name in catalog()] + [
            {"name": name, **job} for name, job in JOBS.items()
        ]


def add_repo(url):
    parsed = urlsplit(url.strip())
    match = re.fullmatch(r"/([A-Za-z0-9][A-Za-z0-9-]*)/([A-Za-z0-9_.-]+)/?", parsed.path)
    if parsed.scheme != "https" or parsed.netloc.lower() != "github.com" or not match or parsed.query or parsed.fragment:
        raise ValueError("Enter an HTTPS GitHub repository URL, such as https://github.com/owner/repo.")
    owner, repo = match.groups()
    repo = repo.removesuffix(".git")
    if not repo or repo in {".", ".."}:
        raise ValueError("Enter a GitHub repository name.")
    name = f"{owner.lower()}/{repo.lower()}"
    with LOCK:
        if name in catalog() or JOBS.get(name, {}).get("state") in {"cloning", "indexing"}:
            return name
        if any(job["state"] in {"cloning", "indexing"} for job in JOBS.values()):
            raise ValueError("A repository is already indexing. Try again once it finishes.")
        JOBS[name] = {"state": "cloning"}
        Thread(target=index_repo, args=(name,), daemon=True).start()
    return name


def index_repo(name):
    # Each attempt gets its own checkout, so retries never overwrite a completed index.
    from tempfile import mkdtemp

    base = ROOT / "artifacts/ui-repos"
    try:
        base.mkdir(parents=True, exist_ok=True)
        work = Path(mkdtemp(prefix="repo-", dir=base))
        checkout, snapshot, index = work / "repo", work / "snapshot.json", work / "index"
        subprocess.run(["git", "-c", "credential.helper=", "-c", "http.followRedirects=false",
                        "clone", "--depth", "1", "--no-checkout", "--", f"https://github.com/{name}.git", str(checkout)],
                       cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=180,
                       env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
        with LOCK:
            JOBS[name] = {"state": "indexing"}
        from dataclasses import asdict
        from .loader import load_repository
        snapshot.write_text(json.dumps(asdict(load_repository(checkout, scope="."))), encoding="utf-8")
        subprocess.run([sys.executable, "-X", "utf8", "-m", "codelens.hybrid", "index",
                        "--snapshot", str(snapshot), "--index-dir", str(index)],
                       cwd=ROOT, capture_output=True, check=True, timeout=7200)
        with LOCK:
            data = json.loads(CATALOG.read_text(encoding="utf-8")) if CATALOG.exists() else {}
            data[name] = {"checkout": str(checkout.relative_to(ROOT)), "snapshot": str(snapshot.relative_to(ROOT)),
                          "index": str(index.relative_to(ROOT)), "state": "ready"}
            pending = CATALOG.with_suffix(".tmp")
            pending.write_text(json.dumps(data, indent=2), encoding="utf-8")
            pending.replace(CATALOG)
            del JOBS[name]
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        message = str(exc) if isinstance(exc, ValueError) else (
            "GitHub clone failed. Check that the repository is public and reachable."
            if JOBS[name]["state"] == "cloning" else "Indexing failed. Check the local embedding model and Python source."
        )
        with LOCK:
            JOBS[name] = {"state": "error", "error": message}


@lru_cache(maxsize=16)
def git_files(checkout, commit):
    output = subprocess.check_output(["git", "-C", str(ROOT / checkout), "ls-tree", "-r", "-z", commit],
                                     stderr=subprocess.DEVNULL, timeout=15)
    files = {}
    for item in output.split(b"\0"):
        if not item:
            continue
        metadata, path = item.split(b"\t", 1)
        mode, kind, oid = metadata.split()
        if kind == b"blob" and mode in {b"100644", b"100755"}:
            files[path.decode("utf-8", errors="replace")] = oid.decode("ascii")
    return files
