"""Read Python source from an immutable Git snapshot without executing it."""

from dataclasses import dataclass
import io
from pathlib import Path
import subprocess
import tokenize


@dataclass(frozen=True)
class SourceFile:
    path: str
    text: str

    @property
    def line_count(self) -> int:
        # Split only on newline: matches Python source line numbering.
        return self.text.count("\n") + int(bool(self.text) and not self.text.endswith("\n"))


@dataclass(frozen=True)
class RepositorySnapshot:
    commit_sha: str
    scope: str
    files: tuple[SourceFile, ...]


def _git(repo: Path, *args: str) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, check=False
    )
    if result.returncode:
        raise ValueError(result.stderr.decode("utf-8", errors="replace").strip())
    return result.stdout


def load_repository(repo: Path, scope: str = ".", revision: str = "HEAD") -> RepositorySnapshot:
    """Select tracked .py blobs under scope from one resolved commit.

    Working-tree edits and untracked files are deliberately ignored. Symlinks
    and submodules are excluded by their Git file mode. Decode Python encoding
    declarations rather than assuming every source file uses UTF-8.
    """
    scope = scope.strip("/")
    if not scope or (scope != "." and any(part in ("", ".", "..") for part in scope.split("/"))) or "\\" in scope:
        raise ValueError("Scope must be a repository-relative directory, e.g. coworker")
    commit = _git(repo, "rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}").decode().strip()
    entries = _git(repo, "ls-tree", "-r", "-z", commit)
    files = []
    for entry in entries.split(b"\0"):
        if not entry:
            continue
        metadata, raw_path = entry.split(b"\t", 1)
        mode, kind, object_id = metadata.split()
        path = raw_path.decode("utf-8")
        if mode not in (b"100644", b"100755") or kind != b"blob":
            continue
        if (scope != "." and not path.startswith(scope + "/")) or not path.endswith(".py"):
            continue
        raw = _git(repo, "cat-file", "blob", object_id.decode())
        try:
            encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
            text = raw.decode(encoding)
        except (SyntaxError, UnicodeError, LookupError) as exc:
            raise ValueError(f"Cannot decode {path}: {exc}") from exc
        # Match universal newline handling used by Python's parser.
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        files.append(SourceFile(path=path, text=text))
    if not files:
        raise ValueError(f"No tracked Python files under {scope}/ at {commit}")
    return RepositorySnapshot(commit, scope, tuple(sorted(files, key=lambda f: f.path)))
