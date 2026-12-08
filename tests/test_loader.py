import subprocess
from pathlib import Path
import tempfile
import unittest

from codelens.loader import load_repository


class LoaderTests(unittest.TestCase):
    def test_snapshot_is_committed_scoped_and_line_preserving(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            def git(*args):
                return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True).stdout
            git("init")
            (repo / "coworker").mkdir()
            source = repo / "coworker" / "sample.py"
            source.write_bytes(b"# coding: latin-1\r\nname = 'caf\xe9'\r\n")
            (repo / "outside.py").write_text("pass\n")
            (repo / "coworker" / "notes.md").write_text("Not source")
            git("add", ".")
            git("-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "fixture")
            commit = git("rev-parse", "HEAD").decode().strip()
            source.write_text("raise RuntimeError('must not execute')\n")
            (repo / "coworker" / "untracked.py").write_text("pass\n")
            snapshot = load_repository(repo, "coworker")
            self.assertEqual(snapshot.commit_sha, commit)
            self.assertEqual([f.path for f in snapshot.files], ["coworker/sample.py"])
            self.assertEqual(snapshot.files[0].text, "# coding: latin-1\nname = 'café'\n")
            self.assertEqual(snapshot.files[0].line_count, 2)
            self.assertEqual([f.path for f in load_repository(repo).files], ["coworker/sample.py", "outside.py"])
            with self.assertRaisesRegex(ValueError, "No tracked Python"):
                load_repository(repo, "missing")
            with self.assertRaises(ValueError):
                load_repository(repo, "../coworker")


if __name__ == "__main__":
    unittest.main()
