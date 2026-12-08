"""The code version recorded in run.json and published_model.json."""

import subprocess

from forecast_correction.config import git_commit


def _git(root, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=root, check=True, capture_output=True)


def test_git_commit_marks_uncommitted_code_changes(tmp_path, monkeypatch):
    monkeypatch.delenv("FC_GIT_COMMIT", raising=False)
    (tmp_path / "src").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "src" / "x.py").write_text("a = 1\n")
    (tmp_path / "data" / "result.md").write_text("old\n")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "c")
    clean = git_commit(tmp_path)
    assert clean and not clean.endswith("-dirty")
    (tmp_path / "data" / "result.md").write_text("new\n")  # a changed result is not a code change
    (tmp_path / ".gitignore").write_text("__pycache__/\n")
    (tmp_path / "src" / "__pycache__").mkdir()
    (tmp_path / "src" / "__pycache__" / "x.pyc").write_text("")  # nor is an ignored file
    assert git_commit(tmp_path) == clean
    (tmp_path / "src" / "new.py").write_text("")  # a new source file is uploaded to Modal too
    assert git_commit(tmp_path) == clean + "-dirty"
    (tmp_path / "src" / "new.py").unlink()
    (tmp_path / "src" / "x.py").write_text("a = 2\n")
    assert git_commit(tmp_path) == clean + "-dirty"


def test_git_commit_outside_a_checkout_and_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.delenv("FC_GIT_COMMIT", raising=False)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))  # do not find a repository above tmp_path
    assert git_commit(tmp_path) is None
    monkeypatch.setenv("FC_GIT_COMMIT", "abc1234-dirty")
    assert git_commit(tmp_path) == "abc1234-dirty"


def test_the_modal_app_imports():
    import forecast_correction.modal_train as m

    assert m.app.name == "forecast-correction-train"
