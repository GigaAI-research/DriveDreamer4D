import ast
import re
from pathlib import Path
import warnings


REPO_ROOT = Path(__file__).resolve().parent.parent


def test_requirements_excludes_unused_xformers():
    """Verify unused xformers pin conflicting with torch>=2.4 is absent."""
    req_path = REPO_ROOT / "requirements.txt"
    lines = [
        line.strip()
        for line in req_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    package_names = [
        re.split(r"[<>=!~;\s\[]", line, maxsplit=1)[0].lower() for line in lines
    ]
    assert "xformers" not in package_names


def test_xformers_is_not_imported_in_repo():
    """Ensure no Python module in the project imports xformers."""
    source_dirs = ("datasets", "models", "tools", "utils")
    for folder in source_dirs:
        for py_file in (REPO_ROOT / folder).rglob("*.py"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(
                    py_file.read_text(encoding="utf-8"), filename=str(py_file)
                )
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    assert all(
                        alias.name.split(".")[0] != "xformers" for alias in node.names
                    ), f"Unexpected xformers import in {py_file}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert node.module.split(".")[0] != "xformers", (
                        f"Unexpected xformers import in {py_file}"
                    )
