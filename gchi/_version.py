from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def _version_from_pyproject():
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    if not pyproject.is_file():
        return None
    import tomllib

    with pyproject.open("rb") as f:
        data = tomllib.load(f)
    return data.get("project", {}).get("version")


def get_version():
    try:
        return version("gchi")
    except PackageNotFoundError:
        return _version_from_pyproject() or None


__version__ = get_version()
