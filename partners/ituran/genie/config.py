"""Load paths from config.local.toml (never committed)."""
from pathlib import Path
import tomllib

HERE = Path(__file__).resolve().parent.parent


def load(path: str | Path | None = None) -> dict:
    p = Path(path) if path else HERE / "config.local.toml"
    if not p.exists():
        raise SystemExit(f"Missing {p}. Copy config.example.toml to config.local.toml and set the paths.")
    cfg = tomllib.loads(p.read_text())
    Path(cfg["paths"]["out_dir"]).mkdir(parents=True, exist_ok=True)
    return cfg
