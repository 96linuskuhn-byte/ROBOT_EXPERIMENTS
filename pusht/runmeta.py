"""Lauf-Metadaten und Konfigdateien: jeder Lauf speichert, womit er entstanden ist (Einstellungen, Git-Stand, Versionen, Ergebnis)."""
import json, platform, subprocess, time
from pathlib import Path


def git_info(root="."):
    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return ""
    return {"commit": run("rev-parse", "--verify", "-q", "HEAD") or None, "dirty": bool(run("status", "--porcelain"))}


def versions():
    import importlib.metadata as m
    out = {"python": platform.python_version()}
    for p in ("mujoco", "lerobot", "torch", "numpy"):
        try:
            out[p] = m.version(p)
        except Exception:
            pass
    return out


def apply_config(parser, argv=None):
    """--config datei.json setzt die Standardwerte des Parsers (Schluessel = Argumentnamen mit Unterstrich); Kommandozeile gewinnt."""
    pre, _ = parser.parse_known_args(argv)
    if getattr(pre, "config", None):
        parser.set_defaults(**json.loads(Path(pre.config).read_text()))
    return parser.parse_args(argv)


def start_run(args: dict, run_dir=None, label="run"):
    """Legt outputs/runs/<zeit>_<label>/meta.json an und gibt den Ordner zurueck."""
    d = Path(run_dir) if run_dir else Path("outputs/runs") / f"{time.strftime('%Y%m%d-%H%M%S')}_{label}"
    d.mkdir(parents=True, exist_ok=True)
    meta = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "args": args, "git": git_info(), "versions": versions()}
    (d / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return d


def finish_run(run_dir, summary: dict):
    (Path(run_dir) / "result.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
