"""ESPEI dataset tags for the tools that read a datasets folder outside an ESPEI run (fit_report,
optimize_parameters, parameter_sensitivity, edit_parameters, plot_parameter_vs_data).

ESPEI applies ``system.tags`` of its input YAML to the datasets before fitting (e.g. ``dft: {weight: 0.1,
excluded_model_contributions: [idmix, mag]}``).  A tool that loads the same datasets without the tags compares
different quantities (e.g. a mixing entropy with and without the ideal term) and reports false misfits.

:func:`prepare` resolves the tag definitions (given ``tags``, a given ``espei_input`` YAML, or a YAML next to the
datasets folder that points at it), writes a copy of the datasets with the tags applied (ESPEI's own update rules,
cached by content hash) and returns that folder plus notes - including a warning when datasets carry tags that
nothing defines.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# tool arguments (fit_report, optimize_parameters, parameter_sensitivity, edit_parameters, plot_parameter_vs_data)
TAGS_ARG = {"type": "object", "description": "ESPEI system.tags, e.g. {\"dft\": {\"weight\": 0.1, "
            "\"excluded_model_contributions\": [\"idmix\"]}}; default: from espei_input, else from an ESPEI YAML "
            "next to the datasets folder"}
ESPEI_INPUT_ARG = {"type": "string", "description": "ESPEI input YAML whose system.tags apply to the datasets"}


def _yaml(path: Path) -> Dict:
    import yaml
    return yaml.safe_load(Path(path).read_text()) or {}


def _apply(ds: Dict, tags: Dict[str, Dict]) -> Dict:
    """espei.datasets.apply_tags on one dataset dict (same rules: lists extend, dicts update, scalars replace)."""
    d = dict(ds)
    for tag, upd in tags.items():
        if tag not in (ds.get("tags") or []):
            continue
        for k, val in (upd or {}).items():
            if isinstance(val, list):
                d[k] = list(d.get(k, [])) + list(val)
            elif np.isscalar(val):
                d[k] = val
            elif isinstance(val, dict):
                dd = dict(d.get(k, {}))
                dd.update(val)
                d[k] = dd
            else:
                d[k] = val
    return d


def _files(datasets_dir: Path) -> List[Path]:
    return sorted(p for p in Path(datasets_dir).rglob("*.json") if p.is_file())


def used_tags(datasets_dir) -> Dict[str, int]:
    """tag -> number of datasets carrying it."""
    out: Dict[str, int] = {}
    for f in _files(Path(datasets_dir)):
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(d, dict):
            for t in d.get("tags") or []:
                out[str(t)] = out.get(str(t), 0) + 1
    return out


def find_yaml_tags(datasets_dir) -> Optional[Tuple[Path, Dict]]:
    """An ESPEI input YAML in the datasets folder's parent (or the folder itself) whose system.datasets is this
    folder and which defines tags."""
    dd = Path(datasets_dir).resolve()
    for folder in (dd.parent, dd):
        for y in sorted(list(folder.glob("*.yaml")) + list(folder.glob("*.yml"))):
            try:
                sysd = (_yaml(y) or {}).get("system") or {}
            except Exception:  # noqa: BLE001 - not an ESPEI YAML
                continue
            ds, tags = sysd.get("datasets"), sysd.get("tags")
            if ds and tags and (y.parent / str(ds)).resolve() == dd:
                return y, dict(tags)
    return None


def prepare(datasets_dir: str, tags: Optional[Dict] = None, espei_input: Optional[str] = None,
            cache_dir: Optional[str] = None) -> Tuple[str, List[str]]:
    """(folder to load, notes).  The folder is ``datasets_dir`` itself when no tag applies."""
    notes: List[str] = []
    src = None
    if tags is None and espei_input:
        tags = dict(((_yaml(Path(espei_input)).get("system") or {}).get("tags")) or {})
        src = f"system.tags of {Path(espei_input).name}"
    elif tags is not None:
        src = "the tags argument"
    used = used_tags(datasets_dir)
    if tags is None and used:
        hit = find_yaml_tags(datasets_dir)
        if hit:
            tags, src = hit[1], f"system.tags of {hit[0].name} (found next to the datasets)"
    tags = {str(k): v for k, v in (tags or {}).items()}
    undefined = sorted(t for t in used if t not in tags)
    if undefined:
        notes.append("WARNING: datasets carry tags with no definition here: "
                     + ", ".join(f"{t} ({used[t]} datasets)" for t in undefined)
                     + ". ESPEI applies system.tags from its input YAML (e.g. excluded_model_contributions, "
                       "weight); without them these datasets are compared differently from the fit. Pass tags "
                       "or espei_input.")
    applied = {t: v for t, v in tags.items() if t in used}
    if not applied:
        return str(datasets_dir), notes
    files = _files(Path(datasets_dir))
    h = hashlib.sha256(json.dumps(applied, sort_keys=True, default=str).encode())
    for f in files:
        h.update(str(f.relative_to(datasets_dir)).encode())
        h.update(f.read_bytes())
    out = Path(cache_dir or Path(datasets_dir).parent) / ".tagged_datasets" / h.hexdigest()[:16]
    if not (out / ".complete").exists():
        out.mkdir(parents=True, exist_ok=True)
        for f in files:
            try:
                d = json.loads(f.read_text())
            except (OSError, ValueError):
                d = None
            dst = out / f.relative_to(datasets_dir)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(d, dict):
                d = _apply(d, applied)
                dst.write_text(json.dumps(d, indent=1))
            else:
                dst.write_bytes(f.read_bytes())         # the loaders report it as before
        (out / ".complete").write_text("")
    n = sum(used[t] for t in applied)
    notes.append(f"tags applied ({src}): " + ", ".join(f"{t} -> {json.dumps(applied[t])}" for t in applied)
                 + f" ({n} dataset tag(s))")
    return str(out), notes
