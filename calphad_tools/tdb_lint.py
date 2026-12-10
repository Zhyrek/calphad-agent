"""Cheap "lint before compute" checks of the databases a calculation tool loads.

pycalphad evaluates a FUNCTION that is referenced but never defined as 0 and extrapolates expressions outside
their temperature ranges, both without a word.  Every database loaded through :func:`pcache.get_db` while a tool
call runs is recorded (:func:`collect` / :func:`note_loaded`); after the call the tool layer appends one warning
line per problem (:func:`note_for_call`): undefined functions used by the parameters of the call's elements
(and phases), and requested temperatures outside the range where those parameters are defined.

The analysis of a file is cached by its content hash (``pcache.file_key``), so it costs one TDB parse per file
version.  Only TDB files are linted (a ChemSage .dat is read by pycalphad alone).
"""
from __future__ import annotations

import contextlib
import contextvars
import math
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_SEEN: contextvars.ContextVar = contextvars.ContextVar("calphad_tools_tdb_lint_seen", default=None)
_CACHE: Dict[str, Dict[str, Any]] = {}
_LOCK = threading.Lock()
_MAX_CACHE = 64
KELVIN = 273.15
NO_LINT_TOOLS = {"check_tdb"}
T_TOL = 5.0                            # K: 298.15 K on a database starting at 300 K is not worth a warning          # tools that report these problems themselves


# ------------------------------------------------------------------------------------------------- analysis
def _analyse(path: str) -> Dict[str, Any]:
    """{"params": [(phase, elements, raw_name, tmin, tmax, undefined symbols)], "functions": {name: (tmin, tmax)}}"""
    from .tdbparse import parse_tdb
    tdb = parse_tdb(path)
    real = set(tdb.real_elements)
    species_els: Dict[str, Set[str]] = {}
    for nm, sp in tdb.species.items():
        f, i, found = sp.formula.upper(), 0, set()
        while i < len(f):                       # "AL1O1.5", "C1O2": greedy 2-letter, then 1-letter element
            if f[i:i + 2] in real:
                found.add(f[i:i + 2])
                i += 2
            elif f[i] in real:
                found.add(f[i])
                i += 1
            else:
                i += 1
        species_els[nm] = found

    def els_of(constituents) -> frozenset:
        out: Set[str] = set()
        for sl in constituents:
            for s in sl:
                if s in real:
                    out.add(s)
                elif s in species_els:
                    out |= species_els[s]
        return frozenset(out)

    closure_cache: Dict[str, Tuple[Set[str], float, float]] = {}

    def closure(sym: str, stack: Tuple[str, ...] = ()) -> Tuple[Set[str], float, float]:
        """(undefined symbols reachable from sym, common T range of the functions on the way)."""
        if sym in closure_cache:
            return closure_cache[sym]
        f = tdb.functions.get(sym)
        if f is None:
            return ({sym} if sym != "R" else set()), -math.inf, math.inf
        if sym in stack:                         # circular reference: reported by check_tdb, not here
            return set(), -math.inf, math.inf
        und: Set[str] = set()
        lo, hi = f.expr.tmin, f.expr.tmax
        try:
            syms = f.expr.symbols()
        except Exception:  # noqa: BLE001 - unparsable expression: check_tdb reports it
            syms = []
        for s in syms:
            u, a, b = closure(s, stack + (sym,))
            und |= u
            lo, hi = max(lo, a), min(hi, b)
        closure_cache[sym] = (und, lo, hi)
        return closure_cache[sym]

    params = []
    for p in tdb.parameters:
        und: Set[str] = set()
        lo, hi = p.expr.tmin, p.expr.tmax
        try:
            syms = p.expr.symbols()
        except Exception:  # noqa: BLE001
            syms = []
        for s in syms:
            u, a, b = closure(s)
            und |= u
            lo, hi = max(lo, a), min(hi, b)
        params.append((p.key.phase, els_of(p.key.constituents), p.raw_name, lo, hi, tuple(sorted(und))))
    return {"params": params, "phases": set(tdb.phases)}


def analyse(path: str) -> Optional[Dict[str, Any]]:
    """Cached analysis of a TDB file (None for a .dat or an unreadable file)."""
    if Path(path).suffix.lower() == ".dat":
        return None
    try:
        from .pcache import file_key
        key = file_key(path)
    except OSError:
        return None
    with _LOCK:
        hit = _CACHE.get(key)
    if hit is not None:
        return hit
    try:
        res = _analyse(path)
    except Exception:  # noqa: BLE001 - linting must never break a calculation
        return None
    with _LOCK:
        if len(_CACHE) >= _MAX_CACHE:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = res
    return res


def _in_use(res: Dict[str, Any], elements: Optional[Iterable[str]], phases: Optional[Iterable[str]]):
    els = {str(e).upper() for e in elements} if elements else None
    phs = {str(p).upper() for p in phases} if phases else None
    for row in res["params"]:
        phase, pels = row[0], row[1]
        if phase not in res["phases"]:
            continue                                   # pycalphad ignores it (tdb_info / check_tdb report it)
        if els is not None and not pels <= els:
            continue
        if phs is not None and phase not in phs:
            continue
        yield row


def problems(path: str, elements=None, phases=None, temperatures: Sequence[float] = ()) -> List[str]:
    """Warning lines for one database and the elements / phases / temperatures (K) of a calculation."""
    res = analyse(path)
    if res is None:
        return []
    rows = list(_in_use(res, elements, phases))
    out: List[str] = []
    users: Dict[str, List[str]] = {}
    for phase, _, raw, _, _, und in rows:
        for s in und:
            users.setdefault(s, []).append(raw)
    name = Path(path).name
    if users:
        desc = "; ".join(f"{s} (used by {', '.join(u[:3])}{' ...' if len(u) > 3 else ''})"
                         for s, u in sorted(users.items())[:6])
        more = f" and {len(users) - 6} more" if len(users) > 6 else ""
        out.append(f"WARNING: {name} references undefined function(s) {desc}{more}: pycalphad evaluates an "
                   f"undefined function as 0, so these results are probably wrong. Run check_tdb on it.")
    temps = [float(t) for t in temperatures if t is not None and math.isfinite(float(t))]
    if rows and temps:
        # below the lowest T where ALL parameters in use are defined (Cp polynomials are extrapolated to low T,
        # often wildly), or above the highest T ANY of them reaches (upper limits of single parameters are often
        # arbitrary, e.g. "298.15 +UN_ASS; 300 N", so they are not used)
        lo = max(r[3] for r in rows)
        hi = max(r[4] for r in rows)
        tl, th = min(temps), max(temps)
        if math.isfinite(lo) and tl < lo - T_TOL:
            who = [r[2] for r in rows if r[3] > tl + T_TOL][:2]
            out.append(f"WARNING: T = {tl:g} K is below {lo:g} K, the lowest temperature where all parameters of "
                       f"{name} for this system are defined (e.g. {', '.join(who)}): pycalphad extrapolates the "
                       f"expressions there, so results at those temperatures are not reliable.")
        if math.isfinite(hi) and th > hi + T_TOL:
            out.append(f"WARNING: T = {th:g} K is above {hi:g} K, the highest temperature of the parameters of "
                       f"{name} for this system: pycalphad extrapolates the expressions there, so results at those "
                       f"temperatures are not reliable.")
    return out


# ------------------------------------------------------------------------------------------------- collection
@contextlib.contextmanager
def collect():
    """Record the databases loaded (pcache.get_db) while the block runs; yields the list of paths.
    A nested block (a tool call made by another tool, e.g. rerun_call) records its own loads only: its result
    text, with its warnings, becomes part of the outer result."""
    seen: List[str] = []
    tok = _SEEN.set(seen)
    try:
        yield seen
    finally:
        _SEEN.reset(tok)


def note_loaded(path: str) -> None:
    """Called by pcache.get_db: remember the database for the running tool call (if any)."""
    seen = _SEEN.get()
    if seen is not None and path not in seen:
        seen.append(path)


def _temps_of(value, off: float) -> List[float]:
    if value is None or isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [float(value) + off]
    if isinstance(value, (list, tuple)):
        if (len(value) == 3 and all(isinstance(v, (int, float)) for v in value)
                and not (value[0] <= value[1] <= value[2] or value[0] >= value[1] >= value[2])):
            value = value[:2]                    # [start, stop, step] (equilibrium_property_plot, step ranges)
        return [x for v in value for x in _temps_of(v, off)]
    if isinstance(value, dict):
        return [x for k in ("start", "stop", "values") if k in value for x in _temps_of(value[k], off)]
    return []


TEMPERATURE_KEYS = ("tmin", "tmax", "temperature", "start_temperature")


def call_temperatures(args: Dict[str, Any], unit_default: Optional[str]) -> List[float]:
    """Temperatures (K) a tool call asks for: conditions.T, tmin / tmax / temperature / start_temperature."""
    unit = args.get("temperature_unit") or args.get("unit") or unit_default
    if not unit:
        return []
    off = KELVIN if str(unit).upper().startswith("C") else 0.0
    out: List[float] = []
    try:
        cond = args.get("conditions")
        if isinstance(cond, dict):
            for k, v in cond.items():
                if str(k).upper().replace(" ", "") in ("T", "T_K"):
                    out += _temps_of(v, off)
        for k in TEMPERATURE_KEYS:
            if k in args:
                out += _temps_of(args[k], off)
    except (TypeError, ValueError):
        return []
    return out


def note_for_call(seen: Sequence[str], args: Dict[str, Any], unit_default: Optional[str] = None) -> List[str]:
    """Warning lines for the databases a tool call loaded (deduplicated; never raises)."""
    if not seen or not isinstance(args, dict):
        return []
    out: List[str] = []
    keys: Set[str] = set()
    try:
        els = args.get("elements") or args.get("components")
        els = [els] if isinstance(els, str) else els
        temps = call_temperatures(args, unit_default)
        for path in seen:
            # (no phase filter: an ordered phase also uses its DIS_PART phase's parameters)
            for line in problems(path, els if isinstance(els, (list, tuple)) else None, None, temps):
                key = line.replace(Path(path).name, "<db>")     # e.g. perturbed copies of one database
                if key not in keys:
                    keys.add(key)
                    out.append(line)
    except Exception:  # noqa: BLE001 - linting must never break a tool call
        return out
    return out
