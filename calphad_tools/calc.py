"""pycalphad calculations used by the chat agent (and usable directly).

All temperatures accept ``unit='K'`` or ``unit='C'``; results report both.
"""
from __future__ import annotations

import math
import re
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .diagrams import KELVIN, phases_for, plot_binary, plot_ternary, to_celsius_axis  # noqa: E402,F401

from . import pcache  # noqa: E402


def get_db(tdb: str):
    """Load a pycalphad Database (TDB or ChemSage .dat), cached process-wide by file content (see pcache).

    The object is shared between tools: treat it as read-only."""
    return pcache.get_db(tdb)


def to_K(t: Union[float, Sequence[float]], unit: str = "K"):
    off = KELVIN if unit.upper().startswith("C") else 0.0
    if isinstance(t, (list, tuple, np.ndarray)):
        return [float(x) + off for x in t]
    return float(t) + off


def tdb_info(tdb: str) -> Dict:
    if Path(tdb).suffix.lower() == ".dat":          # ChemSage/FactSage: summarise pycalphad's reading of it
        from .dbformats import dat_info
        return dat_info(tdb)
    from .tdbparse import content_problem, parse_tdb
    raw = parse_tdb(tdb)
    why = content_problem(Path(tdb).read_text(encoding="utf-8", errors="replace"), raw)
    if why:
        raise ValueError(f"{Path(tdb).name} is not a TDB database: {why}")
    phases = {}
    for nm, ph in raw.phases.items():
        tds = [t.kind.lower() for t in raw.phase_typedefs(ph) if t.kind != "SEQ"]
        phases[nm] = {"site_ratios": ph.site_ratios,
                      "constituents": [":".join(sl) if False else ",".join(sl) for sl in ph.constituents],
                      "model_hints": tds}
    systems = {}
    for p in raw.parameters:
        els = sorted({s for sl in p.key.constituents for s in sl if s in raw.elements and s not in ("VA", "/-")})
        if len(els) >= 2:
            systems.setdefault("-".join(els), 0)
            systems["-".join(els)] += 1
    return {"file": tdb, "elements": raw.real_elements, "species": sorted(raw.species),
            "n_phases": len(phases), "phases": phases, "n_parameters": len(raw.parameters),
            "n_functions": len(raw.functions), "temperature_limits": raw.temp_limits,
            "assessed_subsystems (parameter count)": dict(sorted(systems.items())),
            "header_comments": [c for c in raw.header_comments if c.strip("$ -")][:25],
            "parse_warnings": (raw.warnings + _tdb_problems(raw))[:20]}


def _tdb_problems(raw) -> List[str]:
    """Problems pycalphad passes over silently: parameters of undefined phases (ignored) and references to
    undefined functions (evaluated as 0).  check_tdb has the full diagnosis."""
    out: List[str] = []
    orphans: Dict[str, List[str]] = {}
    for p in raw.parameters:
        if p.key.phase not in raw.phases:
            orphans.setdefault(p.key.phase, []).append(p.raw_name)
    for ph, names in sorted(orphans.items()):
        out.append(f"{len(names)} parameter(s) for phase {ph}, which has no PHASE command, are ignored: "
                   + ", ".join(names[:4]) + (" ..." if len(names) > 4 else ""))
    users: Dict[str, List[str]] = {}
    for owner, expr in ([(f"FUNCTION {f.name}", f.expr) for f in raw.functions.values()]
                        + [(p.raw_name, p.expr) for p in raw.parameters]):
        for sym in expr.symbols():
            if sym not in raw.functions and sym != "R":
                users.setdefault(sym, []).append(owner)
    for sym, us in sorted(users.items()):
        out.append(f"undefined function {sym} referenced by {', '.join(us[:3])}{' ...' if len(us) > 3 else ''} "
                   "(pycalphad evaluates it as 0; run check_tdb)")
    return out


def _cond_values(key: str, val) -> List[float]:
    """number -> [number]; list -> those values; {"start","stop","step"} or {"values": [...]} -> values.
    A 3-number list that is not monotonic (e.g. [300, 3000, 10]) is refused: it is almost always meant as
    start/stop/step, which this tool spells as an object."""
    if isinstance(val, dict):
        if {"start", "stop"} <= set(val):
            a, b = float(val["start"]), float(val["stop"])
            st = float(val.get("step") or (b - a) / 10.0 or 1.0)
            if st == 0 or (b - a) / st < 0:
                raise ValueError(f"condition {key}: start/stop/step {val} is not a valid range")
            n = int(math.floor((b - a) / st + 1e-9)) + 1
            return [a + st * i for i in range(n)]
        if "values" in val:
            return [float(x) for x in val["values"]]
        raise ValueError(f"condition {key}: use a number, a list of values, or {{\"start\", \"stop\", \"step\"}}")
    if isinstance(val, (list, tuple)):
        vals = [float(x) for x in val]
        if len(vals) == 3 and not (vals[0] <= vals[1] <= vals[2] or vals[0] >= vals[1] >= vals[2]):
            raise ValueError(f"condition {key}: {vals} - lists are explicit values here, not [start, stop, step]. "
                             f"For a range give {{\"start\": {vals[0]:g}, \"stop\": {vals[1]:g}, \"step\": "
                             f"{vals[2]:g}}}; for these three values put them in order")
        return vals
    return [float(val)]


def _conds(elements: Sequence[str], conditions: Dict, db=None) -> Tuple[Dict, List[str]]:
    """pycalphad conditions from {"T", "P", "N", "X(EL)" / "EL", "W(EL)"}; checks elements, fraction ranges and
    the composition count.  Scalar mass fractions are converted to mole fractions (pycalphad's W conditions
    converge poorly).  Returns (conditions, notes)."""
    from pycalphad import variables as v
    els = [e.upper() for e in elements]
    out: Dict = {v.P: 101325.0, v.N: 1.0}
    xs: Dict[str, List[float]] = {}
    ws: Dict[str, List[float]] = {}
    notes: List[str] = []
    for k, val in conditions.items():
        ku = str(k).upper().replace(" ", "")
        if isinstance(val, (list, tuple)) and len(val) == 0:
            continue
        vals = _cond_values(str(k), val)
        if ku in ("T", "T_K"):
            if min(vals) <= 0:
                raise ValueError(f"T must be > 0 K (got {min(vals):g} K); check temperature_unit")
            out[v.T] = vals if len(vals) > 1 else vals[0]
        elif ku == "P":
            out[v.P] = vals if len(vals) > 1 else vals[0]
        elif ku == "N":
            out[v.N] = vals if len(vals) > 1 else vals[0]
        else:
            m = re.fullmatch(r"(X|W)\(([A-Z]{1,2})\)|([A-Z]{1,2})", ku)
            if not m:
                raise ValueError(f"unknown condition {k!r}; use T, P, X(EL) or W(EL) (mass fraction)")
            el = m.group(2) or m.group(3)
            if el not in els:
                raise ValueError(f"condition {k}: {el} is not one of the elements {els}")
            if min(vals) < 0 or max(vals) > 1:
                raise ValueError(f"{k} must be a fraction between 0 and 1 (got {min(vals):g}..{max(vals):g}); "
                                 "convert at.% / wt.% to fractions")
            (ws if m.group(1) == "W" else xs)[el] = vals
    if v.T not in out:
        raise ValueError("a temperature condition T is required")
    given = set(xs) | set(ws)
    if len(given) >= len(els):
        raise ValueError(f"give the fractions of {len(els) - 1} of the {len(els)} elements (one is the balance); "
                         f"got {sorted(given)}")
    if len(given) < len(els) - 1:
        raise ValueError(f"{len(els)} elements need {len(els) - 1} composition conditions (all but the balance); "
                         f"got {sorted(given) or 'none'}")
    if ws:
        if xs and ws:
            raise ValueError("give all compositions as X(EL) or all as W(EL), not a mix")
        if any(len(vl) > 1 for vl in ws.values()):
            raise ValueError("W(EL) conditions must be single values here (use convert_composition for a list, "
                             "or equilibrium_property_plot for W ranges)")
        mass = {e: float((db.refstates.get(e, {}) if db is not None else {}).get("mass", 0) or 0) for e in els}
        if any(m_ <= 0 for m_ in mass.values()):
            raise ValueError("this database has no atomic masses for W(EL); use X(EL) (convert_composition helps)")
        w = {e: ws[e][0] for e in ws}
        bal = [e for e in els if e not in w][0]
        w[bal] = 1 - sum(w.values())
        if w[bal] < 0:
            raise ValueError(f"mass fractions sum to more than 1 ({sum(ws[e][0] for e in ws):g})")
        tot = sum(w[e] / mass[e] for e in els)
        for e in ws:
            xs[e] = [(w[e] / mass[e]) / tot]
        notes.append("mass fractions converted: " + ", ".join(f"W({e})={w[e]:g} -> X({e})={xs[e][0]:.6g}" for e in ws))
    if all(len(vl) == 1 for vl in xs.values()) and sum(vl[0] for vl in xs.values()) > 1 + 1e-12:
        raise ValueError(f"mole fractions sum to more than 1: {({e: vl[0] for e, vl in xs.items()})}")
    for e, vl in xs.items():
        out[v.X(e)] = vl if len(vl) > 1 else vl[0]
    return out, notes


def resolve_conditions(els: Sequence[str], conditions: Dict, unit: str, db) -> Tuple[Dict, List[str]]:
    """_conds after converting a °C temperature (number, list or start/stop/values object) to K."""
    c = dict(conditions)
    for key in list(c):
        if str(key).upper() in ("T", "T_K") and str(unit).upper().startswith("C"):
            val = c[key]
            if isinstance(val, dict):
                c[key] = {k: (to_K(x, "C") if k in ("start", "stop") else
                              ([to_K(y, "C") for y in x] if k == "values" else x)) for k, x in val.items()}
            else:
                c[key] = to_K(val, "C")
    return _conds([e.upper() for e in els], c, db)


def _activity_refs(db, els, T, P) -> Dict[str, np.ndarray]:
    """Gibbs energy of each pure element in its stable state at the given temperatures (J/mol): the reference of
    the activities (a = exp((MU - G_ref) / RT))."""
    from pycalphad import equilibrium, variables as v
    out = {}
    for el in els:
        ph = phases_for(db, [el])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = equilibrium(db, [el, "VA"], ph, {v.T: T, v.P: P, v.N: 1})
        out[el] = np.asarray(r.GM.values).reshape(-1)
    return out


def _disorder_info(db, comps, phases, tol: float = 1e-4):
    """name -> function(site fractions) -> disordered-part name or None, for ordered phases with a DIS_PART
    (the same rule as the phase-diagram tools: equal site fractions on the ordering sublattices = disordered)."""
    from pycalphad import Model
    out = {}
    for name in phases:
        ph = db.phases.get(name)
        if ph is None or ph.model_hints.get("ordered_phase") != name:
            continue
        dis = ph.model_hints.get("disordered_phase")
        if not dis or dis not in db.phases:
            continue
        n_sub = len(db.phases[name].sublattices) - (len(db.phases[dis].sublattices) - 1)
        if n_sub < 2:
            continue
        from .phase_regions import disordered_name               # A1_FCC -> FCC_A1 if that phase exists (and, when
        dis = disordered_name(db, dis, phases)              # calculated too, is described alike)
        try:
            sf = Model(db, comps, name).site_fractions
        except Exception:  # noqa: BLE001 - keep the raw name
            continue
        idx = {(int(y.sublattice_index), str(y.species.name)): j for j, y in enumerate(sf)}

        def check(y, idx=idx, n_sub=n_sub, dis=dis):
            for sp in {sp for (s_, sp) in idx if s_ < n_sub}:
                vals = [y[idx[(s_, sp)]] if (s_, sp) in idx else 0.0 for s_ in range(n_sub)]
                if np.ptp(vals) > tol:
                    return None
            return dis
        out[name] = check
    return out


@pcache.cached
def equilibrium_table(tdb: str, elements: Sequence[str], conditions: Dict, unit: str = "K",
                      phases: Optional[Sequence[str]] = None, max_points: int = 60,
                      activities: bool = False) -> Dict:
    """Equilibrium at given conditions.  conditions: {"T": 1273 or [..], "X(CR)": 0.2, "P": 101325}.
    Lists are explicit values; ranges are {"start", "stop", "step"}."""
    from pycalphad import equilibrium, variables as v
    db = get_db(tdb)
    els = [e.upper() for e in elements]
    missing = [e for e in els if e not in {str(x).upper() for x in db.elements}]
    if missing:
        raise ValueError(f"{missing} not in this database; it has {sorted(str(x) for x in db.elements if str(x) not in ('VA', '/-'))}")
    comps = els + ["VA"]
    avail = phases_for(db, els)
    if phases:
        want = [str(p).upper() for p in phases]
        bad = [p for p in want if p not in avail]
        if bad:
            import difflib
            hint = "; ".join(f"{b} -> did you mean {', '.join(difflib.get_close_matches(b, avail, n=3))}?"
                             for b in bad if difflib.get_close_matches(b, avail, n=3))
            raise ValueError(f"phases {bad} are not available for {els} in this database"
                             + (f" ({hint})" if hint else "") + f"; available: {avail}")
        ph = want
        rejected = []
    else:                       # the phases the TDB rejects by default (DEFAULT_COMMAND REJECT_PHASE) left out
        from .diagrams import rejected_phases
        rejected = [p for p in avail if p in set(rejected_phases(db))]
        ph = [p for p in avail if p not in rejected] or avail
    conds, notes = resolve_conditions(els, conditions, unit, db)
    if rejected and ph is not avail:
        notes.append(f"left out {', '.join(rejected)}: the TDB rejects {'it' if len(rejected) == 1 else 'them'} by "
                     f"default (DEFAULT_COMMAND REJECT_PHASE, as Thermo-Calc does); give `phases` to include "
                     f"{'it' if len(rejected) == 1 else 'them'}")
    n_pts = int(np.prod([len(np.atleast_1d(x)) for x in conds.values()]))
    if n_pts > max_points:
        raise ValueError(f"{n_pts} condition points requested; limit is {max_points}. Use a plot tool for maps.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eq = equilibrium(db, comps, ph, conds)
    rows = []
    phase_arr = eq.Phase.values
    np_arr = eq.NP.values
    x_arr = eq.X.values
    gm = eq.GM.values
    mu = eq.MU.values
    comp_names = [str(x) for x in eq.component.values]
    cond_dims = [d for d in eq.Phase.dims if d != "vertex"]
    disorder = _disorder_info(db, comps, ph)
    y_arr = eq.Y.values if disorder else None
    renamed: Dict[str, str] = {}
    refs = None
    if activities:
        refs = _activity_refs(db, els, np.atleast_1d(conds[v.T]).tolist(), float(np.atleast_1d(conds[v.P])[0]))
        t_list = [float(t) for t in np.atleast_1d(conds[v.T])]
    R = 8.314462618
    failed = 0
    for idx in np.ndindex(*phase_arr.shape[:-1]):
        point = {d: float(eq.coords[d].values[i]) for d, i in zip(cond_dims, idx)}
        if "T" in point:
            point["T_C"] = round(point["T"] - KELVIN, 2)
        stable = []
        for vtx in range(phase_arr.shape[-1]):
            name = str(phase_arr[idx + (vtx,)])
            if not name:
                continue
            if name in disorder:
                dis = disorder[name](y_arr[idx + (vtx,)])
                if dis:
                    renamed[name] = dis
                    name = dis
            stable.append({"phase": name, "fraction": round(float(np_arr[idx + (vtx,)]), 5),
                           "composition": {cn: round(float(x_arr[idx + (vtx, j)]), 5)
                                           for j, cn in enumerate(comp_names)}})
        if not stable:
            failed += 1
        row = {"conditions": point, "GM_J_per_mol": round(float(gm[idx]), 2), "stable_phases": stable,
               "MU_J_per_mol": {cn: round(float(mu[idx + (j,)]), 2) for j, cn in enumerate(comp_names)}}
        if refs is not None:
            ti = t_list.index(min(t_list, key=lambda t: abs(t - point.get("T", t_list[0]))))
            row["activity"] = {cn: float(f"{math.exp((float(mu[idx + (j,)]) - refs[cn][ti]) / (R * point['T'])):.5g}")
                               for j, cn in enumerate(comp_names) if cn in refs}
        rows.append(row)
    out = {"tdb": tdb, "components": els, "phases_considered": ph, "points": rows}
    if activities:
        out["activity_reference"] = "pure elements in their stable state at the same T and P"
    if renamed:
        notes.append("disordered states of ordered phases reported by their disordered name: "
                     + ", ".join(f"{a} -> {b}" for a, b in renamed.items()))
    if failed:
        notes.append(f"{failed} point(s) did not converge (no stable phases, NaN): check the conditions and the "
                     "TDB's temperature range")
    if notes:
        out["notes"] = notes
    return out


def equilibrium_text(r: Dict, unit: str = "K") -> str:
    """The equilibrium result as a compact table: one line per stable phase."""
    els = r["components"]
    cel = str(unit).upper().startswith("C")
    lines = [f"tdb: {r['tdb']}; phases considered: {', '.join(r['phases_considered'])}"]
    lines += [f"note: {n}" for n in r.get("notes", [])]
    for i, p in enumerate(r["points"], 1):
        c = p["conditions"]
        conds = ", ".join((f"T={c['T_C']:g} °C" if cel else f"T={c['T']:g} K") if k == "T" else f"{k}={c[k]:g}"
                          for k in c if k not in ("T_C", "P", "N"))
        mu = ", ".join(f"MU({e})={p['MU_J_per_mol'][e]:.1f}" for e in p["MU_J_per_mol"])
        act = (", " + ", ".join(f"a({e})={a:.4g}" for e, a in p["activity"].items())) if "activity" in p else ""
        lines.append(f"[{i}] {conds}: GM={p['GM_J_per_mol']:.2f} J/mol; {mu}{act}")
        if not p["stable_phases"]:
            lines.append("    (no converged result)")
        for s in p["stable_phases"]:
            comp = " ".join(f"{e}={s['composition'].get(e, float('nan')):.5f}" for e in els)
            lines.append(f"    {s['phase']:<14} f={s['fraction']:.5f}  {comp}")
    return "\n".join(lines)


@pcache.cached
def phase_fractions_vs_T(tdb: str, elements: Sequence[str], composition: Dict[str, float], tmin: float,
                         tmax: float, out_png: str,
                         unit: str = "K", step: float = 5.0, phases: Optional[Sequence[str]] = None,
                         title: Optional[str] = None) -> Dict:
    """Step calculation: phase fractions vs T at fixed overall composition.

    ``elements`` = all elements (incl. the balance one); ``composition`` = mole fractions of
    all but the balance element, e.g. elements=[FE,CR,NI], composition={CR: .18, NI: .08}.
    """
    from pycalphad import equilibrium, variables as v
    db = get_db(tdb)
    comp = {k.upper().replace("X(", "").replace(")", ""): float(x) for k, x in composition.items()}
    els = sorted({e.upper() for e in elements} | set(comp))
    if len(comp) != len(els) - 1:
        raise ValueError(f"give mole fractions for all elements but one (balance); elements={els}, got {comp}")
    ph = list(phases) if phases else phases_for(db, els)
    lo, hi = to_K(tmin, unit), to_K(tmax, unit)
    T = np.arange(lo, hi + step / 2, step)
    conds = {v.T: T, v.P: 101325, v.N: 1, **{v.X(k): val for k, val in comp.items()}}
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eq = equilibrium(db, els + ["VA"], ph, conds)
    P = eq.Phase.values.squeeze()
    NP = eq.NP.values.squeeze()
    names = sorted({str(p) for p in np.unique(P) if str(p)})
    fig, ax = plt.subplots(figsize=(7, 4.5))
    xs = T - KELVIN if unit.upper().startswith("C") else T
    summary = {}
    for nm in names:
        frac = np.nansum(np.where(P == nm, NP, 0.0), axis=-1)
        ax.plot(xs, frac, label=nm, lw=2)
        present = xs[frac > 1e-4]
        if present.size:
            summary[nm] = {"present_from": round(float(present.min()), 1), "present_to": round(float(present.max()), 1),
                           "max_fraction": round(float(frac.max()), 4)}
    ax.set_xlabel("Temperature (°C)" if unit.upper().startswith("C") else "Temperature (K)")
    ax.set_ylabel("Phase fraction (mol)")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)
    comp_s = ", ".join(f"X({k})={val:g}" for k, val in comp.items())
    ax.set_title(title or f"{'-'.join(e.capitalize() for e in els)}   {comp_s}")
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return {"png": out_png, "phases": summary, "temperature_unit": "C" if unit.upper().startswith("C") else "K",
            "seconds": round(time.time() - t0, 1)}


@pcache.cached
def gibbs_energy_curves(tdb: str, elements: Sequence[str], temperature: float, out_png: str, unit: str = "K",
                        phases: Optional[Sequence[str]] = None, points: int = 2000) -> Dict:
    """Molar Gibbs energy vs X(second element) for each phase (lower envelope) at one T."""
    from pycalphad import calculate, variables as v
    db = get_db(tdb)
    a, b = sorted(e.upper() for e in elements)
    ph = list(phases) if phases else phases_for(db, [a, b])
    T = to_K(temperature, unit)
    fig, ax = plt.subplots(figsize=(7, 4.8))
    bins = np.linspace(0, 1, 201)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in ph:
            try:
                r = calculate(db, [a, b, "VA"], name, T=T, P=101325, N=1, output="GM", pdens=points)
            except Exception:  # noqa: BLE001
                continue
            x = r.X.sel(component=b).values.ravel()
            g = r.GM.values.ravel()
            idx = np.digitize(x, bins)
            env_x, env_g = [], []
            for k in np.unique(idx):
                m = idx == k
                j = np.argmin(g[m])
                env_x.append(x[m][j])
                env_g.append(g[m][j])
            o = np.argsort(env_x)
            ax.plot(np.array(env_x)[o], np.array(env_g)[o] / 1000.0, label=name, lw=1.8)
    ax.set_xlabel(f"Mole fraction {b.capitalize()}")
    ax.set_ylabel("G (kJ/mol)")
    ax.set_title(f"{a.capitalize()}–{b.capitalize()}  G–x curves at {T:.0f} K ({T - KELVIN:.0f} °C)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return {"png": out_png, "phases": ph}


@pcache.cached
def isopleth(tdb: str, elements: Sequence[str], vary: str, fixed: Dict[str, float], tmin: float, tmax: float,
             out_png: str, unit: str = "K", x_max: float = 1.0, x_step: float = 0.01, t_step: float = 10.0,
             phases: Optional[Sequence[str]] = None) -> Dict:
    """Vertical section: T vs X(vary) with other mole fractions fixed."""
    from pycalphad import variables as v
    from pycalphad.mapping import IsoplethStrategy, plot_isopleth
    db = get_db(tdb)
    els = [e.upper() for e in elements]
    ph = list(phases) if phases else phases_for(db, els)
    lo, hi = to_K(tmin, unit), to_K(tmax, unit)
    conds = {v.T: (lo, hi, t_step), v.X(vary.upper()): (0, x_max, x_step), v.P: 101325, v.N: 1}
    for k, val in fixed.items():
        conds[v.X(k.upper().replace("X(", "").replace(")", ""))] = float(val)
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = IsoplethStrategy(db, els + ["VA"], ph, conds)
        s.do_map()
        fig, ax = plt.subplots(figsize=(7, 4.8))
        plot_isopleth(s, ax=ax)
    ax.set_ylim(lo, hi)
    if unit.upper().startswith("C"):
        to_celsius_axis(ax)
    fx = ", ".join(f"X({k.upper()})={val:g}" for k, val in fixed.items())
    ax.set_title(f"{'-'.join(e.capitalize() for e in els)} isopleth, {fx}")
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return {"png": out_png, "phases": ph, "seconds": round(time.time() - t0, 1)}
