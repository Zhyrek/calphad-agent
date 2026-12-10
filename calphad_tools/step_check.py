"""Check of a step_map result against pycalphad's global minimizer (``equilibrium``).

pycalphad's StepStrategy follows composition sets from point to point.  It can lose one: e.g. in a Ni superalloy
the gamma' (L12) set merges into gamma and the step reports the gamma' solvus ~55 K too low, with NP(L12) dropping
from 0.21 to 0 (a non-physical discontinuity), while ``equilibrium`` finds the two-phase state with a lower Gibbs
energy.  This module

1. compares the step's Gibbs energy (sum_i x_i MU_i) with ``equilibrium`` at sampled points (all points next to a
   transition included) - lower equilibrium energy means the step result is not the stable state there;
2. locates, by refining with ``equilibrium``, where the stable phase set really changes around such a range;
3. flags phase-fraction discontinuities at transitions that are not invariant reactions.

The step's own CSV is left as computed; the text, the returned dict and a note on the figure carry the findings.
"""
from __future__ import annotations

import warnings
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

GM_TOL = 0.5          # J/mol: equilibrium lower than the step by more than this -> the step is not the stable state
JUMP_TOL = 0.02       # phase fraction that may not vanish/appear in one step except at an invariant reaction
MAX_SAMPLES = 64


def _gm_step(rows: List[Dict], axis_name: str, s_els: Sequence[str], fixed_x: Dict[str, float]) -> np.ndarray:
    """System Gibbs energy of every step row from its chemical potentials: GM = sum_i x_i MU_i."""
    out = []
    for r in rows:
        x = dict(fixed_x)
        if axis_name.startswith("X("):
            x[axis_name[2:-1]] = r[axis_name]
        bal = [e for e in s_els if e not in x]
        if len(bal) == 1:
            x[bal[0]] = 1.0 - sum(x.values())
        out.append(sum(x[e] * r.get(f"MU({e})", np.nan) for e in s_els))
    return np.asarray(out, dtype=float)


class _EqNames:
    """Stable phase names of equilibrium() results, named like the step (ordered -> disordered names)."""

    def __init__(self, db, comps, phases, base_conds, axis, labeler):
        self.db, self.comps, self.phases, self.base, self.axis, self.lab = db, comps, phases, base_conds, axis, labeler

    def __call__(self, values: Sequence[float]) -> Tuple[np.ndarray, List[Tuple[str, ...]]]:
        from pycalphad import equilibrium
        vals = np.asarray(values, dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            eq = equilibrium(self.db, self.comps, self.phases, {**self.base, self.axis: vals})
        gm = np.asarray(eq.GM.values, dtype=float).reshape(len(vals))
        ph = np.asarray(eq.Phase.values).reshape(len(vals), -1)
        npv = np.asarray(eq.NP.values, dtype=float).reshape(len(vals), -1)
        yv = np.asarray(eq.Y.values, dtype=float).reshape(len(vals), ph.shape[1], -1)
        names = []
        for i in range(len(vals)):
            cs = [SimpleNamespace(phase_record=SimpleNamespace(phase_name=str(p), num_statevars=0), dof=yv[i, j])
                  for j, p in enumerate(ph[i]) if str(p) and np.isfinite(npv[i, j]) and npv[i, j] > 1e-6]
            names.append(tuple(sorted(self.lab.names(cs))) if np.isfinite(gm[i]) else ("(failed)",))
        return gm, names


def _refine(eqn: _EqNames, lo: float, hi: float, set_lo, rounds: int = 2, n: int = 12) -> Optional[Dict]:
    """Where the equilibrium phase set changes from set_lo (at lo) between lo and hi; None if it does not."""
    a, b, after = lo, hi, None
    for _ in range(rounds):
        xs = np.linspace(a, b, n + 2)[1:-1]
        _, names = eqn(xs)
        k = next((i for i, nm in enumerate(names) if nm != set_lo and nm != ("(failed)",)), None)
        if k is None:
            if after is None:
                _, (nb,) = eqn([b])
                if nb == set_lo or nb == ("(failed)",):
                    return None
                after = nb
            a = xs[-1]
            continue
        after = names[k]
        a, b = (xs[k - 1] if k > 0 else a), xs[k]
    return {"at": 0.5 * (a + b), "uncertainty": 0.5 * (b - a), "below_or_left": list(set_lo),
            "above_or_right": list(after or ())}


def verify_step(db, comps, phases, conds: Dict, axis, axis_name: str, rows: List[Dict], transitions: List[Dict],
                labeler, s_els: Sequence[str], n_components: int,
                fmt: Callable[[float], str] = lambda a: f"{a:.6g}") -> Dict:
    """Check a step result (rows sorted along the axis) against equilibrium(); see the module docstring.

    Returns {"checked_points", "bad_ranges": [...], "suspect_transitions": [...], "equilibrium_transitions": [...],
    "lines": [text lines], "seconds"}."""
    import time
    from pycalphad import variables as v
    t0 = time.time()
    out = {"checked_points": 0, "bad_ranges": [], "suspect_transitions": [], "equilibrium_transitions": [],
           "lines": []}
    if len(rows) < 2:
        return out
    base = {k: val for k, val in conds.items() if k != axis}
    fixed_x = {str(k.species.name): float(val) for k, val in base.items() if isinstance(k, v.X)}
    ax = np.array([r[axis_name] for r in rows], dtype=float)
    g_step = _gm_step(rows, axis_name, s_els, fixed_x)

    # phase-fraction discontinuities at transitions that are not invariant reactions
    for t in transitions:
        i1 = int(np.searchsorted(ax, t["at"] - 1e-9))
        i0 = i1 - 1
        if i0 < 0 or i1 >= len(rows):
            continue
        both = set(t["below_or_left"]) | set(t["above_or_right"])
        invariant = axis_name in ("T_K", "P_Pa") and len(both) >= n_components + 1
        jumps = {p: rows[i0].get(f"NP({p})", 0.0) for p in t["disappears_on_increase"]}
        jumps.update({p: rows[i1].get(f"NP({p})", 0.0) for p in t["appears_on_increase"]})
        big = {p: float(f) for p, f in jumps.items() if f > JUMP_TOL}
        if big and not invariant:
            out["suspect_transitions"].append({"at": t["at"], "phase_fraction_jumps": big})

    # Gibbs-energy check at sampled points (every point next to a transition included)
    n = len(rows)
    idx = set(np.linspace(0, n - 1, min(n, MAX_SAMPLES - 4 * len(transitions)) if n > 1 else 1).astype(int).tolist())
    for t in transitions:
        i1 = int(np.searchsorted(ax, t["at"] - 1e-9))
        idx.update(i for i in (i1 - 2, i1 - 1, i1, i1 + 1, i1 + 2) if 0 <= i < n)
    idx = np.array(sorted(idx))
    eqn = _EqNames(db, comps, phases, base, axis, labeler)
    try:
        g_eq, eq_names = eqn(ax[idx])
    except Exception as e:  # noqa: BLE001 - the check must never break the step result
        out["lines"].append(f"(equilibrium check skipped: {type(e).__name__}: {e})")
        return out
    out["checked_points"] = len(idx)
    dg = g_eq - g_step[idx]
    bad = np.isfinite(dg) & (dg < -GM_TOL)

    # contiguous ranges of bad samples -> where equilibrium's phase set really changes around them
    runs, k = [], 0
    while k < len(idx):
        if bad[k]:
            j = k
            while j + 1 < len(idx) and bad[j + 1]:
                j += 1
            runs.append((k, j))
            k = j + 1
        else:
            k += 1
    for k0, k1 in runs:
        rng = {"from": float(ax[idx[k0]]), "to": float(ax[idx[k1]]), "max_dGM_J_per_mol": float(-dg[k0:k1 + 1].min()),
               "step_phases": sorted({rows[i]["stable_phases"] for i in idx[k0:k1 + 1]}),
               "equilibrium_phases": sorted({" + ".join(eq_names[k]) for k in range(k0, k1 + 1)})}
        found = []
        try:     # every change of equilibrium's phase set within the range and at its edges, located precisely
            for j in range(max(k0 - 1, 0), min(k1 + 1, len(idx) - 1)):
                if eq_names[j] != eq_names[j + 1] and ("(failed)",) not in (eq_names[j], eq_names[j + 1]):
                    r = _refine(eqn, ax[idx[j]], ax[idx[j + 1]], eq_names[j])
                    if r:
                        found.append(r)
        except Exception:  # noqa: BLE001 - the check must never break the step result
            pass
        # the step transitions inside (or at the edges of) this range are not confirmed
        lo = ax[idx[k0 - 1]] if k0 > 0 else ax[0]
        hi = ax[idx[k1 + 1]] if k1 + 1 < len(idx) else ax[-1]
        rng["step_transitions_not_confirmed"] = [t["at"] for t in transitions if lo - 1e-9 <= t["at"] <= hi + 1e-9]
        rng["equilibrium_transitions"] = found
        out["bad_ranges"].append(rng)
        out["equilibrium_transitions"] += found
    for s in out["suspect_transitions"]:
        s["confirmed_by_equilibrium"] = not any(s["at"] in r["step_transitions_not_confirmed"]
                                                for r in out["bad_ranges"])

    # text
    L = out["lines"]
    for r in out["bad_ranges"]:
        L.append(f"WARNING: from {fmt(r['from'])} to {fmt(r['to'])} the step result ({'; '.join(r['step_phases'])}) "
                 f"is NOT the stable equilibrium: pycalphad.equilibrium finds {'; '.join(r['equilibrium_phases'])} "
                 f"with a Gibbs energy lower by up to {r['max_dGM_J_per_mol']:.1f} J/mol (the step lost a "
                 "composition set). The CSV rows there are the step's metastable values.")
        for t in r["step_transitions_not_confirmed"]:
            L.append(f"  step transition at {fmt(t)}: not confirmed by equilibrium()")
        for e in r["equilibrium_transitions"]:
            gained = sorted(set(e["above_or_right"]) - set(e["below_or_left"]))
            lost = sorted(set(e["below_or_left"]) - set(e["above_or_right"]))
            ch = " ".join(([f"+{','.join(gained)}"] if gained else []) + ([f"-{','.join(lost)}"] if lost else []))
            L.append(f"  equilibrium() transition at {fmt(e['at'])} (±{e['uncertainty']:.2g}): "
                     f"{' + '.join(e['below_or_left'])} -> {' + '.join(e['above_or_right'])} ({ch})")
        L.append("  Use equilibrium_property_plot (independent equilibrium() at every grid point) over this range "
                 "for the stable phase fractions.")
    for s in out["suspect_transitions"]:
        if not s["confirmed_by_equilibrium"]:
            continue
        jumps = ", ".join(f"NP({p})={f:.3f}" for p, f in s["phase_fraction_jumps"].items())
        L.append(f"Note: at {fmt(s['at'])} a phase fraction jumps ({jumps} -> 0 or from 0) although this is not an "
                 "invariant reaction; equilibrium() agrees with the step on both sides, so it is kept.")
    out["seconds"] = round(time.time() - t0, 2)
    return out
