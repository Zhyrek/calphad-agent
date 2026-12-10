"""Phase naming of ``scheil`` results, shared by scheil_solidification and its show_code generator.

The ``scheil`` package reports the disordered state of an order/disorder model (e.g. L12_FCC) under the name of its
disordered part (A1_FCC, A2_BCC).  If the database also has the conventional name (FCC_A1, BCC_A2), the phase is
renamed to it; if that phase itself forms too, both are the same disordered solution described twice, and their
amounts are merged into one phase (as map_phase_diagram / equilibrium_property_plot do) instead of reporting
"A1_FCC" and "FCC_A1" as two solidifying phases.

RENAME_CODE is executed here and pasted verbatim into the generated standalone scripts, so both behave the same.
"""
from __future__ import annotations

RENAME_CODE = r'''
def rename_disordered(res, db):
    """scheil names disordered states A2_BCC / A1_FCC: rename them to BCC_A2 / FCC_A1 if the TDB has those; if that
    phase forms as well (the same disordered solution described twice), merge the amounts and compositions into it.
    Returns {old name: (new name, 'renamed' or 'merged')}."""
    present = {p for p, amounts in res.cum_phase_amounts.items() if amounts and amounts[-1] > 0}
    done = {}
    for name in list(res.phase_amounts):
        m = re.fullmatch(r"([A-Z]\d+)_([A-Z]+)", name)
        alt = f"{m.group(2)}_{m.group(1)}" if m else None
        if not alt or alt not in db.phases or alt in [new for new, _ in done.values()]:
            continue
        if alt not in present:
            for d in (res.phase_amounts, res.cum_phase_amounts, res.phase_compositions):
                if name in d:
                    d[alt] = d.pop(name)
            done[name] = (alt, "renamed")
            continue
        if name not in present:
            continue
        a_old = np.asarray(res.phase_amounts.pop(name), dtype=float)
        a_new = np.asarray(res.phase_amounts[alt], dtype=float)
        res.phase_amounts[alt] = (a_old + a_new).tolist()
        c_old = np.asarray(res.cum_phase_amounts.pop(name), dtype=float)
        c_new = np.asarray(res.cum_phase_amounts[alt], dtype=float)
        res.cum_phase_amounts[alt] = (c_old + c_new).tolist()
        # compositions: amount-weighted mean where both formed (instantaneous amounts for Scheil, current amounts
        # for equilibrium solidification), else whichever is defined
        w_old, w_new = (a_old, a_new) if res.method == "scheil" else (c_old, c_new)
        x_old_all = res.phase_compositions.pop(name, {})
        for el, x_new in res.phase_compositions.get(alt, {}).items():
            xo = np.asarray(x_old_all.get(el, [np.nan] * len(x_new)), dtype=float)
            xn = np.asarray(x_new, dtype=float)
            wo, wn = np.abs(w_old[:len(xn)]), np.abs(w_new[:len(xn)])
            both = np.isfinite(xo) & np.isfinite(xn)
            tot = np.where(wo + wn > 0, wo + wn, 1.0)
            mean = np.where(wo + wn > 0, (np.nan_to_num(xo) * wo + np.nan_to_num(xn) * wn) / tot, 0.5 * (xo + xn))
            res.phase_compositions[alt][el] = np.where(both, mean, np.where(np.isfinite(xn), xn, xo)).tolist()
        done[name] = (alt, "merged")
    return done
'''

import re  # noqa: E402  (used by RENAME_CODE)

import numpy as np  # noqa: E402,F401  (used by RENAME_CODE)

exec(RENAME_CODE)  # noqa: S102 - defines rename_disordered; the same text is emitted by show_code
