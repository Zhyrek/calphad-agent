"""Second MCP QA pass, phase-diagram mapping: ternary corners must not change what is mapped, metastable
tie-triangles, isopleth lines that are no phase boundary, argument conflicts, structure tags, suspicious phases."""
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from calphad_tools.agent.tools import UI, ToolBox

ROOT = Path(__file__).resolve().parent.parent
TDBS = ROOT / "examples" / "tdbs"


@pytest.fixture
def tb(tmp_path):
    for f in ("CrNi-06Hal.tdb", "FeNi-00Ans-2SL.tdb", "CoCrFeNiV_Choi2019.tdb"):
        shutil.copy(TDBS / f, tmp_path / f)
    return ToolBox(str(tmp_path), "out", UI(), "off", interactive=False)


def call(tb, name, **args):
    text, images, err = tb.call(name, args)
    return text, images, err


# ---------------------------------------------------------------------------------------------------------
# ternary corners: only the plot changes (B1/B2)
# ---------------------------------------------------------------------------------------------------------
def test_ternary_corners_map_the_same_diagram(tmp_path):
    """The mapping (and its check) runs in alphabetical element order whatever the corners: pycalphad traced
    different lines - and the labels crashed - for other axis elements (Al-Cr-Ni with Ni bottom-left)."""
    from calphad_tools.mapping_tools import map_phase_diagram
    tdb = str(TDBS / "CoCrFeNiV_Choi2019.tdb")
    out = []
    for corners in (None, {"left": "NI", "right": "CR", "top": "FE"}):
        r = map_phase_diagram(tdb, ["CR", "FE", "NI"], str(tmp_path / f"t{len(out)}.png"), temperature=900,
                              temperature_unit="C", corners=corners, label_regions=False, style="color")
        assert {"X_FE", "X_NI"} <= set(r["conditions"]) and "X_CR" not in r["conditions"]
        out.append(r)
    a, b = out
    assert b["elements"] == ["NI", "CR", "FE"]
    assert a["mapping"]["zpf_lines"] == b["mapping"]["zpf_lines"]
    tri = [sorted((tuple(sorted(i["phases"])), tuple(round(i["compositions"][n]["FE"], 4) for n in sorted(i["phases"])))
                  for i in r["invariants"]) for r in out]
    assert tri[0] == tri[1]


def test_mapping_recipe_is_alphabetical():
    from calphad_tools.phase_regions import mapping_conditions, mapping_recipe
    from pycalphad import variables as v
    rec = {"kind": "ternary", "elements": ["NI", "AL", "CR"], "phases": [], "T_K": 1273.15}
    assert mapping_recipe(rec)["elements"] == ["AL", "CR", "NI"]
    assert set(mapping_conditions(rec)) >= {v.X("CR"), v.X("NI")} and v.X("AL") not in mapping_conditions(rec)
    binary = {"kind": "binary", "elements": ["NI", "CR"]}
    assert mapping_recipe(binary) is binary


def test_grid_survives_solver_failures(monkeypatch):
    """pycalphad's solver can raise ZeroDivisionError at single points (hash-seed dependent): the grid is split
    until the bad point is alone, which gets None; the order stays pycalphad's (conditions sorted by name)."""
    import pycalphad
    from pycalphad import variables as v
    from calphad_tools import phase_regions as pr

    def fake_eq(db, comps, phases, conds, **kw):
        a, b = (np.atleast_1d(conds[k]) for k in (v.X("AL"), v.X("CR")))
        if any(abs(x - 0.5) < 1e-9 for x in a) and any(abs(y - 0.25) < 1e-9 for y in b):
            raise ZeroDivisionError("float division")
        return [(float(x), float(y)) for x in a for y in b]
    monkeypatch.setattr(pycalphad, "equilibrium", fake_eq)
    monkeypatch.setattr(pr, "_keys_from_eq", lambda eq, info: [(f"{x:g}", f"{y:g}") for x, y in eq])
    g = np.array([0.25, 0.5, 0.75])
    keys = pr.grid_keys(None, [], [], {v.T: 1000.0, v.X("CR"): g, v.X("AL"): g}, {})
    want = [(f"{x:g}", f"{y:g}") for x in g for y in g]
    want[3] = None                                  # X(AL)=0.5, X(CR)=0.25
    assert keys == want


# ---------------------------------------------------------------------------------------------------------
# tie-triangles: a mapped state below a triangle's plane makes it metastable
# ---------------------------------------------------------------------------------------------------------
def _cs(name, X, G):
    return SimpleNamespace(X=np.asarray(X, float), energy=float(G), NP=1.0, dof=np.zeros(1),
                           phase_record=SimpleNamespace(phase_name=name, num_statevars=1))


def _node(css, mu):
    return SimpleNamespace(stable_composition_sets=css, chemical_potentials=np.asarray(mu, float),
                           global_conditions={"T": 1000.0})


def test_metastable_tie_triangle_dropped():
    """Two overlapping triangles A+B+C and A+B+D: D lies 50 J/mol below the A+B+C plane (C lies 30 J/mol above the
    A+B+D plane), so A+B+C goes, and only it."""
    from calphad_tools import mapping_check as mc
    mu = np.array([-10000.0, -20000.0, -30000.0])
    XA, XB, XC, XD = (np.array(x) for x in ([0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.3, 0.3, 0.4], [0.2, 0.2, 0.6]))
    GD = float(mu @ XD) - 50.0
    mu2 = np.linalg.solve(np.array([XA, XB, XD]), [mu @ XA, mu @ XB, GD])
    meta = _node([_cs("A", XA, mu @ XA), _cs("B", XB, mu @ XB), _cs("C", XC, mu @ XC)], mu)
    stable = _node([_cs("A", XA, mu @ XA), _cs("B", XB, mu @ XB), _cs("D", XD, GD)], mu2)
    strategy = SimpleNamespace(node_queue=SimpleNamespace(nodes=[meta, stable], _current_node_index=2),
                               zpf_lines=[], elements=["A", "B", "C", "VA"])
    ctx = SimpleNamespace(kind="ternary", info={}, els=["A", "B", "C"], cs_index=[0, 1, 2], vT="T")
    rep = {"nodes_rejected": []}
    mc._drop_metastable_triangles(ctx, strategy, rep)
    assert strategy.node_queue.nodes == [stable]
    (r,) = rep["nodes_rejected"]
    assert r["reason"] == "metastable" and r["below_its_plane"]["phase"] == "D" and r["dG_J_per_mol"] > 5
    text = mc.report_text({"mode": "auto", "missing": [], "nodes_rejected": [{**r, "phases": "A+B+C"}],
                           "nodes_added": [], "trimmed": [], "duplicates": [], "complete": True},
                          {"kind": "ternary"})
    assert "metastable tie-triangle (A+B+C) rejected - D at" in text


# ---------------------------------------------------------------------------------------------------------
# isopleths: lines that are no phase boundary are not drawn; the title names mole fractions (B13, B11)
# ---------------------------------------------------------------------------------------------------------
def test_isopleth_not_boundary_not_drawn_and_title(tmp_path, monkeypatch):
    import matplotlib.axes
    from calphad_tools import mapping_tools as mt
    real = mt._isopleth_regions
    drawn, titles, n_lines = [], [], []

    def fake_regions(*a, **kw):     # the check flags line 0 as no phase boundary
        out = real(*a, **kw)
        n_lines.append(len(a[1]["lines"]))
        out["check"]["not_boundaries"] = [{"zero_phase": "X", "line": 0, "x": [0, 1], "y": [0, 1],
                                           "equilibrium_sides": ["A", "A"]}]
        return out
    real_plot = mt._plot_isopleth
    monkeypatch.setattr(mt, "_isopleth_regions", fake_regions)
    monkeypatch.setattr(mt, "_plot_isopleth", lambda ax, res, *a, **k: (drawn.append(res), real_plot(ax, res, *a, **k)))
    real_title = matplotlib.axes.Axes.set_title
    monkeypatch.setattr(matplotlib.axes.Axes, "set_title",
                        lambda self, t, *a, **k: (titles.append(t), real_title(self, t, *a, **k))[1])
    mt.map_phase_diagram(str(TDBS / "CoCrFeNiV_Choi2019.tdb"), ["FE", "CR", "NI"], str(tmp_path / "iso.png"),
                         vary="CR", fixed={"NI": 0.1}, tmin=900, tmax=1900, composition_step=0.05,
                         temperature_step=20, composition_unit="weight_percent", check_mapping="off")
    assert n_lines and len(drawn) == 1 and len(drawn[0]["lines"]) == n_lines[-1] - 1
    assert titles[0] == "Fe-Cr-Ni isopleth, x(Ni)=0.1"
    from calphad_tools.isopleth_regions import iso_check_text
    assert "not drawn" in iso_check_text({"not_boundaries": [{"zero_phase": "X", "x": [0, 1], "y": [0, 1],
                                                              "equilibrium_sides": ["A", "A"]}]})


# ---------------------------------------------------------------------------------------------------------
# arguments (robustness B9, B20); check off is said (figures B7)
# ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("args, msg", [
    ({"elements": ["CR", "NI"], "tmin": 1000, "tmax": 1000}, "tmin and tmax are equal"),
    ({"elements": ["CR", "NI"], "tmin": 800, "tmax": 1800, "temperature": 1000, "vary": "CR", "right": "NI"},
     "conflicting arguments: vary (isopleth) given for a 2-element diagram"),
    ({"elements": ["CR", "NI"], "tmin": 800, "tmax": 1800, "temperature": 1000}, "temperature (ternary isotherm) and "
                                                                                    "tmin/tmax"),
    ({"elements": ["CR", "NI", "FE"], "temperature": 1000, "tmin": 800, "tmax": 1800},
     "conflicting arguments: temperature (ternary isotherm) and tmin/tmax"),
])
def test_conflicting_or_empty_arguments(tb, args, msg):
    text, _, err = call(tb, "map_phase_diagram", tdb="CrNi-06Hal.tdb" if "FE" not in args["elements"]
                        else "CoCrFeNiV_Choi2019.tdb", **args)
    assert err and msg in text, text


def test_check_off_is_said_and_crni2_has_no_wrong_tag(tb):
    text, _, err = call(tb, "map_phase_diagram", tdb="CrNi-06Hal.tdb", elements=["CR", "NI"], tmin=500, tmax=2200,
                        check_mapping="off")
    assert not err, text
    assert "mapping check: off" in text
    assert "C15" not in text and "CrNi₂" in text


# ---------------------------------------------------------------------------------------------------------
# structure tags: an ICSD-tagged structure far above the hull is not the stable phase (CrNi2 is not C15)
# ---------------------------------------------------------------------------------------------------------
def test_implausible_icsd_structure_gives_no_tag():
    from calphad_tools import structure_id as sid
    aflow = [{"H": 0.180036, "id": "a1", "label": "AB2_cF24_227_b_c", "n": 2, "n_icsd": 1, "sg": 227},
             {"H": -0.030044, "id": "a2", "label": "AB2_oI6_71_a_e", "n": 3, "n_icsd": 0, "sg": 71},
             {"H": -0.005497, "id": "a3", "label": "AB2_tI6_139_a_e", "n": 6, "n_icsd": 0, "sg": 139}]
    oqmd = [{"H": 0.1887, "id": 1485183, "n": 4, "n_icsd": 1, "natoms": 6, "proto": "C9_SiO2",
             "sg_symbol": "Fd-3m", "stability": 0.2086},
            {"H": -0.0198, "id": 2166169, "n": 2, "n_icsd": 0, "natoms": 3, "proto": None, "sg_symbol": "Immm",
             "stability": 0.0}]
    counts = sid.parse_formula("CrNi2")
    r = sid._combine({"aflow": aflow, "oqmd": oqmd}, counts, "CrNi2", {})
    assert r is None or (r.suffix != "C15" and r.prototype != "MgCu2")
    # a plausible ICSD report still wins (MgCu2-type Laves phase with a negative formation energy)
    ok = [{"H": -0.12, "id": "b1", "label": "AB2_cF24_227_b_c", "n": 2, "n_icsd": 3, "sg": 227}]
    r2 = sid._combine({"aflow": ok}, sid.parse_formula("MgCu2"), "MgCu2", {})
    assert r2 is not None and r2.suffix == "C15"


# ---------------------------------------------------------------------------------------------------------
# suspicious phases (B17, B18) and colours (B16)
# ---------------------------------------------------------------------------------------------------------
def test_suspicious_near_identical_and_narrow_gap(tb):
    from calphad_tools import mapping_tools as mt
    U = mt._Units("K")
    res = {"invariants": [{"T_K": 1173.15, "phases": ["SIGMA", "HIGH_SIGMA", "BCC_A2"],
                           "compositions": {"SIGMA": {"CR": 0.47, "FE": 0.4953, "NI": 0.0347},
                                            "HIGH_SIGMA": {"CR": 0.4681, "FE": 0.4955, "NI": 0.0364},
                                            "BCC_A2": {"CR": 0.49, "FE": 0.481, "NI": 0.029}}}], "lines": []}
    s = mt._suspicious(res, ["CR", "FE", "NI"], "ternary", U)
    assert len(s) == 1 and "SIGMA and HIGH_SIGMA coexist at nearly the same composition" in s[0]
    text, _, err = call(tb, "map_phase_diagram", tdb="FeNi-00Ans-2SL.tdb", elements=["FE", "NI"], tmin=600,
                        tmax=1900, label_regions=False)
    assert not err, text
    assert "Suspicious" in text and "narrow miscibility gap of FCC_A1" in text


def test_hashed_phase_colours_never_take_a_named_phase_colour():
    from calphad_tools.mapping_tools import _FIXED_COLORS, phase_color
    fixed = set(_FIXED_COLORS.values())
    for n in ("AL13CO4", "AL11CR2", "ALCR2", "AL9CR4_L", "AL3NI2", "CRNI2", "CUMG2", "MU", "CHI", "ETA"):
        assert phase_color(n) not in fixed, n
    assert phase_color("L12_FCC") == _FIXED_COLORS["L12_FCC"]
