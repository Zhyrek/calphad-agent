"""Regression tests for the QA-2 findings in step_map, equilibrium_property_plot / export_equilibrium_data,
scheil_solidification, rerun_call and the export_session replay."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples"
KELVIN = 273.15


def _ui():
    from calphad_tools.agent.tools import UI

    class U(UI):
        def ask(self, q, o=None):
            return ""

        def confirm(self, t, b):
            return False
    return U()


@pytest.fixture
def tb(tmp_path):
    from calphad_tools.agent.tools import ToolBox
    return ToolBox(str(EX), str(tmp_path / "out"), _ui(), "off")


def call(tb, name, args, ok=True):
    text, imgs, err = tb.call(name, args)
    assert err is (not ok), text
    return text, imgs


# ------------------------------------------------------------------------------------------------ step_map (B3)
def test_step_map_lost_composition_set_is_detected(tb):
    """StepStrategy loses the gamma' set at 982.5 C (NP(L12) 0.21 -> 0); equilibrium() puts the solvus at ~1039 C."""
    text, _ = call(tb, "step_map", {"tdb": "AlCoCrNi_Liu2016", "elements": ["AL", "CO", "CR", "NI"], "vary": "T",
                                    "start": 700, "stop": 1500, "temperature_unit": "C",
                                    "fixed": {"X(AL)": .12, "X(CO)": .1, "X(CR)": .15},
                                    "exclude_phases": ["GAS"]})
    assert "NOT the stable equilibrium" in text and "NOT confirmed by equilibrium()" in text
    line = next(ln for ln in text.splitlines() if "equilibrium() transition at" in ln)
    t_c = float(line.split("K (")[1].split(" °C")[0])
    assert 1030 < t_c < 1045 and "-L12_FCC" in line


def test_step_map_check_passes_on_a_correct_step(tb):
    text, _ = call(tb, "step_map", {"tdb": "CrNi-06Hal.tdb", "elements": ["CR", "NI"], "vary": "T", "start": 1000,
                                    "stop": 1500, "step": 10, "fixed": {"X(NI)": 0.45}, "temperature_unit": "C"})
    assert "the step result is the stable equilibrium at every checked point" in text
    assert "WARNING" not in text


def test_step_check_flags_a_metastable_range():
    """verify_step on doctored step rows: GM above equilibrium() over a range -> reported with the eq transition."""
    import warnings
    from pycalphad import variables as v
    from calphad_tools import mapping_tools as mt
    from calphad_tools.calc import get_db
    from calphad_tools.step_check import verify_step
    from pycalphad import equilibrium
    db = get_db(str(EX / "tdbs" / "CrNi-06Hal.tdb"))
    els = ["CR", "NI"]
    ph = ["BCC_A2", "FCC_A1", "LIQUID"]
    T = np.arange(1500.0, 1800.0, 10.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        eq = equilibrium(db, els + ["VA"], ph, {v.T: T, v.P: 101325, v.N: 1, v.X("CR"): 0.3})
    mu = np.asarray(eq.MU.values).reshape(len(T), 2)
    names = [" + ".join(sorted(p for p, n in zip(pp, nn) if p and n > 1e-8))
             for pp, nn in zip(np.asarray(eq.Phase.values).reshape(len(T), -1),
                               np.asarray(eq.NP.values).reshape(len(T), -1))]
    rows = [{"T_K": t, "MU(CR)": m[0], "MU(NI)": m[1], "stable_phases": n} for t, m, n in zip(T, mu, names)]
    fake = (T > 1660) & (T < 1700)            # pretend the step stayed solid (+50 J/mol) where liquid forms
    for r, f in zip(rows, fake):
        if f:
            r["MU(CR)"] += 50.0
            r["MU(NI)"] += 50.0
            r["stable_phases"] = "FCC_A1"
    lab = mt._Labeler(db, {}, False)
    chk = verify_step(db, els + ["VA"], ph, {v.T: (1500, 1790, 10), v.P: 101325, v.N: 1, v.X("CR"): 0.3},
                      v.T, "T_K", rows, [], lab, els, 2)
    assert len(chk["bad_ranges"]) == 1
    r = chk["bad_ranges"][0]
    assert 1660 < r["from"] <= r["to"] < 1700 and 45 < r["max_dGM_J_per_mol"] < 55
    assert any("LIQUID" in " ".join(e["above_or_right"]) for e in r["equilibrium_transitions"])


# ------------------------------------------------------------------------------- equilibrium_property_plot
def test_hm_t_misses_latent_heat_between_grid_points(tb):
    text, _ = call(tb, "equilibrium_property_plot", {"tdb": "CrNi-06Hal.tdb", "elements": ["CR", "NI"],
                                                     "conditions": {"T": [1600, 1760, 5], "X(CR)": 0.2},
                                                     "quantities": ["HM.T", "HM"]})
    assert "misses the latent heat of 1 phase transition" in text and "(FCC_A1 -> LIQUID)" in text
    assert "HM.T [J/K/mol]" in text and "excludes latent heat between grid points" in text


def test_t0_root_on_other_crossing_is_nan(tb):
    _, imgs = call(tb, "equilibrium_property_plot", {"tdb": "FeNi-00Ans-2SL.tdb", "elements": ["FE", "NI"],
                                                     "conditions": {"T": 900, "X(NI)": [0.24, 0.3, 0.02]},
                                                     "quantities": ["T0(FCC_A1,BCC_A2)"]})
    text = tb.call_log[-1]["result_full"]
    df = pd.read_csv(Path(imgs[0]).with_suffix(".csv"))
    t0 = df["T0(FCC_A1,BCC_A2) [K]"].to_numpy()
    assert np.isfinite(t0[:3]).all() and t0[2] < 400          # the low-T branch down to 330 K at X=0.28
    assert np.isnan(t0[3])                                     # X=0.30: only the 2174 K crossing -> NaN
    assert "OTHER crossing" in text


def test_varying_mass_fraction_converted_point_by_point(tb):
    _, imgs = call(tb, "equilibrium_property_plot", {"tdb": "CrNi-06Hal.tdb", "elements": ["CR", "NI"],
                                                     "conditions": {"T": 1100, "W(CR)": [0.35, 0.95, 0.1]},
                                                     "temperature_unit": "C", "quantities": ["NP(*)"]})
    text = tb.call_log[-1]["result_full"]
    df = pd.read_csv(Path(imgs[0]).with_suffix(".csv"))
    assert list(df.columns)[0] == "W(CR)" and np.allclose(df["W(CR)"], np.arange(0.35, 0.96, 0.1))
    assert "(failed)" not in set(df.stable_phases) and "did not converge" not in text
    assert "point by point" in text


def test_infeasible_ternary_points_are_not_failures(tb):
    args = {"tdb": "CoCrFeNiV_Choi2019.tdb", "elements": ["CR", "FE", "NI"], "temperature_unit": "C",
            "conditions": {"T": 1200, "X(CR)": [0.2, 0.8, 0.2], "X(NI)": [0.2, 0.8, 0.2]}}
    text, _ = call(tb, "export_equilibrium_data", {**args, "formats": ["csv"]})
    assert "(X sum > 1): 6" in text and "(balance = 0): 4" in text and "(failed)" not in text
    text, _ = call(tb, "equilibrium_property_plot", {**args, "quantities": ["NP(*)"]})
    assert "WARNING: equilibrium did not converge" not in text and "(X sum > 1): 6 pts" in text and "(balance = 0): 4 pts" in text


# --------------------------------------------------------------------------------------------- scheil (B6, B7)
def test_scheil_start_below_liquidus_is_explained(tb):
    text, _ = call(tb, "scheil_solidification", {"tdb": "CrNi-06Hal", "elements": ["CR", "NI"],
                                                 "composition": {"CR": 0.3}, "temperature_unit": "C",
                                                 "start_temperature": 1000}, ok=False)
    assert "below the liquidus" in text and "liquidus lies between" in text and "UnboundLocalError" not in text


def test_scheil_duplicate_fcc_description_merged(tb):
    # by default the TDB's REJECT_PHASE leaves L12_FCC out, so the duplicate cannot arise
    text, _ = call(tb, "scheil_solidification", {"tdb": "CrNi-06Hal", "elements": ["CR", "NI"],
                                                 "composition": {"CR": 0.3}, "step_temperature": 2})
    assert "A1_FCC" not in next(ln for ln in text.splitlines() if "order of formation" in ln)
    # asked for explicitly, its disordered state is merged into FCC_A1
    text, imgs = call(tb, "scheil_solidification", {"tdb": "CrNi-06Hal", "elements": ["CR", "NI"],
                                                    "composition": {"CR": 0.3}, "step_temperature": 2,
                                                    "phases": ["LIQUID", "FCC_A1", "BCC_A2", "L12_FCC", "CRNI2"]})
    order = next(ln for ln in text.splitlines() if "order of formation" in ln)
    assert "A1_FCC" not in order and "FCC_A1" in order and "total 1.000" in order
    assert "merged into FCC_A1" in text and "exclude_phases=['L12_FCC']" in text
    df = pd.read_csv(Path(imgs[0]).with_name(Path(imgs[0]).stem + "_scheil.csv"))
    assert "NP(A1_FCC)" not in df.columns and abs(df["NP(FCC_A1)"].iloc[-1] - 1) < 1e-3


def test_liquidus_search_skips_nonconverged_points(monkeypatch):
    import pycalphad
    from pycalphad import variables as v
    from calphad_tools import mapping_tools as mt
    from calphad_tools.calc import get_db
    db = get_db(str(EX / "tdbs" / "CrNi-06Hal.tdb"))
    args = (db, ["CR", "NI", "VA"], ["BCC_A2", "FCC_A1", "LIQUID"], {v.X("CR"): 0.3}, "LIQUID")
    ref = mt._liquidus_start(*args)
    real = pycalphad.equilibrium

    def failing_at_high_T(*a, **k):        # equilibrium does not converge at the hottest grid points
        eq = real(*a, **k)
        eq.GM.values[:, :, -3:] = np.nan
        eq.NP.values[:, :, -3:] = np.nan
        eq.Phase.values[:, :, -3:] = ""
        return eq
    monkeypatch.setattr(pycalphad, "equilibrium", failing_at_high_T)
    assert mt._liquidus_start(*args) == ref == 1730.0


# --------------------------------------------------------------------------------------------- rerun_call (B9)
def test_rerun_call_accepts_call_references(tb):
    def plot(name):
        call(tb, "make_plot", {"output": name, "panels": [{"operations": [{"op": "line", "x": [0, 1], "y": [0, 1]}]}]})
    plot("a.png")
    plot("b.png")
    for ref in ("@call:1", "#1", 1, "call:1"):
        text, _ = call(tb, "rerun_call", {"call": ref, "changes": {"output": "c.png"}})
        assert text.startswith("re-ran call 1 (make_plot)"), (ref, text[:200])
    text, _ = call(tb, "rerun_call", {"call": "foo"}, ok=False)
    assert "not a call reference" in text


# ------------------------------------------------------------------------------------- export_session replay
def _helpers_ns(tmp_path):
    from calphad_tools.provenance import HELPERS
    ns = {}
    exec(HELPERS, ns)  # noqa: S102
    ns.update(SESSION={"session": "t", "output_dir": str(tmp_path / "orig"), "output_dir_rel": "orig"},
              INPUTS={}, STEP_INPUTS={}, EXPECTED={}, ORIG_OUT="orig")
    return ns


def test_replay_tolerant_comparison(tmp_path):
    ns = _helpers_ns(tmp_path)
    eq = ns["_equivalent"]
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    a.write_text("T_K,X(NI)\n1000,0.30000000000001\n1100,0.4\n")
    b.write_text("T_K,X(NI)\n1000,0.30000000000002\n1100,0.4\n")
    assert eq(a, b)
    b.write_text("T_K,X(NI)\n1000,0.31\n1100,0.4\n")
    assert not eq(a, b)
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps({"x": [0.1, 0.2 + 1e-13], "seconds": 0.6, "text": "mapped in 0.6 s"}))
    b.write_text(json.dumps({"x": [0.1, 0.2], "seconds": 0.5, "text": "mapped in 0.5 s"}))
    assert eq(a, b)
    b.write_text(json.dumps({"x": [0.1, 0.3], "seconds": 0.5, "text": "mapped in 0.5 s"}))
    assert not eq(a, b)
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("check report 2026-12-09T23:04:12\nno problems found (0.6 s)\n")
    b.write_text("check report 2026-12-10T08:00:00\nno problems found (0.5 s)\n")
    assert eq(a, b)


def test_replay_redirects_outputs_outside_the_output_dir(tmp_path):
    ns = _helpers_ns(tmp_path)
    (tmp_path / "wd").mkdir()
    R = ns["Replay"](tmp_path / "wd", "rep")
    out = Path(R.tb.out)
    a = R.remap({"output_prefix": "/somewhere/abs_step", "tdb": "x.tdb"})
    assert a == {"output_prefix": str(out / "_outside" / "somewhere" / "abs_step"), "tdb": "x.tdb"}
    b = R.remap({"output_tdb": "../outside_test/w.tdb"})
    assert b["output_tdb"] == str(out / "_outside" / Path(str(tmp_path.resolve())[1:]) / "outside_test" / "w.tdb")
    # later references to a redirected output follow it; names inside the output dir are untouched
    assert R.remap({"csv": "/somewhere/abs_step.csv"})["csv"] == str(out / "_outside" / "somewhere" / "abs_step.csv")
    assert R.remap({"output": "plain.png"}) == {"output": "plain.png"}


def test_replay_lists_changed_inputs_and_keeps_outputs_inside(tmp_path):
    from calphad_tools.agent.tools import ToolBox
    wd = tmp_path / "wd"
    (wd / "tdbs").mkdir(parents=True)
    tdb = wd / "tdbs" / "mutable.tdb"
    shutil.copy(EX / "tdbs" / "CrNi-06Hal.tdb", tdb)
    tb = ToolBox(str(wd), "out", _ui(), python_tool="off", interactive=False)
    eqargs = {"tdb": "tdbs/mutable.tdb", "elements": ["CR", "NI"], "conditions": {"T": 1400, "X(NI)": 0.5},
              "quantities": ["GM"], "output_name": "eq"}
    call(tb, "equilibrium_property_plot", eqargs)                                                     # 1
    outside = tmp_path / "outside" / "w.tdb"
    call(tb, "write_database", {"tdb": "tdbs/mutable.tdb", "output_tdb": str(outside)})                # 2
    tdb.write_text(tdb.read_text().replace("+GHSERCR+7284+0.163*T", "+GHSERCR+7000+0.163*T"))        # edit
    call(tb, "equilibrium_property_plot", {**eqargs, "output_name": "eq2"})                           # 3
    text, _ = call(tb, "export_session", {"format": "script", "output": "replay.py"})
    script = tb.out / "replay.py"
    assert "EDITED during the session" in script.read_text()
    outside.unlink()
    r = subprocess.run([sys.executable, str(script), "--output-dir", "rep"], cwd=str(tmp_path),
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    summary = r.stdout.split("replay finished")[1]
    assert "step 1: input tdbs/mutable.tdb is not the version" in summary
    assert "step 2: input tdbs/mutable.tdb is not the version" in summary
    assert "step 3: input" not in summary
    assert not outside.exists()                                    # the replay did not write outside its dir
    assert list((wd / "rep" / "_outside").rglob("w.tdb"))


# ------------------------------------------------------------------------- show_code stays consistent
def _standalone_csv_matches(tb, tmp_path, target):
    from calphad_tools import codegen
    cells, ctx = codegen.build_cells(tb, target)
    assert all(c.standalone for c in cells), [(c.title, c.note) for c in cells]
    script = codegen.to_script(tb, cells, ctx)
    d = tmp_path / "run"
    d.mkdir(exist_ok=True)
    (d / "gen.py").write_text(script)
    r = subprocess.run([sys.executable, "-W", "ignore", "gen.py"], cwd=d, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-4000:]
    return d / "standalone_outputs", script


@pytest.mark.parametrize("args, col", [
    ({"tdb": "FeNi-00Ans-2SL.tdb", "elements": ["FE", "NI"], "conditions": {"T": 900, "X(NI)": [0.24, 0.3, 0.02]},
      "quantities": ["T0(FCC_A1,BCC_A2)"]}, "T0(FCC_A1,BCC_A2) [K]"),
    ({"tdb": "CrNi-06Hal.tdb", "elements": ["CR", "NI"], "conditions": {"T": 1100, "W(CR)": [0.35, 0.95, 0.1]},
      "temperature_unit": "C", "quantities": ["NP(*)"]}, "NP(FCC_A1)"),
])
def test_show_code_reproduces_t0_branch_and_w_range(tb, tmp_path, args, col):
    _, imgs = call(tb, "equilibrium_property_plot", args)
    out, script = _standalone_csv_matches(tb, tmp_path, imgs[0])
    csv = Path(imgs[0]).with_suffix(".csv")
    a, b = pd.read_csv(csv), pd.read_csv(out / csv.name)
    assert list(a.columns) == list(b.columns) and list(a.stable_phases) == list(b.stable_phases)
    assert np.allclose(a[col], b[col], equal_nan=True, rtol=1e-6)
    assert ("keep_t0_branch" in script) == ("T0(" in col)


def test_show_code_reproduces_merged_scheil_phases(tb, tmp_path):
    _, imgs = call(tb, "scheil_solidification", {"tdb": "CrNi-06Hal.tdb", "elements": ["CR", "NI"],
                                                 "composition": {"CR": 0.3}, "step_temperature": 5})
    out, script = _standalone_csv_matches(tb, tmp_path, imgs[0])
    assert "def rename_disordered(res, db)" in script
    png = Path(imgs[0])
    for suffix in ("_scheil.csv", "_equilibrium.csv"):
        a, b = pd.read_csv(png.with_name(png.stem + suffix)), pd.read_csv(out / (png.stem + suffix))
        assert list(a.columns) == list(b.columns) and "NP(A1_FCC)" not in a.columns
        assert np.allclose(a.select_dtypes("number"), b.select_dtypes("number"), equal_nan=True, rtol=1e-6)
