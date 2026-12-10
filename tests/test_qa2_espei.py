"""Regression tests for the second agent QA pass on the ESPEI tools (B2, B3, B6-B10 of the QA report)."""
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pytest

from test_espei_run import _make_tb, call, write_crni_inputs

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def tb(tmp_path):
    write_crni_inputs(tmp_path / "CrNi")
    return _make_tb(tmp_path)


# --------------------------------------------------------------------------- B2: MCMC stopped early
def test_map_over_completed_iterations_only():
    from espei.utils import optimal_parameters
    from calphad_tools.espei_run import map_over_completed
    tr = np.zeros((4, 50, 3))
    lp = np.zeros((4, 50))
    tr[:, 0] = np.arange(12).reshape(4, 3) + 1.0
    lp[:, 0] = [-30.0, -10.0, -20.0, -40.0]
    # ESPEI's own MAP: all zeros when only the first iteration completed (the QA bug)
    assert np.all(optimal_parameters(tr, lp) == 0)
    best_lp, best = map_over_completed(tr, lp, 1)
    assert best_lp == -10.0 and list(best) == [4.0, 5.0, 6.0]
    # non-finite lnprob and zero-filled rows never win; nothing completed -> None
    lp[:, 0] = [-np.inf, np.nan, -20.0, -40.0]
    assert list(map_over_completed(tr, lp, 1)[1]) == [7.0, 8.0, 9.0]
    assert map_over_completed(tr, lp, 0) is None
    assert map_over_completed(np.zeros((2, 5, 3)), np.zeros((2, 5)), 3) is None


class _StopNow:
    """progress callable of a job whose stop was requested before the first iteration ended."""
    stop_requested = True

    def __call__(self, *a, **k):
        pass


def _prepare_mcmc(tb, name, iterations=50, save_interval=2):
    import yaml
    from calphad_tools.espei_run import mcmc_settings
    call(tb, "espei_generate_parameters", {"name": name, "phase_models": "CrNi/phase_models.json",
                                           "datasets": "CrNi/datasets"})
    d, settings, _, _ = mcmc_settings(tb, {"name": name, "iterations": iterations, "save_interval": save_interval,
                                           "cores": 1})
    (d / "espei_mcmc.yaml").write_text(yaml.safe_dump(settings, sort_keys=False))
    return d


def test_mcmc_stopped_after_one_iteration_writes_real_map(tb):
    from pycalphad import Database
    from calphad_tools.espei_run import mcmc_job
    d = _prepare_mcmc(tb, "stop1")
    cwd = os.getcwd()
    try:
        res = mcmc_job(str(d), progress=_StopNow())
    finally:
        os.chdir(cwd)
    assert res["interrupted"] and res["iterations_done"] == 1 and res["mcmc_tdb_written"]
    assert "1 completed iterations only" in res["text"]
    tr, lp = np.load(d / "trace.npy"), np.load(d / "lnprob.npy")
    assert tr.shape[1] == 50 and not np.any(tr[:, 1:])            # zero-filled after the first iteration
    c = int(np.argmax(lp[:, 0]))
    dbf = Database(str(d / "mcmc.tdb"))
    syms = sorted(s for s in dbf.symbols if re.fullmatch(r"VV\d+", s))
    vals = np.array([float(dbf.symbols[s].args[0]) for s in syms])
    assert np.all(vals != 0), vals                                   # was: every VV = 0
    assert np.allclose(vals, tr[c, 0], rtol=1e-6)


def test_mcmc_without_completed_iteration_writes_no_tdb(tb, monkeypatch):
    import espei.optimizers.opt_mcmc as om
    from calphad_tools.espei_run import mcmc_job
    d = _prepare_mcmc(tb, "stop0")

    class _Sampler:                       # the sampler is interrupted before its first iteration ends
        def __init__(self, nwalkers, ndim, *a, **k):
            self.chain = np.zeros((nwalkers, 50, ndim))
            self.lnprobability = np.zeros((nwalkers, 50))

        def sample(self, chains, iterations):
            raise KeyboardInterrupt
            yield
    monkeypatch.setattr(om.emcee, "EnsembleSampler", _Sampler)
    cwd = os.getcwd()
    try:
        res = mcmc_job(str(d), progress=_StopNow())
    finally:
        os.chdir(cwd)
    assert res["interrupted"] and res["iterations_done"] == 0
    assert not (d / "mcmc.tdb").exists() and not res["mcmc_tdb_written"]
    assert "NO completed MCMC iteration" in res["text"] and "mcmc_to_tdb" not in res["text"]


# --------------------------------------------------------------------------- B9
def test_job_status_unknown_id_lists_real_ids(tb):
    from calphad_tools import jobs
    jid = jobs.submit(tb, "demo", "calphad_tools.jobs:demo", {"steps": 1, "delay": 0.01})
    jobs.wait(tb, jid, 30)
    text, _, err = tb.call("job_status", {"job_id": "nonexistent-123"})
    assert err and jid in text and "''" not in text


# --------------------------------------------------------------------------- B3: disordered-part twins
CRNI_TDB = ROOT / "examples" / "tdbs" / "CrNi-06Hal.tdb"
L0 = "L(FCC_A1,CR,NI:VA;0)"


def _l0_lines(text):
    return {m.group(1): m.group(2) for m in re.finditer(r"L\((FCC_A1|A1_FCC),CR,NI:VA;0\),,\s*([^;]+);", text)}


def test_twin_gets_constant_and_T_term(tmp_path):
    from calphad_tools import param_tools as pt
    r = pt.edit_tdb(str(CRNI_TDB), [{"target": L0, "op": "add", "value": -3218.75},
                                    {"target": L0, "op": "add", "value": 2.304, "term": "T"}],
                    str(tmp_path / "e.tdb"))
    l0 = _l0_lines(Path(r["tdb"]).read_text())
    assert l0["FCC_A1"] == l0["A1_FCC"] and "8.196*T" in l0["A1_FCC"], l0       # was: A1_FCC kept -10.5*T
    assert sum("also applied to L(A1_FCC" in w for w in r["warnings"]) == 1
    # the optimiser's parameterised model carries both free parameters in the twin too
    tt = pt.TDBText.read(str(CRNI_TDB))
    fps = pt.resolve_free_params(tt, [L0, L0 + "@T"])
    l0p = _l0_lines(pt.parameterized_text(tt, fps))
    assert l0p["FCC_A1"] == l0p["A1_FCC"] and "DV0002*T" in l0p["A1_FCC"], l0p


def test_twins_only_from_dis_part_typedef(tmp_path):
    """Pairing comes from TYPE-DEF ... DIS_PART (CrNi-06Hal has one); without it, no twin update."""
    from calphad_tools import param_tools as pt
    text = CRNI_TDB.read_text()
    assert "L12_FCC DIS_PART A1_FCC" in text
    assert pt.disordered_parts(pt.TDBText(text)) == {"A1_FCC": "L12_FCC", "A2_BCC": "B2_BCC"}
    plain = re.sub(r"(?m)^ TYPE-DEF Y .*$", "", text).replace("PHASE L12_FCC %AY", "PHASE L12_FCC %A")
    (tmp_path / "nodis.tdb").write_text(plain)
    r = pt.edit_tdb(str(tmp_path / "nodis.tdb"), [{"target": L0, "op": "add", "value": 2.304, "term": "T"}],
                    str(tmp_path / "e.tdb"))
    l0 = _l0_lines(Path(r["tdb"]).read_text())
    assert l0["A1_FCC"].strip() == "+5320-10.5*T" and l0["FCC_A1"] != l0["A1_FCC"]
    assert not any("also applied" in w for w in r["warnings"])
    assert any("identical to" in w and "A1_FCC" in w for w in r["warnings"])    # names the look-alike instead


def test_optimize_writes_consistent_twins_and_scores_written_file(tmp_path):
    from calphad_tools import param_tools as pt
    write_crni_inputs(tmp_path / "CrNi")
    res = pt.optimize_job(str(CRNI_TDB), str(tmp_path / "CrNi/datasets"), str(tmp_path / "opt"),
                          parameters=[L0, L0 + "@T"], phase_models=str(tmp_path / "CrNi/phase_models.json"),
                          max_nfev=6, compare=False, output_tdb=str(tmp_path / "opt.tdb"))
    l0 = _l0_lines((tmp_path / "opt.tdb").read_text())
    assert l0["FCC_A1"] == l0["A1_FCC"], l0
    assert "-lnL of the written TDB evaluated afresh" in res["text"]
    # the afresh value is what objective_compare gives for the written file
    oc = pt.objective_compare(str(CRNI_TDB), str(tmp_path / "opt.tdb"), str(tmp_path / "CrNi/datasets"),
                              str(tmp_path / "CrNi/phase_models.json"))
    m = re.search(r"evaluated afresh: ([-\d.]+)", res["text"])
    assert abs(float(m.group(1)) - oc["nll1"]) < 1e-3


# --------------------------------------------------------------------------- B10
def test_vv_symbol_T_coefficient_unit():
    from calphad_tools import param_tools as pt
    tt = pt.TDBText.read(str(ROOT / "tests/data/espei_cu_mg/Cu-Mg-generated.tdb"))
    u = {f.label: f.unit for f in pt.resolve_free_params(tt, ["VV0020", "VV0021"])}
    assert u == {"VV0020": "J/mol/K", "VV0021": "J/mol"}


# --------------------------------------------------------------------------- B6
def test_make_phase_models_rejects_unknown_phases_and_elements(tmp_path):
    tb = _make_tb(tmp_path)
    t = str(CRNI_TDB)
    text, _, err = tb.call("make_phase_models", {"tdb": t, "elements": ["CR", "FE"], "output": "pm.json"})
    assert err and "['FE'] not in" in text and "['CR', 'NI']" in text
    text, _, err = tb.call("make_phase_models", {"tdb": t, "elements": ["CR", "NI"], "output": "pm.json",
                                                 "phases": ["LIQUID", "FCC_A1", "SIGMA", "LIQ"]})
    assert err and "['SIGMA', 'LIQ']" in text and "did you mean ['LIQUID']" in text and "BCC_A2" in text
    assert not (tb.out / "pm.json").exists()
    text, _, err = tb.call("make_phase_models", {"tdb": t, "elements": ["cr", "ni"], "output": "pm.json",
                                                 "phases": ["liquid", "FCC_A1"]})
    assert not err and sorted(json.loads((tb.out / "pm.json").read_text())["phases"]) == ["FCC_A1", "LIQUID"]


# --------------------------------------------------------------------------- B7
def test_pop_to_zpf_warns_about_unresolved_phase_names(tmp_path):
    tb = _make_tb(tmp_path)
    pop = str(ROOT / "examples/expdata/CrNi_boundaries.POP")
    text, _, err = tb.call("convert_pop_to_zpf", {"path": pop, "components": ["CR", "NI"]})
    assert not err and "WARNING: phase names ['BCC', 'FCC', 'LIQ']" in text and "tdb=" in text
    text, _, err = tb.call("convert_pop_to_zpf", {"path": pop, "components": ["CR", "NI"],
                                                  "tdb": str(CRNI_TDB), "output_dir": "ok"})
    assert not err and "WARNING" not in text


# --------------------------------------------------------------------------- B8
def test_flux_mcmc_script_waits_for_all_workers():
    from calphad_tools import espei_flux as ef
    s = ef.mcmc_script(ef.FluxSettings(nodes=2, cores_per_node=56), ef.Run(name="x", phase_models="pm.json",
                                                                            datasets="ds"))
    assert "c.wait_for_workers(112, timeout=900)" in s and "if n < 56:" in s and "--nworkers 56" in s


# --------------------------------------------------------------------------- section 3: validate tags/disabled
def test_validate_input_warns_on_undefined_tags_and_names_disabled(tmp_path):
    import shutil
    import yaml
    src = ROOT / "examples/espei/cu-mg"
    shutil.copytree(src, tmp_path / "cu-mg")
    d = tmp_path / "cu-mg"
    tb = _make_tb(tmp_path)
    text, _, err = tb.call("espei_validate_input", {"yaml": "cu-mg/run_param_gen.yaml"})
    assert not err and "do not define" not in text and "does not define" not in text, text
    y = yaml.safe_load((d / "run_param_gen.yaml").read_text())
    y["system"]["tags"].pop("estimated-entropy")
    (d / "no_tags.yaml").write_text(yaml.safe_dump(y))
    one = sorted((d / "input-data").rglob("*.json"))[0]
    ds = json.loads(one.read_text())
    ds["disabled"] = True
    one.write_text(json.dumps(ds))
    text, _, err = tb.call("espei_validate_input", {"yaml": "cu-mg/no_tags.yaml"})
    assert not err and "system.tags of the YAML does not define: estimated-entropy" in text, text
    assert "4 dataset(s) disabled" in text and one.name in text      # the example has 3 disabled already
    text, _, err = tb.call("espei_validate_input", {"phase_models": "cu-mg/phase_models.json",
                                                    "datasets": "cu-mg/input-data"})
    assert "nothing here not define" not in text and "give the yaml to check" in text


def test_write_zpf_dataset_checks_phase_names_against_tdb(tmp_path):
    tb = _make_tb(tmp_path)
    args = {"components": ["CR", "NI"], "temperatures": [1600], "temperature_unit": "K", "reference": "x",
            "values": [[["LIQUID", ["CR"], [0.4]], ["FCC", ["CR"], [0.35]]]], "output": "z.json"}
    text, _, err = tb.call("write_zpf_dataset", {**args, "tdb": str(CRNI_TDB)})
    assert err and "['FCC'] not in CrNi-06Hal.tdb" in text and "did you mean ['FCC_A1']" in text
    assert not (tb.out / "z.json").exists()
    text, _, err = tb.call("write_zpf_dataset", args)                    # without tdb: written as before
    assert not err and (tb.out / "z.json").exists()
