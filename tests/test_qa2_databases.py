"""Second QA pass, TDB database / merge area: order-disorder twins in merges, DEFAULT_COMMAND REJECT_PHASE in the
calculation tools and on rewrite, the shaded ternary with L12_FCC, boundary shifts in staged_merge, write_database
with ordered phases excluded, check_tdb on phases without the element, edit_parameters details, small UX fixes."""
import shutil
from pathlib import Path

import pytest

from calphad_tools.agent.tools import UI, ToolBox
from calphad_tools.tdbparse import parse_tdb

ROOT = Path(__file__).resolve().parent.parent
TDBS = ROOT / "examples" / "tdbs"
SRC = ["CrFe-82Her.tdb", "CrNi-06Hal.tdb", "FeNi-00Ans-2SL.tdb"]
DEC = {"parameter:G(FCC_A1,CR:VA;0)": "db1",
       "default:2:DEFAULT_COM REJECT_PHASE L12_FCC B2_BCC A1_FCC A2_BCC": "keep",
       "default:3:DEFAULT_COM REJECT_PHASE FCC_A1": "drop"}


def call(tb, name, **args):
    return tb.call(name, args)


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    d = tmp_path_factory.mktemp("qa2db")
    for f in SRC + ["Cr-Fe_her.tdb"]:
        shutil.copy(TDBS / f, d / f)
    tb = ToolBox(str(d), "out", UI(), "off", interactive=False)
    text, _, err = call(tb, "merge_tdbs", tdbs=SRC, output="m.tdb", decisions=DEC)
    assert not err, text
    return tb, d, text


def _expr(db, raw):
    p = [p for p in db.parameters if p.raw_name.replace(" ", "") == raw]
    assert p, raw
    return p[-1].expr.canonical_exprs()


# ---------------------------------------------------------------------------------------------------- B3
def test_merge_disordered_part_follows_its_twin(ws):
    tb, d, text = ws
    m = parse_tdb(str(d / "out" / "m.tdb"))
    her = parse_tdb(str(TDBS / "CrFe-82Her.tdb"))
    # the fcc-Cr decision (db1 = 82Her) reaches A1_FCC, the disordered part of L12_FCC, too
    assert _expr(m, "G(A1_FCC,CR:VA;0)") == _expr(her, "G(FCC_A1,CR:VA)")
    # the Cr-Fe fcc interaction (from a file without L12_FCC/A1_FCC) is copied into A1_FCC
    assert _expr(m, "L(A1_FCC,CR,FE:VA;0)") == _expr(her, "L(FCC_A1,CR,FE:VA;0)")
    assert "A1_FCC (disordered part of L12_FCC, described like FCC_A1" in text
    # Cr-Fe with every phase: no spurious disordered-L12 field (it took over at x(Cr)=0.12, 1190 K)
    from pycalphad import Database, equilibrium, variables as v
    db = Database(str(d / "out" / "m.tdb"))
    eq = equilibrium(db, ["CR", "FE", "VA"], sorted(db.phases), {v.T: 1190, v.P: 101325, v.N: 1, v.X("CR"): 0.12})
    assert {str(p) for p in eq.Phase.values.ravel() if p} == {"BCC_A2", "FCC_A1"}


def test_merge_warns_for_new_mixing_in_a_disordered_part_without_twin(tmp_path):
    from calphad_tools.merge import plan_merge
    # sources whose only fcc is L12_FCC / A1_FCC (FCC_A1 removed): A1_FCC gets Cr (Cr-Ni) and Fe (Fe-Ni), and no
    # source describes Cr-Fe there nor has a standalone phase described like it
    paths = []
    for f in ("CrNi-06Hal.tdb", "FeNi-00Ans-2SL.tdb"):
        lines = [ln for ln in (TDBS / f).read_text().splitlines()
                 if "FCC_A1" not in ln.upper() or "ELEMENT" in ln.upper() or "DIS_PART" in ln.upper()]
        (tmp_path / f).write_text("\n".join(lines) + "\n")
        paths.append(str(tmp_path / f))
    plan = plan_merge(paths, {}, "first")
    assert any("A1_FCC" in w and "CR-FE" in w and "ideal" in w for w in plan.warnings), plan.warnings
    assert "WARNINGS" in plan.report()


def test_staged_merge_b2_updates_the_disordered_twin(tmp_path):
    from calphad_tools import tdbstage as ts
    from calphad_tools.staged_merge import staged_merge
    r = staged_merge(str(TDBS / "CrFe-82Her.tdb"), str(TDBS / "CrNi-06Hal.tdb"), str(tmp_path), policy="ask",
                     plot=False)
    b2 = ts.StageView(parse_tdb(r["versions"]["B2"].path), "B2")
    a = ts.StageView(parse_tdb(str(TDBS / "CrFe-82Her.tdb")), "A")
    assert ts.compare_segs(b2.rows["G(A1_FCC,CR;0)"].segs, a.rows["G(FCC_A1,CR;0)"].segs, 1e-9, 1e-9)[0]
    assert any("A1_FCC" in x and "described like FCC_A1" in x for x in r["versions"]["B2"].log)


# ---------------------------------------------------------------------------------------------------- B5
def test_reject_phase_parsed_and_honoured_when_phases_are_chosen(ws):
    tb, d, _ = ws
    from calphad_tools.calc import get_db
    from calphad_tools.diagrams import default_rejected_phases, rejected_phases
    from calphad_tools.mapping_tools import _select_phases
    assert default_rejected_phases(" DEFAULT-COM REJECT_PHASE L12_FCC B2_BCC\n   A1_FCC !\n$ DEF_COM REJ_PH X !\n"
                                   " DEF_COM RES_PH B2_BCC !") == ["L12_FCC", "A1_FCC"]
    db = get_db(str(d / "CrNi-06Hal.tdb"))
    assert rejected_phases(db) == ["L12_FCC", "B2_BCC", "A1_FCC", "A2_BCC"]
    ph = _select_phases(db, ["CR", "NI"])
    assert "L12_FCC" not in ph and "FCC_A1" in ph and set(ph.rejected) == {"L12_FCC", "B2_BCC"}
    assert "L12_FCC" in _select_phases(db, ["CR", "NI"], phases=["FCC_A1", "L12_FCC"])    # explicit: allowed
    text, _, err = call(tb, "calculate_equilibrium", tdb="CrNi-06Hal.tdb", elements=["CR", "NI"],
                        conditions={"T": 1000, "X(CR)": 0.3})
    assert not err and "left out B2_BCC, L12_FCC" in text and "REJECT_PHASE" in text, text
    text, _, err = call(tb, "calculate_equilibrium", tdb="CrNi-06Hal.tdb", elements=["CR", "NI"],
                        conditions={"T": 1000, "X(CR)": 0.3}, phases=["FCC_A1", "L12_FCC", "BCC_A2"])
    assert not err and "left out" not in text


def test_disordered_state_not_named_after_a_differently_described_phase(ws):
    _, d, _ = ws
    from calphad_tools.calc import get_db
    from calphad_tools.phase_regions import ordered_info
    comps = ["CR", "NI", "VA"]
    db = get_db(str(d / "CrNi-06Hal.tdb"))          # A1_FCC described exactly like FCC_A1: named FCC_A1
    assert ordered_info(db, comps, ["FCC_A1", "L12_FCC"])["L12_FCC"][0] == "FCC_A1"
    # A1_FCC differs from FCC_A1 (the merged files of the QA report): with FCC_A1 calculated too, L12_FCC's
    # disordered state keeps its own model's name; without FCC_A1 it is reported as FCC_A1, as before
    text = (TDBS / "CrNi-06Hal.tdb").read_text().replace(
        "G(A1_FCC,CR:VA),,                 +GHSERCR+7284+0.163*T", "G(A1_FCC,CR:VA),, +GHSERCR+10460+0.628*T")
    (d / "CrNi_diff.tdb").write_text(text)
    db = get_db(str(d / "CrNi_diff.tdb"))
    assert ordered_info(db, comps, ["FCC_A1", "L12_FCC"])["L12_FCC"][0] == "A1_FCC"
    assert ordered_info(db, comps, ["L12_FCC", "LIQUID"])["L12_FCC"][0] == "FCC_A1"


# ---------------------------------------------------------------------------------------------------- B6
def test_ternary_shaded_with_l12_does_not_crash(ws):
    tb, d, _ = ws
    text, _, err = call(tb, "map_phase_diagram", tdb="out/m.tdb", elements=["FE", "NI", "CR"], temperature=1100,
                        temperature_unit="C", composition_step=0.05,
                        phases=["LIQUID", "BCC_A2", "FCC_A1", "SIGMA_D8B", "L12_FCC"])
    assert not err, text
    assert "ternary Fe-Ni-Cr" in text


# ---------------------------------------------------------------------------------------------------- B4
def test_staged_merge_reports_boundary_shifts(tmp_path):
    from calphad_tools.staged_merge import staged_merge, summary_text
    r = staged_merge(str(TDBS / "CrFe-82Her.tdb"), str(TDBS / "CrNi-06Hal.tdb"), str(tmp_path), policy="ask",
                     plot=True, tmin_c=500, tmax_c=1900, composition_step=0.04, temperature_step=20,
                     ternary_temperatures_c=[], n_workers=2)
    st = next(s for s in r["steps"] if s.new == "B2")
    assert st.boundary_moved() and st.boundary_moved()[0][0] == "Cr-Ni"
    assert "BOUNDARIES MOVED: Cr-Ni" in summary_text(r)


# ---------------------------------------------------------------------------------------------------- B12/B13
def test_rewrites_keep_reject_phase_and_header(ws):
    tb, d, _ = ws
    for tool, args in (("convert_database", {"source": "out/m.tdb", "output_tdb": "m_oc.tdb",
                                             "dialect": "opencalphad"}),
                       ("write_database", {"tdb": "out/m.tdb", "output_tdb": "m_w.tdb"})):
        text, _, err = call(tb, tool, **args)
        assert not err and "kept the source's DEFAULT_COMMAND REJECT_PHASE" in text, text
        out = (d / "out" / args["output_tdb"]).read_text()
        assert "DEFAULT_COMMAND REJECT_PHASE L12_FCC B2_BCC A1_FCC A2_BCC !" in out
        assert "$ Decisions:" in out and "Generated by the TDB writer" in out
        from pycalphad import Database
        assert "L12_FCC" in Database(str(d / "out" / args["output_tdb"])).phases


def test_write_database_excluding_ordered_phases_drops_rejected_disordered_parts(ws):
    tb, d, _ = ws
    text, _, err = call(tb, "write_database", tdb="out/m.tdb", output_tdb="m_x.tdb",
                        exclude_phases=["L12_FCC", "B2_BCC"])
    assert not err, text
    assert "A1_FCC (disordered part of L12_FCC" in text and "A2_BCC (disordered part of B2_BCC" in text
    out = parse_tdb(str(d / "out" / "m_x.tdb"))
    assert not {"A1_FCC", "A2_BCC", "L12_FCC", "B2_BCC"} & set(out.phases) and "FCC_A1" in out.phases


def test_write_database_keeps_a_disordered_part_that_is_a_real_phase(tmp_path):
    # AlCoCrNi_Liu2016: FCC_A1 is the disordered part of L12_FCC and the fcc phase itself (not rejected)
    from calphad_tools.mapping_tools import subset_database
    from calphad_tools.calc import get_db
    new, info = subset_database(get_db(str(TDBS / "AlCoCrNi_Liu2016.tdb")), ["AL", "NI"], None, ["L12_FCC"])
    assert "FCC_A1" in new.phases and "L12_FCC" not in new.phases
    assert any("FCC_A1 (the disordered part of L12_FCC) is written as a phase of its own" in w
               for w in info["warnings"])


# ---------------------------------------------------------------------------------------------------- B7
def test_no_unary_of_an_element_in_a_phase_without_it(ws):
    tb, d, _ = ws
    from calphad_tools.calc import get_db
    from calphad_tools.diagrams import phases_for
    assert "B2_BCC" not in phases_for(get_db(str(d / "out" / "m.tdb")), ["FE"])
    text, _, err = call(tb, "check_tdb", tdb="out/m.tdb")
    assert not err and "eval_failed" not in text, text


# ---------------------------------------------------------------------------------------------------- B9
def test_edit_parameters_reference_diff_header_and_reversed_order(ws):
    tb, d, _ = ws
    text, _, err = call(tb, "edit_parameters", tdb="CrFe-82Her.tdb", output_tdb="e.tdb", compare=False,
                        edits=[{"target": "L(FCC_A1,CR,FE:VA;0)", "op": "add", "value": "3176+0.465*T",
                                "reference": "QA: refit"},
                               {"target": "TC(BCC_A2,FE,CR:VA;1)", "op": "set", "value": -600}])
    assert not err, text
    assert "+++ e.tdb (modified)" in text
    assert "N QA_refit !" in (d / "out" / "e.tdb").read_text()
    line = next(ln for ln in text.splitlines() if "TC(BCC_A2,FE,CR:VA;1):" in ln)
    assert "as written (TC(BCC_A2,CR,FE:VA;1)" in line and "-670  ->  +600" in line and "+1270" in line, line


# ---------------------------------------------------------------------------------------------------- section 3
def test_compatibility_names_a_non_ser_database(ws):
    tb, _, _ = ws
    text, _, err = call(tb, "evaluate_compatibility", base_tdb="CrFe-82Her.tdb", add_tdb="Cr-Fe_her.tdb")
    assert not err, text
    assert "B (GBCCCR) is not SER-referenced" in text and "re-reference B first" in text
    assert "B is not SER-referenced (Cr, Fe)" in text.split("Overall:")[1]


def test_resolve_symbol_lists_source_tdbs_first(tmp_path):
    from calphad_tools.tdb_query import database_paths, default_search_paths
    (tmp_path / "tdbs").mkdir()
    (tmp_path / "calphad_outputs").mkdir()
    shutil.copy(TDBS / "Cr-Fe_her.tdb", tmp_path / "tdbs")
    shutil.copy(TDBS / "Cr-Fe_her.tdb", tmp_path / "calphad_outputs" / "copy.tdb")
    files = database_paths(default_search_paths(tmp_path), tmp_path)
    assert Path(files[0]).parent.name == "tdbs"
