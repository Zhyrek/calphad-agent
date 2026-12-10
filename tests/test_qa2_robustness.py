"""Robustness findings of the second MCP QA pass: TDB diagnostics on broken / non-TDB files, lint-before-compute
warnings of the calculation tools, and error messages that were raw exceptions or repeated themselves."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from calphad_tools.agent.tools import UI, ToolBox

ROOT = Path(__file__).resolve().parent.parent
TDBS = ROOT / "examples" / "tdbs"

HEAD = """$ deliberately malformed
ELEMENT /-   ELECTRON_GAS              0.0000E+00  0.0000E+00  0.0000E+00!
ELEMENT VA   VACUUM                    0.0000E+00  0.0000E+00  0.0000E+00!
ELEMENT CU   FCC_A1                    6.3546E+01  5.0041E+03  3.3150E+01!
ELEMENT MG   HCP_A3                    2.4305E+01  4.9980E+03  3.2671E+01!
FUNCTION GHSERCU 298.15 -7770.458+130.485235*T-24.112392*T*LN(T); 3200 N !
PHASE LIQUID % 1 1.0 !
CONSTITUENT LIQUID :CU,MG: !
PHASE FCC_A1 % 2 1 1 !
CONSTITUENT FCC_A1 :CU,MG:VA: !
PARAMETER G(LIQUID,CU;0) 298.15 +GHSERCU+12964.7-9.511*T; 3200 N !
PARAMETER G(LIQUID,MG;0) 298.15 +GHSERMGX+8202-8.83*T; 3000 N !
PARAMETER G(FCC_A1,CU:VA;0) 298.15 +GHSERCU; 3200 N !
PARAMETER G(FCC_A1,MG:VA;0) 298.15 +GHSERMG+2600-0.9*T; 3000 N !
"""
BROKEN = HEAD + """PARAMETER G(FCC_A1,CU,MG:VA;0) 298.15 -22059+
PARAMETER L(HCP_A3,CU,MG:VA;0) 298.15 1000; 6000 N !
"""
UNDEFSYM = HEAD + """PARAMETER G(FCC_A1,CU,MG:VA;0) 298.15 -22059; 6000 N !
PARAMETER L(HCP_A3,CU,MG:VA;0) 298.15 1000; 6000 N !
"""


@pytest.fixture
def tb(tmp_path):
    (tmp_path / "tdbs").mkdir()
    shutil.copy(TDBS / "CrNi-06Hal.tdb", tmp_path / "tdbs" / "CrNi-06Hal.tdb")
    (tmp_path / "broken.tdb").write_text(BROKEN)
    (tmp_path / "undefsym.tdb").write_text(UNDEFSYM)
    (tmp_path / "empty.tdb").write_text("")
    (tmp_path / "binary.tdb").write_bytes(b"garbage \x00\x01\x02 not a tdb")
    (tmp_path / "focus.md").write_text("# Robustness\n\nEdge cases and session features. Try: wrong/missing args.\n")
    t = ToolBox(str(tmp_path), "out", UI(), "off", interactive=False)
    return t


def call(tb, name, **args):
    return tb.call(name, args)


# ------------------------------------------------------------------ B3 / B4: TDB diagnostics
def test_check_tdb_reports_unterminated_command(tb):
    text, _, err = call(tb, "check_tdb", tdb="broken.tdb", checks=["syntax", "load"])
    assert not err, text
    assert "[ERROR] syntax/unterminated_command: line 15: PARAMETER G(FCC_A1,CU,MG:VA;0) is not terminated by '!'" \
        in text
    assert "line 16: PARAMETER L(HCP_A3" in text and "swallowed" in text
    assert "undefined function GHSERMG" in text


def test_parse_tdb_unterminated_and_no_false_positives():
    from calphad_tools.tdbparse import parse_tdb, unterminated_commands
    db = parse_tdb(BROKEN, is_text=True)
    assert any("line 15" in w and "not terminated by '!'" in w for w in db.warnings)
    # the swallowed text is not a valid expression: refused at parse time (no crash later in symbols())
    assert len(db.parameters) == 4 and any(w.startswith("could not parse") for w in db.warnings)
    ok = ("FUNCTION GHSERMG 298.15 -8367.34+143.675547*T-26.1849782*T*LN(T)\n"
          "   +4.858E-04*T**2-1.393669E-06*T**3+78950*T**(-1); 923 Y\n"
          "   - 13775.4156328263 + 9.4687256586798E+27*T**(-9); 10000.0 N !\n"
          "LIST_OF_REFERENCES\n NUMBER  SOURCE\n  REF1 'some citation\n   PARAMETER-like text' !\n")
    assert unterminated_commands(ok) == []
    assert "end of file" in unterminated_commands("FUNCTION GX 298.15 1; 6000 N")[0]


@pytest.mark.parametrize("name, why", [("empty.tdb", "the file is empty"), ("binary.tdb", "binary"),
                                       ("focus.md", "no TDB commands")])
def test_tdb_info_refuses_non_tdb_files(tb, name, why):
    text, _, err = call(tb, "tdb_info", tdb=name)
    assert err and "is not a TDB database" in text and why in text
    text, _, err = call(tb, "check_tdb", tdb=name, checks=["syntax"])
    assert err and "is not a TDB database" in text


def test_tdb_info_parse_warnings(tb):
    info = json.loads(call(tb, "tdb_info", tdb="broken.tdb")[0])
    w = " | ".join(info["parse_warnings"])
    assert "not terminated by '!'" in w and "swallowed" in w
    info = json.loads(call(tb, "tdb_info", tdb="undefsym.tdb")[0])
    w = " | ".join(info["parse_warnings"])
    assert "phase HCP_A3, which has no PHASE command, are ignored" in w
    assert "undefined function GHSERMG " in w and "undefined function GHSERMGX " in w


# ------------------------------------------------------------------ B19: case-insensitive match is said
def test_case_insensitive_match_is_reported(tb):
    text, _, err = call(tb, "tdb_info", tdb="crni-06hal.tdb")
    assert not err
    info = json.loads(text)                               # still JSON: the note is a key
    assert "matched case-insensitively: tdbs/CrNi-06Hal.tdb" in info["notes"][0]
    text, _, _ = call(tb, "tdb_info", tdb="CrNi-06Hal.tdb")
    assert "notes" not in json.loads(text)


# ------------------------------------------------------------------ B5: lint before compute
def test_calculation_warns_about_undefined_functions(tb):
    text, _, err = call(tb, "calculate_equilibrium", tdb="undefsym.tdb", elements=["CU", "MG"],
                        conditions={"T": 1000, "X(MG)": 0.3})
    assert not err, text
    assert text.startswith("WARNING: undefsym.tdb references undefined function(s) GHSERMG")
    assert "GHSERMGX" in text and "evaluates an undefined function as 0" in text
    # pure Cu does not use the Mg functions: no warning
    text, _, err = call(tb, "calculate_equilibrium", tdb="undefsym.tdb", elements=["CU"], conditions={"T": 1000})
    assert not err and "WARNING" not in text


def test_calculation_warns_about_temperature_range(tb):
    kw = dict(tdb="tdbs/CrNi-06Hal.tdb", elements=["CR", "NI"])
    text, _, err = call(tb, "calculate_equilibrium", conditions={"T": [10, 300], "X(CR)": 0.3}, **kw)
    assert not err and "WARNING: T = 10 K is below 298.15 K" in text
    text, _, err = call(tb, "calculate_equilibrium", conditions={"T": 1000, "X(CR)": 0.3}, temperature_unit="C",
                        **kw)
    assert not err and "WARNING" not in text
    text, _, err = call(tb, "calculate_equilibrium", conditions={"T": 6500, "X(CR)": 0.3}, format="json", **kw)
    r = json.loads(text)                                  # JSON output stays JSON
    assert any("T = 6500 K is above 6000 K" in n for n in r["notes"])


def test_lint_is_cached_and_never_raises(tmp_path):
    from calphad_tools import tdb_lint
    p = tmp_path / "u.tdb"
    p.write_text(UNDEFSYM)
    a = tdb_lint.analyse(str(p))
    assert tdb_lint.analyse(str(p)) is a
    assert tdb_lint.note_for_call([str(tmp_path / "missing.tdb")], {"elements": ["CU"]}) == []
    assert tdb_lint.call_temperatures({"conditions": {"T": {"start": 0, "stop": 100}}, "tmax": 50}, "C") == \
        [273.15, 373.15, 323.15]
    assert tdb_lint.call_temperatures({"conditions": {"T": [1000, 1500, 100]}}, "K") == [1000.0, 1500.0]


# ------------------------------------------------------------------ 7: error text printed once
def test_error_message_not_repeated_by_traceback(tb):
    assert tb.tracebacks
    text, _, err = call(tb, "equilibrium_property_plot", tdb="tdbs/CrNi-06Hal.tdb", elements=["CR", "NI"],
                        conditions={"T": {"start": 1000, "stop": 1500, "step": 100}, "X(CR)": 0.3},
                        quantities=["FOO(X)"])
    assert err and text.count("Quantity syntax") == 1 and "Traceback" in text
    call(tb, "query_tdb", tdb="tdbs/CrNi-06Hal.tdb", phases=["CRNI2"])
    text, _, err = call(tb, "rerun_call", call="last", changes={"bogus": 1})
    assert err and text.count("## query_tdb") == 1 and "Traceback" in text


# ------------------------------------------------------------------ B22-B25: argument errors
def test_convert_composition_unknown_element(tb):
    text, _, err = call(tb, "convert_composition", composition={"XX": 10}, balance="NI", from_unit="wt%")
    assert err and "unknown element(s) ['XX']" in text
    text, _, err = call(tb, "convert_composition", composition={"XX": 10}, balance="NI", from_unit="wt%",
                        tdb="tdbs/CrNi-06Hal.tdb")
    assert err and "unknown element(s) ['XX']" in text and "'CR', 'NI'" in text


def test_parse_steps():
    from calphad_tools.provenance import parse_steps
    assert parse_steps("5-3,9", None, 10) == [3, 4, 5, 9]
    assert parse_steps("#2, 7-", None, 9) == [2, 7, 8, 9]
    with pytest.raises(ValueError, match="'3-7,9'"):
        parse_steps("5-3,abc", None, 10)


def test_read_document_range_checks(tb):
    text, _, err = call(tb, "read_document", path="focus.md", start=99999999, length=-5)
    assert err and "must be >= 0" in text
    text, _, err = call(tb, "read_document", path="focus.md", start=99999999)
    assert err and "past the end" in text
    text, _, err = call(tb, "read_document", path="focus.md", start=2, length=10)
    assert not err and "Robustness" in text


def test_query_tdb_phase_and_endmember_arguments(tb):
    text, _, err = call(tb, "query_tdb", tdb="tdbs/CrNi-06Hal.tdb", mode="phase", phases=["SIGMA", "crni2"])
    assert not err and "NOTE: no phase SIGMA in CrNi-06Hal.tdb" in text and "CRNI2 (CR)1(NI)2" in text
    text, _, err = call(tb, "query_tdb", tdb="tdbs/CrNi-06Hal.tdb", mode="missing_endmembers")
    assert err and "needs `phases`" in text and "CRNI2" in text
    for add in ({"CRNI2": {"0": ["NI"]}}, {"0": ["NI"]}):
        text, _, err = call(tb, "query_tdb", tdb="tdbs/CrNi-06Hal.tdb", mode="missing_endmembers", phases=["CRNI2"],
                            add_constituents=add)
        assert not err and "missing G(CRNI2,NI:NI;0)" in text
    text, _, err = call(tb, "query_tdb", tdb="tdbs/CrNi-06Hal.tdb", mode="missing_endmembers", phases=["CRNI2"],
                        add_constituents={"SIGMA": {"0": ["NI"]}})
    assert err and "not in phases" in text


# ------------------------------------------------------------------ 8: parameter_sensitivity noise / elements
def test_sensitivity_noise_is_zero():
    from calphad_tools.param_tools import FreeParam, jacobian_degeneracy, summary_lines
    fps = [FreeParam(f"P{i}", f"P{i}", "const", f"VV000{i}", 1000.0, 1000.0, True) for i in range(4)]
    rng = np.random.default_rng(1)
    D = {"NP(FCC_A1)": rng.normal(size=4) * 1e-17, "X(FCC_A1,CR)": rng.normal(size=4) * 1e-16}
    base = {"NP(FCC_A1)": 1.0, "X(FCC_A1,CR)": 0.2}
    assert jacobian_degeneracy(D, fps, base=base) == []
    lines = "\n".join(summary_lines(D, base, fps))
    assert lines.count("not changed by any parameter") == 2 and "single-phase point" in lines
    # a real degeneracy of three parameters: one line
    D = {"q1": np.array([1.0, 2.0, -3.0, 0.5]), "q2": np.array([2.0, 4.0, -6.0, -1.0])}
    w = jacobian_degeneracy(D, fps, base={"q1": 1.0, "q2": 1.0})
    assert len(w) == 1 and "P0, P1, P2" in w[0]


def test_sensitivity_infers_elements(tb):
    text, _, err = call(tb, "parameter_sensitivity", tdb="tdbs/CrNi-06Hal.tdb", conditions={"T": 1300, "X(CR)": 0.2},
                        properties=["NP(FCC_A1)", "X(FCC_A1,CR)"], phase="FCC_A1",
                        parameters=["L(FCC_A1,CR,NI:VA;0)", "L(FCC_A1,CR,NI:VA;1)"])
    assert not err, text
    assert "elements not given: using ['CR', 'NI']" in text
    assert "cannot be separated" not in text and "not changed by any parameter" in text
