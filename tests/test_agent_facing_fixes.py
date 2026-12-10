"""Findings of the MCP QA pass (agents driving the tools through calphad-mcp): input checks that used to give
silently wrong answers, results agents asked for, and output that wasted their context."""
import json
import shutil
from pathlib import Path

import pytest

from calphad_tools.agent.tools import UI, ToolBox

ROOT = Path(__file__).resolve().parent.parent
TDBS = ROOT / "examples" / "tdbs"
CUMG = ROOT / "tests" / "data" / "espei_cu_mg"


@pytest.fixture
def tb(tmp_path):
    for f in ("CrNi-06Hal.tdb", "CrFe-82Her.tdb", "FeNi-00Ans-2SL.tdb"):
        shutil.copy(TDBS / f, tmp_path / f)
    return ToolBox(str(tmp_path), "out", UI(), "off", interactive=False)


def call(tb, name, **args):
    text, images, err = tb.call(name, args)
    return text, images, err


def eq(tb, **kw):
    return call(tb, "calculate_equilibrium", tdb="CrNi-06Hal.tdb", elements=["CR", "NI"], temperature_unit="K", **kw)


@pytest.mark.parametrize("kw, msg", [
    ({"conditions": {"T": 1000, "X(NI)": 0.5}, "phases": ["FCC", "BCC_A2", "LIQIUD"]}, "did you mean FCC_A1"),
    ({"conditions": {"T": 1000, "X(NI)": 1.2}}, "between 0 and 1"),
    ({"conditions": {"T": [300, 3000, 10], "X(CR)": 0.3}}, "not [start, stop, step]"),
    ({"conditions": {"T": -50, "X(CR)": 0.3}}, "> 0 K"),
    ({"conditions": {"T": 1273, "X(CR)": 0.3, "X(NI)": 0.7}}, "one is the balance"),
    ({"conditions": {"T": 1273}}, "composition conditions"),
])
def test_calculate_equilibrium_refuses_bad_input(tb, kw, msg):
    text, _, err = eq(tb, **kw)
    assert err and msg in text, text


def test_calculate_equilibrium_potentials_activities_mass_fractions(tb):
    text, _, err = eq(tb, conditions={"T": {"start": 1000, "stop": 1400, "step": 200}, "X(CR)": 0.3}, activities=True)
    assert not err, text
    assert text.count("MU(CR)=") == 3 and "a(NI)=" in text
    assert "L12_FCC" not in text.split("\n[1]")[1]          # disordered L12 reported as FCC_A1
    r = json.loads(eq(tb, conditions={"T": 1273, "W(CR)": 0.3}, format="json")[0])
    assert r["notes"][0].startswith("mass fractions converted") and abs(r["points"][0]["conditions"]["X_CR"] - 0.32603) < 1e-4
    a = r["points"][0]["MU_J_per_mol"]
    assert set(a) == {"CR", "NI"}
    text, _, err = call(tb, "calculate_equilibrium", tdb="CrNi-06Hal.tdb", elements=["CR", "NI", "FE"],
                        temperature_unit="K", conditions={"T": 1000, "X(CR)": 0.2, "X(FE)": 0.1})
    assert err and "not in this database" in text


def test_merge_decisions_are_checked_and_reuse_is_visible(tb):
    T = ["CrFe-82Her.tdb", "CrNi-06Hal.tdb", "FeNi-00Ans-2SL.tdb"]
    text, _, err = call(tb, "merge_tdbs", tdbs=T, output="m.tdb", decisions={"parameter:G(FCC_A1,CR:VA)": "db2"})
    assert err and "did you mean 'parameter:G(FCC_A1,CR:VA;0)'" in text and "nothing written" in text
    text, _, err = call(tb, "merge_tdbs", tdbs=T, output="m.tdb", decisions={"parameter:G(FCC_A1,CR:VA;0)": "maybe"})
    assert err and "choose one of ['db1', 'db2']" in text
    assert not (Path(tb.out) / "m.tdb").exists()
    text, _, err = call(tb, "merge_tdbs", tdbs=T, output="m.tdb", decisions={"parameter:G(FCC_A1,CR:VA;0)": "db1"})
    assert not err and "re-used" not in text
    text, _, err = call(tb, "merge_tdbs", tdbs=T, output="m.tdb")
    assert "re-used 1 decision(s)" in text and "parameter:G(FCC_A1,CR:VA;0) -> db1" in text
    text, _, err = call(tb, "merge_tdbs", tdbs=T, output="m.tdb", forget_decisions=True)
    assert "re-used" not in text and "parameter:G(FCC_A1,CR:VA;0)" in text      # asked again


def test_fit_report_applies_espei_tags(tmp_path):
    shutil.copytree(ROOT / "examples" / "espei", tmp_path / "espei")
    shutil.copy(CUMG / "Cu-Mg-generated.tdb", tmp_path)
    tb = ToolBox(str(tmp_path), "out", UI(), "off")
    text, _, err = call(tb, "fit_report", tdb="Cu-Mg-generated.tdb", datasets_dir="espei/cu-mg/input-data",
                        diagram=False)
    assert not err, text
    assert text.startswith("tags applied (system.tags of run_")
    worst = text.split("\n 1 ")[1].split("\n")[0]
    assert "SM_MIX" not in worst                                  # was 27.5 sigma without the idmix exclusion
    shutil.move(str(tmp_path / "espei/cu-mg/input-data"), str(tmp_path / "bare"))
    text, _, err = call(tb, "fit_report", tdb="Cu-Mg-generated.tdb", datasets_dir="bare", diagram=False,
                        output_prefix="fit2/x")
    assert text.startswith("WARNING: datasets carry tags with no definition here: dft")


def test_congruent_points_and_line_compound_driving_force(tmp_path):
    shutil.copy(CUMG / "Cu-Mg-mcmc.tdb", tmp_path)
    shutil.copy(TDBS / "CrNi-06Hal.tdb", tmp_path)
    tb = ToolBox(str(tmp_path), "out", UI(), "off")
    text, _, err = call(tb, "map_phase_diagram", tdb="Cu-Mg-mcmc.tdb", elements=["CU", "MG"], tmin=300, tmax=1500)
    cong = [ln for ln in text.splitlines() if "congruent" in ln]
    assert len(cong) == 2 and "LAVES_C15 at 107" in cong[0] and "CUMG2 at 84" in cong[1], cong
    text, _, err = call(tb, "equilibrium_property_plot", tdb="CrNi-06Hal.tdb", elements=["CR", "NI"],
                        conditions={"T": [700, 1100, 100], "X(CR)": 0.33}, quantities=["DF(CRNI2)"],
                        temperature_unit="K")
    assert not err and "DF>=0 (stable / would precipitate) for T in 700" in text, text


def test_view_image_checks_files_and_previews_decks_and_gifs(tmp_path):
    from PIL import Image
    for i, c in enumerate(("red", "green", "blue", "orange", "purple")):
        Image.new("RGB", (300, 200), c).save(tmp_path / f"f{i}.png")
    (tmp_path / "notes.md").write_text("# not an image")
    tb = ToolBox(str(tmp_path), "out", UI(), "off")
    text, imgs, err = call(tb, "view_image", path="f9.png")
    assert err and "Did you mean" in text and not imgs
    assert call(tb, "view_image", path="notes.md")[2]
    call(tb, "figures_to_pptx", slides=[{"title": "A", "images": ["f0.png", "f1.png"]}], output="deck.pptx")
    text, imgs, err = call(tb, "view_image", path="out/deck.pptx")
    assert not err and Image.open(imgs[0]).size[0] > 400
    text, imgs, err = call(tb, "animate", output="a.gif", frames=[f"f{i}.png" for i in range(5)])
    assert not err and "shows frame(s) 1, 2, 4, 5" in text


def test_describe_figure_lists_label_ids(tb):
    call(tb, "map_phase_diagram", tdb="CrNi-06Hal.tdb", elements=["CR", "NI"], tmin=1200, tmax=2200)
    text, _, err = call(tb, "describe_figure", image="@last")
    assert not err and "phase_label:" in text and "invariant_label:" in text
