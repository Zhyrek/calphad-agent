"""Regression tests for the second QA pass on figures and digitizing (B2-B14 and section 3 of the QA report)."""
import csv
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data" / "espei_cu_mg"
TUTORIAL = DATA / "tutorial_generated_with_data.png"
ZPF_PNG = DATA / "cumg_zpf_points.png"


@pytest.fixture
def tb(tmp_path):
    from calphad_tools.agent.tools import ToolBox, UI
    for f in (TUTORIAL, ZPF_PNG, DATA / "Cu-Mg-mcmc.tdb"):
        shutil.copy(f, tmp_path / f.name)
    return ToolBox(str(tmp_path), "out", UI(), "off")


def call(tb, name, args):
    text, imgs, err = tb.call(name, args)
    assert not err, text
    return text, imgs


def fails(tb, name, args):
    text, _, err = tb.call(name, args)
    assert err, text
    return text


def rows(tb, text):
    path = re.search(r"-> (\S+\.csv)", text).group(1)
    with open(tb.p(path)) as f:
        return list(csv.DictReader(f))


TUT_AXES = {"x": {"range": [0, 1]}, "y": {"ticks": {"0": 1400, "4": 600}}}


# ------------------------------------------------------------------------------------------- B2 tick detection
def test_b2_ticks_not_taken_from_phase_lines(tb):
    text, _ = call(tb, "digitize_setup", {"image": TUTORIAL.name})
    xs = json.loads(re.search(r"x0\.\.x\d+ at px (\[[^\]]*\])", text).group(1))
    # the real ticks at 0, 0.2, ..., 1.0 - not the LAVES_C15 / CUMG2 lines at x = 1/3, 2/3
    assert len(xs) == 6 and np.allclose(np.diff(xs), 208.4, atol=2), xs
    assert "UNEVENLY" not in text
    assert "legend box" not in text                      # tie-line hatching is not a legend box
    assert "UNCERTAIN" in text                           # the ~3 px marker estimate is not presented as fact


def test_b2_uneven_tick_warning():
    from calphad_tools.digitize import uneven_ticks
    ticks = {"x": [{"px": p, "index": i} for i, p in enumerate([144.0, 491.0, 838.0, 1185.0])],
             "y": [{"px": p, "index": i} for i, p in enumerate([100.0, 200.0, 300.0])]}
    assert uneven_ticks(ticks) == ""
    ticks["x"] = [{"px": p, "index": i} for i, p in enumerate([144.0, 352.0, 491.0, 560.0, 768.0])]
    w = uneven_ticks(ticks)
    assert "x ticks are UNEVENLY spaced" in w and "y ticks" not in w


# ------------------------------------------------------------------------------------------- B3/B4 digitize_curve
def test_b3_direction_y_keeps_path_order_and_one_branch(tb):
    text, _ = call(tb, "digitize_curve", {"image": TUTORIAL.name, "axes": TUT_AXES, "color": "#f4c800",
                                          "direction": "y", "start_at": [0.03, 750], "series": "fcc"})
    r = rows(tb, text)
    T = np.array([float(q["y"]) for q in r])
    x = np.array([float(q["x"]) for q in r])
    assert np.all(np.diff(T) > 0) or np.all(np.diff(T) < 0)     # the traced path, not sorted by x
    # only the solvus (start_at is on it): stops at the eutectic corner (~950 K), no solidus up to 1357 K
    assert T.max() < 965 and T.min() < 560, (T.min(), T.max())
    assert "stopped at sharp corner" in text
    assert x.max() < 0.09


def test_b4_liquidus_trace_avoids_markers_and_reports_gaps(tb):
    text, _ = call(tb, "digitize_curve", {"image": TUTORIAL.name, "axes": TUT_AXES, "color": "#d2f300",
                                          "start_at": [0.6, 820], "series": "liq"})
    r = rows(tb, text)
    x = np.array([float(q["x"]) for q in r])
    T = np.array([float(q["y"]) for q in r])
    # QA: a straight bridge from (0.12, 1173) to (0.034, 1142 K) although the liquidus there is ~1330 K
    left = x < 0.06
    assert left.any() and np.all(T[left] > 1260), list(zip(x[left], T[left]))
    # the calculated C15 liquidus maximum (~962 K at x 0.33) is traced on the line, not on the data markers
    # (~1070 K) of the same colour above it
    mid = np.abs(x - 0.33) < 0.02
    assert mid.any() and np.all(np.abs(T[mid] - 962) < 10), T[mid]
    assert "WARNING: the trace was lost and bridged" in text


def test_trace_curve_reports_gap_on_synthetic_line():
    from calphad_tools.digitize import Frame, trace_curve
    rgb = np.ones((300, 400, 3))
    rgb[20, 20:381] = rgb[280, 20:381] = 0
    rgb[20:281, 20] = rgb[20:281, 380] = 0
    xs = np.arange(30, 371)
    ys = np.round(260 - 0.6 * (xs - 30)).astype(int)
    for x_, y_ in zip(xs, ys):
        if not 150 <= x_ < 250:                         # the line is hidden over 100 px
            rgb[y_ - 1:y_ + 1, x_] = (1.0, 0.0, 0.0)
    rgb[187:190, 205:246] = (1.0, 0.0, 0.0)             # a stray same-colour stroke at the height where it was lost
    fr = Frame(left=20, right=380, top=20, bottom=280, thickness=1, boxed=True)
    info = {}
    pts = trace_curve(rgb, fr, "red", start_px=(60, 242), info=info)
    P = np.array(pts)
    assert info["gaps"] and info["gaps"][0][1] - info["gaps"][0][0] > 80, info
    assert not np.any((P[:, 0] > 150) & (P[:, 0] < 248))      # nothing taken from the stray stroke
    assert P[:, 0].max() > 360
    assert np.max(np.abs(P[:, 1] - (260 - 0.6 * (P[:, 0] - 30)))) < 2


# ------------------------------------------------------------------------------------------- B5/B6 digitize_fix
@pytest.fixture
def fcc_csv(tb):
    text, _ = call(tb, "digitize_points", {"image": ZPF_PNG.name, "axes": TUT_AXES, "color": "#f4c800",
                                           "series": "FCC_A1", "output_csv": "dig_fcc.csv"})
    return tb.p("out/dig_fcc.csv")


def _hot(path, tmin=1150):
    with open(path) as f:
        return [(float(r["x_px"]), float(r["y_px"]), r["note"]) for r in csv.DictReader(f) if float(r["y"]) > tmin]


def test_b5_counts_never_stacks_points(tb, fcc_csv):
    before = _hot(fcc_csv)
    assert len(before) == 2                          # the 1175 K blob: two detections already (#0 and #4)
    text, _ = call(tb, "digitize_fix", {"csv": fcc_csv, "counts": {"0": 2}})
    after = _hot(fcc_csv)
    assert sorted(p[:2] for p in after) == sorted(p[:2] for p in before), text     # kept, not stacked
    assert "kept as they are" in text
    text, _ = call(tb, "digitize_fix", {"csv": fcc_csv, "counts": {"0": 3}})
    after = _hot(fcc_csv)
    assert len(after) == 3 and len({(round(x, 1), round(y, 1)) for x, y, _ in after}) == 3, after
    xs = sorted(x for x, _, _ in after)
    assert min(np.diff(xs)) > 2.0                    # spread along the blob, not on one pixel
    assert "long axis" in text


def test_refit_blob_spreads_when_pursuit_fails():
    from calphad_tools.digitize_fix import refit_blob
    yy, xx = np.mgrid[0:40, 0:60]
    blob = ((xx - 27) ** 2 + (yy - 20) ** 2 <= 49) | ((xx - 33) ** 2 + (yy - 20) ** 2 <= 49)
    T = (np.mgrid[-8:9, -8:9] ** 2).sum(axis=0) <= 49
    cen, info = refit_blob(blob, T, 3)
    assert len({(round(x, 1), round(y, 1)) for x, y in cen}) == 3, cen


def test_b6_add_onto_detected_marker_is_not_duplicated(tb, fcc_csv):
    with open(fcc_csv) as f:
        n0 = len(list(csv.DictReader(f)))
    text, _ = call(tb, "digitize_fix", {"csv": fcc_csv, "add": [[0.065, 975]]})
    assert "NOT added" in text and "already detected as #" in text
    with open(fcc_csv) as f:
        assert len(list(csv.DictReader(f))) == n0


# ------------------------------------------------------------------------------------------- B8 make_plot layout
def test_b8_auto_panels_fill_free_cells(tb):
    from calphad_tools.figures import load_figure, main_axes
    line = {"operations": [{"op": "line", "x": [0, 1], "y": [0, 1]}]}
    _, imgs = call(tb, "make_plot", {"layout": [1, 3], "output": "mix.png", "panels": [
        line, line, {"row": 0, "col": 0, "operations": [{"op": "line", "x": [0, 1], "y": [1, 0]}]}]})
    pos = sorted(round(a.get_position().x0, 2) for a in main_axes(load_figure(imgs[0])))
    assert len(pos) == 3 and len(set(pos)) == 3                # three different cells
    msg = fails(tb, "make_plot", {"layout": [1, 2], "output": "bad.png", "panels": [
        line, line, {"row": 0, "col": 0, "operations": [{"op": "panel_labels"}]}]})
    assert "do not fit the 1x2 layout" in msg
    msg = fails(tb, "make_plot", {"layout": [1, 2], "output": "bad.png", "panels": [
        {"row": 0, "col": 1, **line}, {"row": 0, "col": 1, **line}]})
    assert "both use cell row 0, col 1" in msg


# ------------------------------------------------------------------------------------------- B9/B10 restyle, grid
def test_b9_b10_rename_legend_entry_and_grid_off(tb):
    from calphad_tools.figures import load_figure, main_axes
    _, imgs = call(tb, "map_phase_diagram", {"tdb": "Cu-Mg-mcmc.tdb", "elements": ["CU", "MG"], "tmin": 500,
                                             "tmax": 1400, "temperature_unit": "K", "style": "color"})
    _, out = call(tb, "edit_figure", {"image": imgs[0], "output": "restyled.png", "operations": [
        {"op": "style", "match": "LAVES_C15", "color": "crimson", "new_label": "Cu$_2$Mg (C15)"},
        {"op": "set", "grid": True}, {"op": "set", "grid": False}]})
    ax = main_axes(load_figure(out[0]))[0]
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert "Cu$_2$Mg (C15)" in labels and "LAVES_C15" not in labels and len(labels) == len(set(labels))
    assert not any(g.get_visible() for g in ax.get_xgridlines() + ax.get_ygridlines())


# ------------------------------------------------------------------------------------------- B11/B12 errors
def test_b11_pdf_page_out_of_range(tb, tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(tmp_path / "two.pdf") as pdf:
        for _ in range(2):
            fig = plt.figure(figsize=(3, 2))
            pdf.savefig(fig)
            plt.close(fig)
    msg = fails(tb, "view_pdf_page", {"path": "two.pdf", "page": 9})
    assert "two.pdf has 2 pages" in msg and "CalledProcessError" not in msg
    text, imgs = call(tb, "view_pdf_page", {"path": "two.pdf", "page": 2})
    assert Path(imgs[0]).exists()


def test_b12_unknown_op_keys(tb):
    _, imgs = call(tb, "make_plot", {"panels": [{"operations": [{"op": "line", "x": [0, 1], "y": [0, 1]}]}],
                                     "output": "base.png"})
    msg = fails(tb, "edit_figure", {"image": imgs[0], "operations": [{"op": "hspan", "ymin": 0.2, "ymax": 0.4}]})
    assert "unknown key(s) ymin, ymax; expected y1, y2" in msg
    text, _ = call(tb, "edit_figure", {"image": imgs[0], "operations": [
        {"op": "hline", "y": 0.5, "colour": "red"}]})
    assert "ignored unknown key(s) colour" in text


# ------------------------------------------------------------------------------------------- B13 digitized_to_zpf
def test_b13_info_notes_are_not_flags():
    from calphad_tools.digitize_zpf import info_notes_of, warnings_of

    class P:
        flags = ["liquidus branch chosen with the digitized eutectic(s) at x = 0.200 (TDB 0.210)",
                 "far from calculated boundary (0.03 of the axes)"]
    assert warnings_of(P) == ["far from calculated boundary (0.03 of the axes)"]
    assert len(info_notes_of(P)) == 1


def test_b13_no_empty_phase_names_line(tb, tmp_path):
    with open(tmp_path / "pts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", "x", "y"])
        for x, T in ((0.02, 1300), (0.04, 1250), (0.06, 1200)):
            w.writerow(["liq", x, T])
    text, _ = call(tb, "digitized_to_zpf", {"components": ["CU", "MG"], "csv": ["pts.csv"],
                                            "composition_element": "MG", "temperature_unit": "K",
                                            "assignments": {"liq": {"phase": "LIQUID", "coexisting": ["FCC_A1"]}},
                                            "preview": True})
    assert "phase names: ." not in text and "phase names:  " not in text


# ------------------------------------------------------------------------------------------- B14 / compose
def test_b14_image_tools_reports_saved_mode(tb):
    text, _ = call(tb, "image_tools", {"image": ZPF_PNG.name, "output": "gray.jpg", "operations": [
        {"op": "grayscale"}, {"op": "convert", "format": "jpg"}]})
    from PIL import Image
    saved = re.search(r"saved (\S+)", text).group(1)
    assert f"mode {Image.open(tb.p(saved)).mode})" in text and "mode LA" not in text


def test_compose_titles_must_match_images(tb):
    msg = fails(tb, "compose_images", {"images": [ZPF_PNG.name, TUTORIAL.name], "output": "c.png",
                                       "titles": ["only one"]})
    assert "titles has 1 entry for 2 images" in msg


# ------------------------------------------------------------------------------------------- section 3
def test_plot_with_data_tmax_from_data(tb):
    from calphad_tools.figures import load_figure, main_axes
    text, imgs = call(tb, "plot_diagram_with_data", {"elements": ["CU", "MG"], "output_png": "d.png",
                                                     "datasets_dir": str(ROOT / "examples/espei/cu-mg/input-data")})
    ax = main_axes(load_figure(imgs[0]))[0]
    assert 1350 < ax.get_ylim()[1] <= 1600, ax.get_ylim()           # not 2500 K
    assert "from the data" in text


def test_phase_colour_key():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from calphad_tools.espei_plot_tools import _add_phase_key, _consistent_legend
    fig, ax = plt.subplots()
    ax.plot([0], [0], "o", label="Jones (1931)")
    ax.legend()
    _add_phase_key(ax, _consistent_legend(["FCC_A1", "LIQUID"]), {"LIQUID", "FCC_A1"})
    texts = [t.get_text() for t in ax.get_legend().get_texts()]
    assert texts == ["Jones (1931)", "FCC_A1 (data colour)", "LIQUID (data colour)"]
    plt.close(fig)


def test_edit_foreign_png_with_digitize_calibration(tb):
    from PIL import Image
    msg = fails(tb, "edit_figure", {"image": ZPF_PNG.name, "operations": [{"op": "hline", "y": 1000}]})
    assert "not calibrated" in msg and "figure would be" not in msg
    text, imgs = call(tb, "edit_figure", {"image": ZPF_PNG.name, "output": "cal.png", "calibration": TUT_AXES,
                                          "operations": [{"op": "scatter", "x": [0.2], "y": [1000],
                                                          "color": "#0000ff", "s": 60}]})
    assert "calibrated data coordinates" in text and "detected frame" in text
    a = np.asarray(Image.open(imgs[0]).convert("RGB")).astype(int)
    ys, xs = np.where((a[:, :, 2] > 200) & (a[:, :, 0] < 60) & (a[:, :, 1] < 60))
    # x 0.2 -> 110.5 + 0.2 * 1162; T 1000 K -> halfway between the 1400 K (115.5) and 600 K (669.5) ticks
    assert abs(xs.mean() - 343) < 2 and abs(ys.mean() - 392.5) < 2
