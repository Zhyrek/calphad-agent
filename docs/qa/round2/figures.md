# QA round 2 report: calphad MCP server, figures / images / digitizing

Scope: I re-checked all 14 bugs (B1–B14) and every friction and missing-feature item in PREVIOUS_REPORT.md, then explored further. That took about 60 MCP calls plus my own Python cross-checks (pycalphad venv, PIL, python-pptx). All outputs are in `calphad_outputs/`.

## 1. Summary

Most first-round findings are fixed, and fixed well:
- `view_image` on a missing file now gives a proper error with "did you mean".
- Tick detection on the tutorial figure is correct.
- `digitize_curve` with `direction: "y"` keeps only the branch with `start_at` and writes points in path order.
- `digitize_fix` now warns instead of stacking duplicates, and refuses to add a point on top of an existing one.
- The metastable HCP+LIQUID line is gone in both K and °C runs.
- `make_plot` gives a clear error when panels don't fit the layout.
- `style` with `new_label` renames instead of adding a legend entry, and `grid: false` works.
- Out-of-range PDF pages give a clean error.
- Unknown op keys are named in the error.
- `describe_figure` lists label ids.
- `show_code` returns a file path instead of dumping the code.
- `map_phase_diagram` reports congruent melting points.
- Only one image comes back per digitize call.
- PPTX and GIF previews are new and useful.

Digitizing markers is still excellent: median 0.26–0.5 px and max 2.7 px against the source ESPEI datasets. `digitized_to_zpf` agrees with the source coexisting phases on 201 of 208 points (97%), and all 7 mismatches sit at eutectics and are flagged.

New bugs:
- **N1 (high):** `edit_figure` with `set xlim/ylim` on a labelled diagram leaves every phase label outside the axes. The labels are not clipped, and the PNG grows to a broken 1700×1600 px canvas.
- **N2 (high):** `secondary_yaxis` with `convert: {"linear": {...}}` (a natural reading of the help text) silently draws an identity axis. "T (K)" ticks then show °C values.
- **Several medium/low issues:** wrong "unknown key text" warning, inset drops errorbar bars, `digitize_curve` stops at false corners and silently drops `x_values`, default `digitize_points` misses markers that touch lines, and `identify_structure` claims a disagreement that isn't there.

## 2. Re-verification table

| Previous item | Status | Evidence |
|---|---|---|
| B1 `view_image` missing file is silent | **FIXED** | `view_image("cumg_zpf_point.png")` → `FileNotFoundError ... Did you mean one of: cumg_zpf_points.png? Ask the user`. |
| B2 `digitize_setup` takes phase lines for ticks | **FIXED** | Tutorial image: `x0..x5 at px [143.5, 351.5, 560.5, 768.5, 976.5, 1185.5]`, which are the real 0.2 ticks. No spurious legend boxes. Marker estimate 3.2 px is now labelled "UNCERTAIN" and the tool suggests per-series measurement. |
| B3 `digitize_curve` direction y: sorted by x, filled wedge | **FIXED** | Same call: 155 points in path order, x 0.0024→0.078 and T 509→947. It "stopped at sharp corner (0.078, 947.2) … kept only the branch containing start_at". Against the TDB: median 0.3 px, max 8.5 px. Overlay is a clean line. |
| B4 `digitize_curve` jumps onto markers, silent bridges | **PARTLY FIXED** | Gap bridging is now reported (`WARNING: … bridged … x 0.8632..0.9304`). A new "48% of the trace runs through markers" warning appears in some calls. Against Cu-Mg-generated.tdb: median 0.8 px, p90 12 px, max 20 px (was 7 / 17 / 98). Still wrong: about 10% of points ride on marker clusters at x 0.04–0.10, 0.53 and 0.79–0.84, and these are reported as "sharp corners" instead of contamination. The trace starts at x = 0.04, so the 0–0.04 part of the liquidus (1357→1300 K) is missing without a note. See also N5. |
| B5 `digitize_fix counts` stacks duplicates | **FIXED** | `counts {"0":3}` → three points 4.1 px apart. Warning: "the blob is hardly larger than one marker - could not resolve 3 markers; … positions are a guess". Minor: the points are spread along the blob's long axis, so T drifts 1175→1178 K for markers that share one T, and the guessed points keep score 0.9. |
| B6 `digitize_fix add` snaps onto an existing marker | **FIXED** | `add [[0.058, 975]]` → "NOT added … snapped onto the marker already detected as #17 (2.5 px away) - a duplicate". Small issue: it still says "renumbered", and it re-sends the stale enlarged image from the previous fix. |
| B7 metastable HCP+LIQUID to 1372 K | **FIXED** | Rerun with 573.15–1373.15 K reports "HCP_A3+LIQUID trace ran past its end node - 48 metastable tie-line(s) trimmed" and HCP_A3+LIQUID 778.6–923.0 K. The boundaries CSV now has MU between −241 kJ and −21 kJ, with no ~−1e17 rows. The °C run (300–1100) is also clean. |
| B8 `make_plot` mixed auto/explicit placement stacks panels | **FIXED** | "3 panels do not fit the 1x2 layout: 2 panel(s) without row/col but only 1 free cell(s) [(0, 1)]. Enlarge layout or merge panels." |
| B9 `style new_label` duplicates legend entry | **FIXED** | `cumg_color_restyled.png`: the legend shows "Cu₂Mg (C15)" and "CuMg₂" in place, with no duplicates. |
| B10 `set grid:false` ignored | **FIXED** | No grid in `cumg_color_restyled.png`. The remaining grey horizontals are tie-lines. |
| B11 `view_pdf_page` out of range: raw traceback | **FIXED** | "page 9 is out of range: cumg_figures.pdf has 4 pages (pages are numbered 1..4)". |
| B12 unknown op keys: cryptic TypeError | **FIXED** | `hspan {ymin, ymax}` → "unknown key(s) ymin, ymax; expected y1, y2, color, alpha, label" plus the syntax line. The internal "(error was TypeError …)" line is still appended; harmless. |
| B13 `digitized_to_zpf`: empty phase names, misleading "regions" text, 206/242 flagged | **FIXED** | Phase-name line now lists the mappings. Preview says "no region lines drawn in the figure; TDB assignments". 72 real flags; "138 other point(s) carry informational notes only - not flagged". |
| B14a `image_tools` reports "mode LA" for RGB JPG | **FIXED** | "jpg, … mode RGB". Verified with PIL: RGB, all channels equal. |
| B14b `edit_figure` op count off by one | **FIXED** | "applied 8 operation(s)" for 8 ops, and 1 for 1. |
| B14c `rerun_call` summary prints raw TeX | **STILL BROKEN** | `phase_labels {"LAVES_C15":"Cu$_2$Mg"}` → summary shows "L+Cu$_2$Mg", "omitted 1 …: L+CuMg$_2$", and also in `describe_figure` labels. Default labels use Unicode (CuMg₂), so this happens only for user TeX. |
| F: image volume (2–3 images per digitize call) | **FIXED** | Each digitize call attaches 1 image and lists the others "(only the first is attached; view_image another one if you need to see it)". `map_phase_diagram` attaches none (path only). Small regression: `digitize_fix` with nothing changed still re-attaches the old enlarged view. |
| F: `show_code` dumps 256k chars | **FIXED** | Returns the path and the step list. The script is 5066 lines; I ran it standalone and it reproduced `cumg_C_styled.png` exactly. |
| F: `describe_figure` doesn't list text labels | **FIXED** | `labels: ["phase_label:FCC_A1: FCC", …, "invariant_label:732C: 732 °C", …]`. |
| F: calibration formats differ; `edit_figure` can't reuse the digitize frame | **FIXED** | `edit_figure(calibration={x:{ticks}, y:{ticks}})` on the tutorial PNG → "calibration from the detected frame px [143.5, 58.5, 1185.5, 795.5]". The 948 K hline and eutectic star sit exactly on the figure. Cosmetic: it prints "x -1.11e-16..1". |
| F: guide mixed message on `composition_points` | **N/A (not re-tested)** | Not re-tested on a foreign image. On tool diagrams `composition_points` worked ("3 point(s) placed by composition"). |
| F: tracebacks appended to every error | **FIXED** | No error this round leaked a traceback or a /Volumes path. |
| F: `compose_images` short `titles` silently applied | **FIXED** | "titles has 2 entries for 3 images: give one per image … ("" for none), or suptitle". |
| F: `compose_images` "top-left" label overprints tick label | **STILL BROKEN** | `cumg_composite.png`: "A" covers the "1100" top y tick of panel A, and "C" covers the inner "(a)" panel label of the `make_plot` figure. |
| F: `compose_images` panels scaled to equal height, mismatched fonts | **STILL BROKEN (minor)** | Panel C font sizes still differ visibly from A and B. A 3-image auto layout gives 2×2 with a large empty cell and a big vertical gap. |
| F: `plot_ops_help` lists ops inside the transform steps | **STILL BROKEN** | `plot_ops_help(["transform","fit","line","panel_labels"])`: after "Steps:", the ops `fit`, `line` and `panel_labels` follow as "- …" bullets in the same list, with no "Operations:" heading. |
| F: `plot_diagram_with_data` has no phase legend | **FIXED** | `dig_vs_mcmc.png` legend: "FCC_A1 (data colour)", "HCP_A3 …", "LAVES_C15 …", "LIQUID …". |
| F: `fit` with `annotate`: box over curve, over-precision, data invisible, no legend | **STILL BROKEN** | `cumg_panels.png` (b): the box still covers the upper curve, "± 0.01279" and "± 0.005446" are still over-precise, the 41 data points can't be seen, and there is no legend. |
| F: `map_phase_diagram` "L+HCP-" stray dash | **PARTLY FIXED** | Gone for Cu-Mg-mcmc. With Cu-Mg-generated.tdb (`cumg_tdb_sweep` frame 1) the label is placed flush against the right frame and an inward minor tick reads as "L+HCP-". |
| F: rotated stoichiometric labels crowd the x-axis label | **STILL BROKEN** | All shaded diagrams: the rotated "CuMg₂" (or "Cu₂Mg") overlaps or touches the "Mole fraction Mg" axis label (`cumg_mcmc_C.png`, `dig_vs_mcmc.png`). |
| F: "C15" standalone vs region names; `phase_labels` global | **N/A / OK** | `phase_labels` renames both the standalone label and the region labels consistently (e.g. "FCC+Cu₂Mg"). |
| F: color style CUMG2/C15 hard to tell apart; HCP invisible | **PARTLY FIXED** | Default palette now uses distinct colours. HCP_A3 (x = 1) is still drawn only on the frame. |
| F: shape classification not explained | **FIXED** | `digitize_points` lists "appearance groups" and "markers per shape in this colour", and the description mentions `group` / `template_index`. |
| F: uneven tick numbering not flagged | **N/A** | Ticks are now detected correctly, so the case did not come up. |
| M: compare digitized vs dataset/TDB | **STILL MISSING (partly)** | The `tdb` cross-check in `digitized_to_zpf` flags "far from calculated boundary (~35 K)". There is still no pixel-residual report against a reference dataset; I used my own script again. |
| M: no PPTX preview | **FIXED** | `view_image(deck.pptx)` gives a contact sheet. Small issues: slide 3 shows only the first of two bullets, and the en-dash and bullet glyphs render as tofu boxes. The real deck is correct (checked with python-pptx). |
| M: no GIF frame inspection | **FIXED** | `animate` returns a frame strip ("preview … shows frame(s) 1, 2"). |
| M: `edit_figure` can't reuse the `digitize_setup` calibration | **FIXED** | See above. |
| M: CuMg₂ has no C_b in `identify_structure` | **STILL MISSING** | "CuMg2: no suffix …" in both formula and TDB mode. |
| M: congruent melting not reported | **FIXED** | "congruent melting of LAVES_C15 at 1073.73 K … X(MG)=0.3307"; also CUMG2 at 840.95 K. |

## 3. New bugs (incl. regressions)

**N1. `edit_figure` `set xlim/ylim` on a labelled phase diagram strands every label outside the axes (HIGH, reproducible).**
- Call: `edit_figure(image="calphad_outputs/cumg_mcmc.png", operations=[{"op":"set","xlim":[0.5,1.0],"ylim":[700,950]}], output="cumg_zoom.png")`.
- Observed (`cumg_zoom.png`):
  - All region and invariant labels ("L+FCC", "1005 K", "FCC", "FCC+C15", "C15+CuMg₂", "HCP+CuMg₂", …) stay at their old data positions, now far outside the frame and not clipped.
  - The tight bbox grows the PNG to about 1700×1600 px, with the small plot in the middle and labels scattered around it.
  - No warning.
- A milder form: `ylim` 300→400 °C in `cumg_C_styled.png` leaves "HCP+CuMg₂" sitting on the bottom frame.
- Expected: re-place the labels automatically, or at least clip them and suggest `label_phase_regions`. Appending `{"op":"label_phase_regions"}` gives a perfect result (`cumg_zoom2.png`), as does `map_phase_diagram(xlim, ylim)`, so the machinery exists.

**N2. `secondary_yaxis` with nested `convert: {"linear": {"scale":1, "offset":273.15}}` silently gives an identity axis (HIGH, reproducible).**
- Help text: `convert: linear {scale, offset} | reciprocal {k: 1000} | …`. Reading it as `{"linear": {...}}` is natural.
- Observed (`cumg_C_styled.png`): the right axis is labelled "T (K)" but shows 400…1100, the same numbers as the °C axis. The reply says "secondary y-axis added (linear)". The PDF, the deck and the standalone notebook all carry the wrong axis.
- The flat form `{"convert":"linear","scale":1,"offset":273.15}` works (`cumg_C_secK.png`: 573…1373).
- Expected: accept the nested form, or reject it. Never silently fall back to identity, because this produces scientifically wrong figures.

**N3. `edit_figure` `text` op reports a false "ignored unknown key(s) text" warning on a calibrated foreign image (LOW–MEDIUM, reproducible).**
- Call: `{"op":"text","x":0.27,"y":930,"text":"E1","fontsize":12}` with `calibration` on `tutorial_generated_with_data.png`.
- Reply: "ignored unknown key(s) text - expected x, y, color, fontsize, ha, va, rotation, bbox, true". The "true" in that list is a parsing artefact of `bbox: true` in the help.
- The label *was* drawn, but very small. The overlay legend is also tiny (about 6 pt). `plot_ops_help(["text"])` documents `text` as a valid key.

**N4. `inset` does not copy errorbar bars (LOW–MEDIUM, reproducible).** `make_plot` with `errorbar` and `inset {bounds, xlim:[40,60], ylim:[520,600]}` (`rich.png`): the inset shows the markers and caps but not the vertical error-bar lines.

**N5. `digitize_curve` stops at a false "sharp corner" caused by markers and silently drops `x_values` (MEDIUM, reproducible).**
- Call: `digitize_curve(image="tutorial_generated_with_data.png", color="#d2f300", start_at=[0.95,880], x_values=[0.85,0.88,0.9,0.92,0.95,0.98], stop_at_corners=true)`.
- Observed: "stopped at sharp corner(s) (0.9362, 838.2)". This is a marker cluster on a smooth liquidus, not a corner. Only 2 of the 6 requested x_values come back, with no message about the other 4.
- In the full liquidus trace, marker detours at 0.53 and 0.80 are also reported as "sharp corners where two boundaries meet".

**N6. Default `digitize_points` misses open markers that sit on same-colour lines (MEDIUM, reproducible).**
- Call: `digitize_points(image="tutorial_generated_with_data.png", color="#f4c800", axes=…)`.
- Observed: "2 points (components) … oversized blobs ignored: 2". Both points are spurious and sit on the FCC solvus line near 600 K; all 21 triangles were missed. There is no hint to try `shape` or `mode: "outline"`.
- With `shape:"triangle_down", filled:false, mode:"outline"` it finds 18 points with median 1.2 px error.
- On the clean `cumg_zpf_points.png`, auto mode chose the outline fit by itself.

**N7. `identify_structure` says the databases disagree when they agree (LOW).** CuMg2 → "AFLOW AB2_oF48_70_e_eg, 1 ICSD entry; OQMD … CuMg2 prototype … - the databases' ground states disagree; no clear majority". The CuMg2 prototype *is* oF48 Fddd, so both sources agree. The result is then marked "low" confidence with "no suffix".

**N8. `transform_data` `convert` fails on a digitized x slightly > 1 without naming the row (LOW).**
- `dig_liq.csv` row 187 has x = 1.00215 (a marker clipped at the frame).
- `convert mole_fraction → wt%` fails with "fractions of the listed elements sum above 1 (check the from unit)".
- The message should name the row and value. `digitize_points` could also clip or flag x > 1 for composition axes.

**N9. Smaller issues (LOW):**
- `animate` sweep with a fixed `output_prefix` overwrites the per-frame outputs (`sweepframe.*` ends up holding only the last TDB). Only the PNG frames are kept.
- `view_image` on an `.svg` says "is not an image". It could render the SVG or point at the sibling PNG.
- `image_tools` operations without an `op` key give "unknown op ''". It should say "each operation needs an 'op' key, e.g. {op: 'crop', …}".
- `digitize_fix` enlarged view (`dig_fcc.fixed.png`): the two header text lines are clipped on both sides.
- On a 300-dpi PDF crop, the tick tags (x0, y0 …) in the setup preview are about 4 px tall and nearly unreadable once the image is downscaled for viewing.
- PDF vector page of `cumg_C_styled`: the 506 °C invariant line is drawn thinner than the other boundaries (it looks fine in the PNG).
- `map_phase_diagram` in °C mode still lists region ranges in K ("T 573.1-778.6 K") while invariants are given in both units.

## 4. Friction / UX that remains or is new

- **Overlay index numbers are unreadable in dense clusters.** In `dig_fcc.overlay.png` and `dig_liq.overlay.png`, labels like "1216/9" or "12/7 9" overprint each other. That makes `counts` and `remove` by index hard to use; a zoomed inset of clusters, or a table of index → (x, T), would help.
- **Region-based `digitized_to_zpf` on tie-line-hatched figures.** The tutorial figure splits into "153 regions from the drawn lines" because every green tie-line acts as a boundary. Assignment then mostly fails, and the labels "FCC_A1+LIQUID (inferred)" are printed twice on top of each other. It would help to auto-ignore thin, dense horizontal hatching or suggest `boundary_color`.
- **Composite figures are raster-only.** `compose_images` PDF output has no vector text even when every panel is a tool figure with an editable copy (`images_to_pdf` does produce vector pages). `describe_figure` on the composite exposes only pixel-coordinate image axes, so "editable" means little.
- **`make_plot` with `preset: "journal-single"` writes a 524×383 px PNG (150 dpi).** That is below typical journal raster requirements (300–600 dpi). Either raise the dpi for journal presets or say so in the reply.
- **Fit annotation box** (see table): still over-precise, overlapping the curve, with the data hidden.
- **`compose_images` label placement** (see table): labels still cover tick labels and inner panel labels.
- **Rotated stoichiometric labels** still collide with the x-axis label on every shaded binary.
- **`digitize_fix` with nothing changed** still re-attaches the previous enlarged image and says "renumbered".
- **TeX in summaries** (B14c) when the user passes `phase_labels` with `$…$`.

## 5. Missing functionality still wanted

- A pixel-space residual report: digitized CSV vs a reference ESPEI dataset or TDB boundary (median, p90 and max px, unmatched points). I had to write this myself both rounds; the `tdb` cross-check in `digitized_to_zpf` covers only part of it.
- Automatic label re-placement (or at least clipping) after `set xlim/ylim` in `edit_figure` (N1).
- Vector `compose_images` built from editable sources.
- A Strukturbericht table entry for CuMg₂ (C_b).
- A hint in `digitize_points` when large same-colour blobs are ignored, such as "markers may touch lines of this colour - try shape=… mode=outline" (N6).

## 6. Worked well

- `map_phase_diagram` shaded style: clean labelled diagrams; congruent melting reported; metastable trimming reported; `phase_labels` renames consistently. Native `xlim`/`ylim` zoom re-places labels perfectly.
- `edit_figure` on tool figures: `relabel` by id or text, `move_label`, `composition_points` (placed by composition, balance computed), `annotate` with arrow, `legend`, `style` with `new_label`, `label_phase_regions`, and PDF export.
- `edit_figure` on a foreign PNG reusing the `digitize_setup` frame: overlays land exactly.
- Digitizing `cumg_zpf_points.png`:
  - FCC: median 0.26 px, max 1.1 px.
  - Liquid (188 points, 4 shapes in one colour, auto-classified): median 0.48 px, max 2.7 px.
  - C15: 32 points. HCP points clipped at the frame were found.
  - The same 32 C15 points were extracted from the vector-PDF page (300 dpi, crop).
- `digitized_to_zpf` with `tdb`: 7 ESPEI-valid datasets, 97% coexisting-phase agreement with the source data, informative flags, a clear preview. The `plot_diagram_with_data` round trip now has a phase legend.
- `fit_data` Arrhenius: Ea = 30.49 kJ/mol and A = 2.349, identical to my own `np.polyfit` check.
- `transform_data` convert, bin and where; `inspect_data` with where.
- `images_to_pdf`: vector pages and titles. `read_document` returns the vector text. `view_pdf_page` works.
- `figures_to_pptx`: new deck and `append_to`; notes and bullets are present (checked with python-pptx); images are undistorted.
- `animate`: sweep over two TDBs and frames mode, with the new frame-strip preview.
- `show_code`: the standalone script reproduces the edited figure exactly.
- Error messages are much better across the board: did-you-mean, page ranges, unknown keys, panel layout, titles count, and no traceback leaks.
