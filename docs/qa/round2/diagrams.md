# QA report, round 2: calphad MCP server, phase diagrams and equilibrium calculations

Session `20261210-022854-c64e80`: 64 server tool calls plus my own pycalphad cross-checks (t1–t4.py) and six standalone `show_code` scripts that I re-ran and compared with the tool's output.

## 1. Summary

Most first-round bugs are fixed:

- **Input checks.** `calculate_equilibrium` now refuses unknown phases, fractions above 1, sums above 1 and T ≤ 0 K. It accepts W(EL) and returns MU and activities, which match my pycalphad to every printed digit (Cr-Ni, and 4-component Al-Co-Cr-Ni with wt% input).
- **Ternary rotation (B1).** It no longer crashes, and all orientations now give the same tie-triangles.
- **New warnings.** `step_map` detects its own lost γ′ composition set and gives the correct equilibrium solvus (1039 °C). `equilibrium_property_plot` warns about latent heat between grid points, and T0 no longer returns the spurious root. Scheil now finds the start temperature itself.
- **Smaller fixes.** `rerun_call @call:N`, the isopleth title, the CrNi₂ label and infeasible grid points are fixed. `show_code` returns only a path and its scripts reproduce the outputs: CSV differences are at most 1e-3, against values of order 1e4 J/mol.

Remaining problems:

- **Al-Cr-Ni 1000 °C isotherm.** It is still incomplete in every orientation. The A2/B2 boundary and the A2+B2+L1₂ tie-triangle are missing, and a large two-phase area is drawn white. The tool now says "NOT repaired", but the figure is still wrong.
- **Isopleth spurious line (B13).** The line is still drawn, and the check no longer reports it.
- **New high-severity bug.** `scheil_solidification` silently accepts `{"CR": 20}` and solidifies pure Cr. A composition summing to more than 1 gives a misleading "give start_temperature" error.
- **New noise.** The new `step_map` "phase fraction jumps" notes appear on perfectly normal binary melting.
- **Inconsistencies across tools.** Phase colours and phase naming still differ from tool to tool.

## 2. Re-verification of round-1 items

| # | Item | Status | Evidence (round 2) |
|---|---|---|---|
| B1 | Rotated-corner AlCrNi isotherm crashes with ZeroDivisionError | **FIXED** (crash) | corners {NI,AL,CR} and {NI,CR,AL} now run (calls #1, #3). The diagram is still incomplete, but no longer depends on orientation: see B2 and N1. |
| B2 | Rotated isotherm gives a wrong FCC+B2+A2 triangle | **PARTLY FIXED** | The wrong triangle is now rejected as metastable ("BCC_B2 … lies 46.6 J/mol below its plane"), and all orientations give the same 5 triangles. However, the A2/B2 boundary is "NOT repaired", and the B2 Ni side and the A2+B2+L1₂ triangle are absent from every orientation (N1). |
| B3 | `step_map` loses γ′ at 982.5 °C without notice | **FIXED** (detected) / partly | It now warns: "982.5–1022.5 °C step result NOT the stable equilibrium … equilibrium() transition at 1039.01 °C", and the PNG carries a red banner. Still: the CSV and plot keep the metastable values. The flagged range ends at 1022.5 °C although the solvus is at 1039 °C (the 61-point check is coarse). The `show_code` script reproduces the wrong curve without the warning. |
| B4 | `calculate_equilibrium` silently accepts phase "FCC" | **FIXED** | `ValueError: phases ['FCC'] are not available … did you mean FCC_A1, L12_FCC?` |
| B5 | X(NI)=1.2 silently clamped | **FIXED** | `X(NI) must be a fraction between 0 and 1 (got 1.2..1.2)`. Sums above 1 and T < 0 K are also refused. Scheil still accepts it (N2). |
| B6 | Scheil auto-start fails ("not fully LIQUID at 4000 K") | **FIXED** | Same alloy now starts at 1456.8 °C; liquidus 1415.8 °C, Scheil end 1310.7 °C, clear plot. |
| B7 | HM.T misses the latent heat silently | **FIXED** (warning) | "WARNING: HM.T … misses the latent heat … HM +17.14 kJ/mol between 1685 K and 1690 K". The max/min text now says "(excludes latent heat …)". Minor: "HM.T accounts for 0.21" gives no unit, and the plot itself shows no marker. |
| B8 | T0 returns a spurious root of 2173.6 K | **FIXED** | It now gives NaN with "only root found was the OTHER crossing … set to NaN". |
| B9 | `rerun_call "@call:2"` re-runs the wrong call | **FIXED** | `@call:14` re-ran call 14 (Cr-Ni → T-MU). |
| B10 | W(CR) points give NaN | **FIXED** | "mass fractions converted to mole fractions point by point"; all 19 points converge. `calculate_equilibrium` also takes W. |
| B11 | Isopleth title "w(Ni)=0.1 (mole fractions)" | **FIXED** | Title now reads "x(Ni)=0.1" on the wt% axis. |
| B12 | CrNi₂ labelled "(C15)" | **FIXED** | Label is now just "CrNi₂". |
| B13 | Isopleth spurious BCC_A2 ZPF line still drawn | **STILL BROKEN (and worse)** | The same dangling segment (Al 0.215–0.235, 1256–1311 K) is drawn inside B2+L1₂. My pycalphad gives L1₂+B2 on both sides (t3.py). The isopleth check **no longer mentions it**. |
| B14 | Isotherm summary omits the A2+B2+L1₂ triangle | **PARTLY FIXED** | The reply now explains that the triangle was "named from the equilibrium grid – no tie-triangle was traced there". It is still missing from the list and the figure. In the default orientation even its label is omitted, while the rotated orientation shows the label. |
| B15 | Infeasible ternary grid points counted as failures | **FIXED** | "(X sum > 1): 210 … infeasible, skipped, not failures". Points on the balance-0 edge are labelled separately. |
| B16 | Phase colours inconsistent | **PARTLY FIXED** | `map_phase_diagram`, `step_map` and Scheil now agree (FCC orange, L12 brown, LIQUID blue, B2 purple). `equilibrium_property_plot` still cycles tab10 (LIQUID blue, CRNI2 blue, LIQUID green in Cr-Ni, γ′ green). The eqplot (FCC yellow, LIQUID red) and `plot_diagram_with_data` "data colours" (LIQUID yellow-green, FCC yellow) use their own palettes. |
| B17 | Fe-Ni FCC miscibility-gap artefact not flagged | **FIXED** | "Suspicious (check the database): narrow miscibility gap of FCC_A1 … magnetic or ordering terms can produce a spurious gap". The same flag is also raised for Cr-Ni below 565 K. |
| B18 | SIGMA/HIGH_SIGMA duplicate not flagged | **FIXED** | "SIGMA and HIGH_SIGMA coexist at nearly the same composition … map again with one of them in exclude_phases". |
| F | `calculate_equilibrium` rejects W(EL) | **FIXED** | W(AL), W(CO), W(CR) accepted, and the conversion is printed. |
| F | Scheil has no composition_unit | **STILL** | Mole fractions only, no `composition_unit`. Worse, wt% numbers are silently accepted (N2). |
| F | Isopleth `fixed` is mole fraction only | **STILL** (now clearly labelled) | The title says x(Ni). There is still no way to fix a wt%. |
| F | Text summaries ignore `composition_unit` | **STILL** | The wt% Cr-Fe-Ni isotherm and wt% Fe-Ni/Cu-Mg binaries report invariant and triangle compositions as X only. The invariants CSV has no W columns, while the boundaries CSV does. |
| F | Phase naming differs between tools | **PARTLY FIXED** | `calculate_equilibrium` now renames disordered L12_FCC → FCC_A1. `equilibrium_property_plot` still shows γ/γ′ as "L12_FCC#1/#2" in AlCoCrNi, but "L12_FCC(disordered)" in Fe-Ni. Scheil still rejects `FCC_A1` in `phases` ("not available"), without saying it is the disordered part of L12_FCC, and then labels its output FCC_A1. |
| F | No MU or activities in `calculate_equilibrium` | **FIXED** | MU always; `activities=true` gives a(EL) against the stable pure element at the same T. I checked against my own pycalphad: Al liquid at 900 °C, Cr bcc; a(CR)=0.9925, 0.1631 etc. match. |
| F | `step_map` claims "exact" transitions; 0.5 K gaps; no axis units | **PARTLY FIXED** | The description now says "as the step locates them". The 0.5 K gap between regions (1255.15 → 1255.65 K) and the endpoints (700.12 °C, 1499.89 °C, X=0.01061 for start 0.01) remain. Y axes are still unitless (HM, HM.T, MU(CR)). |
| F | `show_code` dumps 119k characters inline; CRLF mismatch | **FIXED** | It returns the path and line count only. Line endings now match, and all six scripts ran and matched. The binary-diagram script grew from 2316 to 4998 lines, and the isopleth with an edit to 5572 lines. |
| F | Error replies include the full traceback | **FIXED** | Errors are now a single, actionable `ValueError` line. |
| F | `edit_figure composition_points` on an isopleth requires the fixed elements | **STILL BROKEN** | `{"AL":0.12,"T":1200}` gives "missing ['CR', 'NI']". NI is the balance, and CR is fixed by the diagram. It works when X(CR)=0.1 is given, and the off-section warning is good. |
| F | T-MU axis is MU vs SER; single-phase fields unlabelled | **STILL** | Unchanged: MU(Cr) in kJ/mol vs SER, only two-phase lines labelled. |
| F | Identical isotherm in K and °C re-mapped | **STILL** | 1273.15 K after 1000 °C re-mapped (11.6 s mapping, 39.5 s wall). The database and model caches are used (calc_cache hits), but there is no result cache. |
| F | Isopleth summary lists only "ZPF line of PHASE" | **STILL** | Same format for both the AlCrNi and CoCrFeNiV isopleths. |
| F | eqplot fallback styling | **STILL** | No corner element labels on the ternary, green tie-lines, mixed font sizes. |
| F | `tdb_info` prints the ASCII-art header | **STILL** | AlCoCrNi header art is still in `header_comments`. |
| F | `step_map` file name "T500" is unit-ambiguous | **STILL** | `step_CR-NI_XCR_T1200_CrNi-06Hal.png` for T=1200 °C. |

## 3. New bugs (including regressions)

| # | Tool and arguments | Observed | Expected | Severity | Repro |
|---|---|---|---|---|---|
| N1 | `map_phase_diagram` AlCoCrNi_Liu2016, elements [AL,CR,NI], temperature 1000 °C (any corners, any check_mapping) | The A2/B2 boundary is not traced ("NOT repaired; read that area from point equilibria"). The B2 single-phase field's Ni-side/A2 boundary and the B2+A2+L1₂ triangle are missing. In the default orientation a big white (single-phase-looking) area covers e.g. X(Al)=.3, X(Cr)=.3, which my pycalphad gives as **B2 0.74 + A2 0.26**; (Al .2, Cr .2) is A2+B2+L1₂ (t1.py). The round-1 report called the default orientation "sensible" with BCC+B2+L1₂ labelled; that label is now omitted in the default view, so this is partly a regression. | A complete diagram, or at least the unresolved area hatched or greyed in the figure, not only in the text | High | Yes, 4/4 |
| N2 | `scheil_solidification` CrNi-06Hal, composition {"CR": 20} (a user's wt%/at% slip) | Accepted. Solidifies "X(CR)=20" as pure Cr: liquidus = solidus = 2179.9 K, freezing range 0 K. File named `scheil_CR-NI_CR20…`. `calculate_equilibrium` would refuse it. | "fraction must be 0..1 (convert at.%/wt.%)" | High (silently wrong) | Yes |
| N3 | `scheil_solidification` CoCrFeNiV, elements [CR,FE,NI], composition {CR:0.6, NI:0.5} | "alloy is not fully LIQUID at any converged temperature up to 4000.0 K; give start_temperature" | "mole fractions sum to more than 1" (the same check `calculate_equilibrium` has) | Med | Yes |
| N4 | `step_map` CrNi-06Hal vary T 1500→1000 °C, X(CR)=0.45 (also X(CR)=0.3 via `rerun_call last:step_map`) | New notes: "at 1637.45 K a phase fraction jumps (NP(LIQUID)=0.025 -> 0) although this is not an invariant reaction". In the CSV, NP goes 0 → 0.0245 over 0.5 K, which is the normal lever-rule slope. For X=0.3 (1.1 K freezing range) it flags 0.42 → 0. These are false-positive warnings on ordinary binary melting, introduced with the B3 fix. | Only flag jumps that exceed the expected dNP/dT × step, or that equilibrium() disputes | Low-Med (noise teaches agents to ignore warnings) | Yes |
| N5 | B13 isopleth (AlCoCrNi, vary AL, fixed CR 0.1, 1000–1800 K) | The spurious segment is still drawn, and the check output **no longer mentions it**. Round 1 at least reported it. | Remove the line or keep the warning | Med | Yes |
| N6 | `map_phase_diagram` NbW-97Hua-LB, 1500–3800 °C | The L+BCC loop stops at 3685 K, X(W)=0.995, and is closed by a short tie-line. The pure-W melting point (about 3695 K) at x=1 is not reached, so the loop's right end floats off the axis. The 10 K step overshoots the last point; the low end at Nb is fine. | The lens ends at (1, Tm(W)) | Low | Yes |
| N7 | Shaded labels that are shrunk to fit (e.g. "BCC+FCC" at the bottom-left of the B11 isopleth, "BCC+L1₂" in the B13 isopleth, "L+BCC" in the HEA isopleth) | Rendered in a visibly different font face and size from the other labels | One font family | Low (cosmetic, publication figures) | Yes |
| N8 | `equilibrium_property_plot` 2-D (CoCrFeNiV, Cr-Fe-Ni, T 600–1000 °C × X(CR) 0.15–0.35, X(NI)=0.1) | Stable-phase boundary lines are drawn as cell-edge staircases with X-shaped crossing marks at three-phase cells. NP(SIGMA) contours extend past the boundary. Fine as a data view, but looks broken. | Smoothed or contoured boundaries, or no crossing artefacts | Low | Yes |
| N9 | Fe-Ni (`map_phase_diagram`, `calculate_equilibrium`) | "Note: left out FCC_A1: the TDB rejects it by default", yet every result reports FCC_A1 (renamed disordered L12_FCC) | Say that FCC_A1 is reported as the disordered state of L12_FCC | Low | Yes |
| N10 | `show_code` for `step_map` (B3) | The standalone script reproduces the metastable step result but not the equilibrium() check or warning, so whoever runs the "provenance" code gets the wrong solvus silently | Include the check, or a comment noting the known discrepancy | Low-Med | Yes |
| N11 | Timing in summaries | "mapping 35.3 s" but 125 s wall (HEA isopleth); "12.2 s" vs 59 s (rotated isotherm). The checks and labelling take 3–4× the mapping time, and this is not reported. | Report the total time, or the check time | Low | Yes |

## 4. Friction / UX that remains or is new

- **Weight-percent workflows are only half-supported.**
  - Scheil and isopleth `fixed` take mole fractions only.
  - wt% diagrams still report invariants and tie-triangles in X, and the invariants CSV has no W columns.
  - `x_range` stays in mole fractions on a wt% axis: x_range [0,0.5] gave an axis ending at 48 wt%.
- **Phase naming and colour are not unified across tools** (B16 and naming rows above). The γ/γ′ case is the most confusing:
  - step_map: FCC_A1 + L12_FCC
  - eq-prop-plot: L12_FCC#1/#2
  - calculate_equilibrium: FCC_A1 / L12_FCC
  - Scheil: rejects FCC_A1 as input but outputs it
- **The incomplete-ternary warning is text-only.** The figure gives no visual cue that a region is unresolved, so a user publishing the PNG would not know.
- **`composition_points` on an isopleth** still needs the fixed components repeated, and names the balance element as missing.
- **`step_map` keeps metastable rows in the CSV and plot** when it knows they are wrong. An option to replace them with equilibrium() values would be more useful than a banner.
- **No units on `step_map` y axes** (HM, HM.T, MU(CR)).
- **The T-MU diagram is MU vs SER only.** Single-phase fields are unlabelled.
- **No result cache** for an identical diagram in different units or orientation (each costs 40–60 s wall for AlCrNi).
- **Some labels are dropped silently from the figure.** Many shaded-diagram labels are omitted "no room" (e.g. Fe-Ni: L+FCC, L+BCC, FCC+L1₂ ×2, the 1791 K peritectic). The list is in the reply, but the figure has none of these labels, and there is no automatic leader-line fallback for them.
- **`edit_figure` composition_points markers sit on top of region labels.** Labels are not moved clear of them.
- **`plot_diagram_with_data`'s LIQUID data colour** (light yellow-green) has poor contrast on white.
- **`tdb_info` prints the ASCII art**, and `step_map` file names are unit-ambiguous (T1200).

## 5. Missing functionality still wanted

- `composition_unit` (wt%/at%) for `scheil_solidification` and for isopleth `fixed`.
- A ratio-preserving (pseudo-binary) isopleth, e.g. CoCrFeNi + V at a constant Co:Cr:Fe:Ni ratio.
- A T-activity or T-ln a(EL) diagram option, in place of MU relative to SER.
- Replacing the step_map metastable range with equilibrium values: `step_map(..., repair=true)`.
- A visual marker (hatching) for unresolved ternary areas.
- W columns in the invariants and tie-triangle CSVs when composition_unit is mass based.
- A result cache keyed on the physical conditions (K and °C treated as the same), independent of orientation.

## 6. Worked well

- **`calculate_equilibrium`.** Strict validation with good messages ("did you mean FCC_A1, L12_FCC?"), W→X conversion shown, MU and activities. Matches my pycalphad exactly for Cr-Ni 1000/1400 K and 4-component Al-Co-Cr-Ni at 900/1100 °C (GM, MU, phase fractions, γ′ composition, activities).
- **Binary `map_phase_diagram`** (Cr-Ni, Fe-Ni wt%, Cu-Mg wt% °C, Nb-W °C) is fast and clean. The new "Suspicious" section is useful (FCC miscibility gaps, SIGMA/HIGH_SIGMA). tmin > tmax is handled.
- **The 5-component CoCrFeNiV isopleth** is publication-ready and agrees with point equilibria: σ at V=0.32 and 700 °C; FCC + 0.75 % σ at V=0.1.
- **The new self-checks** in step_map, HM.T and T0 are exactly what was asked for.
- **Scheil** auto-start, phase sequence, eutectic end (Cu-Mg 10 % Mg: eutectic at 731.7 °C, matching the diagram), and the Scheil-vs-equilibrium plot.
- **Experimental data.** POP, CSV and DATAPLOT converted to ZPF, then overlaid. Also the 292-point ESPEI Cu-Mg overlay.
- **`show_code`.** Six scripts (binary map, isopleth + edit, step, Scheil, 1-D and 2-D property plots) all ran standalone and reproduced the CSVs (max difference 1e-3 against values of order 1e4 J/mol) and the images.
- **Other tools.** `phase_property_plot` common tangent at 1200 °C (BCC/FCC tie-line 0.2746/0.5098 Ni) agrees with step_map (0.275/0.512). `rerun_call` with `@call:N` and `last:TOOL` both work.
