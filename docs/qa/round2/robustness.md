# QA round 2: calphad MCP server (robustness, edge cases, session features)

Session `20261210-022854-38309b`: about 120 MCP calls, local only. All previous items were re-run with the same or equivalent arguments.

## 1. Summary

- **Previous round mostly fixed.** Of the 25 bugs from round 1, 20 are FIXED, 1 is PARTLY FIXED, 1 is STILL BROKEN (B21) and 3 are N/A or superseded.
  - The two high-severity silent-wrong-answer bugs are gone: misspelled phases are refused, and a 3-element T list is refused with a clear hint.
  - `check_tdb` no longer crashes on a missing `!`.
  - `tdb_info` rejects empty, binary and non-TDB files.
  - Calculation tools warn about undefined functions and about T outside the TDB range.
- **Folder sandbox.** A consistent sandbox is now in place: absolute paths, `..` and symlinks pointing outside are all refused with a clear message. Tracebacks are gone from errors.
- **Session features are solid.**
  - The exported script and notebook ran with 0 failures.
  - The record of which file version each step read works, and a changed input is listed in the replay's problems summary.
  - Repeated calls give byte-identical CSVs, and the cache picks up file edits.
- **Two new high-severity problems:**
  - **(N1) Data loss.** Outputs that point at existing user files inside the working directory overwrite them silently: an input TDB, and a user's experimental CSV. The round-1 "safe write" only covers the bare same-name case.
  - **(N2) Unit read wrongly without a word.** `temperature_unit` values outside the enum ("°C", "degC", "F") are silently read as **kelvin**, while "celsius" is accepted as °C.
- **Medium issues:**
  - The `show_code` script for DF of a line compound crashes.
  - `show_code` on a failed call silently reproduces the round-1 B1 wrong answer.
  - Non-UTF-8 TDBs crash several tools with a raw `UnicodeDecodeError`.
  - `calculate_equilibrium` on an undeclared constituent returns a raw `KeyError: 'ZN'`.
  - A PARTIAL ternary shows region labels with no lines.

## 2. Re-verification table

| # | Previous item | Status | Evidence (round 2) |
|---|---|---|---|
| B1 | calculate_equilibrium accepts misspelled phases | **FIXED** | `phases ['FCC','LIQIUD'] are not available … (FCC -> did you mean FCC_A1, L12_FCC?; LIQIUD -> did you mean LIQUID?)` |
| B2 | `[300,3000,10]` read as explicit values | **FIXED** | Refused: "lists are explicit values here, not [start, stop, step]. For a range give {"start":…}". The range dict works, and the description documents it. |
| B3 | check_tdb crashes on a missing `!` | **FIXED** | ERROR `syntax/unterminated_command: line 15 … not terminated by '!'; the next command (line 16 …) was swallowed` |
| B4 | tdb_info "parses" broken, empty, binary or .md files | **FIXED** (small gap) | empty, binary and focus.md each get a clear "is not a TDB database: …". broken.tdb gets parse_warnings for the unterminated command and the undefined functions. undefsym.tdb warns about the parameter of the undefined phase HCP_A3. The gap is in the new section: on another malformed file tdb_info misses the undeclared species and the duplicate parameter (see N9). |
| B5 | Undefined functions evaluated as 0 without a warning | **FIXED** | calculate_equilibrium(undefsym.tdb) begins `WARNING: … references undefined function(s) GHSERMG … probably wrong. Run check_tdb` |
| B6 | Scheil start below liquidus raises UnboundLocalError | **FIXED** | "start_temperature 1000 °C is below the liquidus … liquidus lies between 1675 and 1700 K (1402-1427 °C)" |
| B7 | Scheil reports FCC twice (A1_FCC + FCC_A1) | **FIXED** | One FCC_A1, total 1.000. Phases the TDB rejects by default are left out, with a note. |
| B8 | CrNi2 labelled "(C15)" | **FIXED** | Labelled "CrNi₂" with no structure tag; regions are "FCC+CrNi₂" etc. |
| B9 | tmin == tmax gives an empty "success" | **FIXED** | "tmin and tmax are equal (1000) … for one temperature use calculate_equilibrium" |
| B10 | T=-50, X=1.3 gives IndexError | **FIXED** | "T must be > 0 K (got -50 K); check temperature_unit" and "X(CR) must be a fraction between 0 and 1 (got 1.3..1.3)". Only the first error is reported per call. |
| B11 | Element not in DB / over-specified composition gives "degrees of freedom" | **FIXED** | "['FE'] not in this database; it has ['CR','NI']" and "give the fractions of 1 of the 2 elements (one is the balance)" |
| B12 | B2_BCC vs BCC_A2 naming inconsistent | **FIXED** | B2_BCC is rejected by default (TDB REJECT_PHASE). When given explicitly: "disordered states … reported by their disordered name: B2_BCC -> BCC_A2". |
| B13 | DF(CRNI2) fails | **FIXED** in the tool | DF(CRNI2) = -3393.88 J/mol at 1200 °C, which matches my own pycalphad (Σμᵢxᵢ − G_CrNi2 = -3393.8756). Its `show_code` script still crashes (N3). |
| B14 | Writes or reads outside the workdir | **FIXED** | `../outside_test/…`, `/tmp/abs_step`, `/etc/*`, `/etc/hosts`, `../*`, a symlink to /etc/hosts and a symlinked dir all give "path(s) outside the allowed folders … --allow-path DIR". See N1 for overwrites *inside* the workdir. |
| B15 | Replay writes to the original absolute or `..` targets | **N/A (FIXED by B14)** | Such outputs can no longer be created. The replay script also has explicit "_outside" redirection code. |
| B16 | No provenance for outputs outside calphad_outputs | **STILL BROKEN** (workdir variant) | `step_map output_prefix="expdata/CrNi_digitized"` writes to expdata/. `provenance expdata/CrNi_digitized.csv` then says "no provenance recorded … not produced by a logged tool call". |
| B17 | Edited input during the session: only the first hash recorded | **FIXED** | A sha256 is recorded per step (`"41": {mutable.tdb: 80d4…}, "42": {mutable.tdb: c4cf…}`), the header flags "(EDITED during the session …)", and the replay summary lists "step 41: input mutable.tdb is not the version this step used". |
| B18 | Strict replay flags timing and rounding noise | **PARTLY FIXED** | CSVs now compare "identical" with a numeric tolerance. JSON files are still flagged "DIFFERS" because of nested timing keys (`grid`, `total`, `load`, `validate`), absolute output paths, and `iterations 299 vs 297`. |
| B19 | Case-insensitive match not reported | **FIXED** | `"note: 'CrNi-06hal.tdb' matched case-insensitively: tdbs/CrNi-06Hal.tdb"` |
| B20 | Conflicting map args give a misleading error | **FIXED** | "conflicting arguments: vary (isopleth) given for a 2-element diagram … also drop temperature (ternary isotherm)" |
| B21 | composition_points with mixed `NI` / `X(NI)` keys | **STILL BROKEN** | "every point needs NI: give the same elements in all points". The message is clearer, but the two spellings are still not normalised. |
| B22 | convert_composition `{"XX":10}` gives KeyError | **FIXED** | "unknown element(s) ['XX']: give element symbols" |
| B23 | export_session steps `"5-3,abc"` | **FIXED** | "'abc' is not a call number or range; steps look like '3-7,9'". `"5-3"` alone is silently treated as 3-5 (acceptable). |
| B24 | read_document bad range; view_image on .md | **FIXED** | "start and length must be >= 0", "start=99,999,999 is past the end of focus.md (907 characters)", "focus.md is not an image (… read_document)" |
| B25 | query_tdb silently ignores an unknown phase | **FIXED** | "NOTE: no phase SIGMA in CrNi-06Hal.tdb; phases: …" |
| F | Tracebacks in every error, duplicated text | **FIXED** | Errors are now one line plus a hint; the quantity-syntax help is no longer duplicated. |
| F | tool_help / ask_user advertised but not exposed | **FIXED** | No longer mentioned in list_calphad_capabilities. The guide's "no run_python" is now explained. |
| F | Two list conventions (calc_eq vs property plot) | **FIXED** (by refusing) | calc_eq refuses an ambiguous 3-list and has a range dict. calc_eq now accepts W(EL) (W(CR)=0.3 → X=0.32603, correct). |
| F | Verbose calc_eq output | **FIXED** | Default `format=table` gives one line per phase, a relative TDB path, and a `json` option. |
| F | show_code pastes 10 kB inline | **FIXED** | Returns the path; `inline=true` is optional. |
| F | Grid limits not stated | **PARTLY FIXED** | calc_eq states "<=60". equilibrium_property_plot still says only "range has 270001 points - use a coarser step", with no limit given in the error or the description. |
| F | plot_diagram_with_data defaults | **FIXED** (cosmetic leftovers) | tmax comes from the data, there is a phase colour key, and invalid files are skipped with a WARNING. Leftovers: the axis top is the odd value 1226.85 °C (1500 K converted); the skipped-file message is cut mid-path and loses the JSON error; yellow-green liquidus points are still hard to see. |
| F | `@last` = last produced, not last viewed | **N/A** | Unchanged by design, and documented. `@last` echoes what it resolved to (`(@last = calphad_outputs/crni_rerun.png)`), which helps. |
| F | rerun_call logged twice | **STILL PRESENT** | #45 map_phase_diagram and #46 rerun_call. Export handles it correctly by skipping #46. Provenance of a CSV, though, points to the rerun_call entry with empty `inputs` (N8). |
| F | recent_results hides file-less calls | **N/A** | Unchanged. The `@last:calculate_equilibrium` error is clear, and `rerun_call last:calculate_equilibrium` works. |
| F | No notebook runner bundled | **STILL** | nbclient and jupyter are still absent from the venv. I ran cells by exec. |

## 3. New bugs (including regressions)

| # | Tool & exact args | Observed | Expected | Severity | Repro |
|---|---|---|---|---|---|
| **N1** | `write_database tdb=tdbs/CrNi-06Hal.tdb output_tdb="calphad_outputs/../selfoverwrite.tdb" phases=[LIQUID,FCC_A1]`; `write_database tdb=tdbs/CrNi-06Hal.tdb output_tdb="victim/victim.tdb"` (an existing Fe-Ni TDB); `step_map … output_prefix="expdata/CrNi_digitized"` | All three **silently overwrite existing user files**. The provided NbW `selfoverwrite.tdb` now contains Cr-Ni. victim.tdb's sha changed. The user's digitized experimental `expdata/CrNi_digitized.csv` was replaced by step output. There is no warning, no backup and no provenance (see B16). The bare-name case (`output_tdb="selfoverwrite.tdb"`) is still redirected safely to calphad_outputs. | Refuse to overwrite a file the tool did not create (or any input file of the session) unless `overwrite=true`. At minimum, warn and keep a `.bak`. Keep outputs with a directory part inside calphad_outputs, or say clearly that they resolve against the workdir. | **High** (data loss) | yes |
| **N2** | `calculate_equilibrium … T=1000, temperature_unit="°C"`; `map_phase_diagram tmin=500 tmax=1500 temperature_unit="degC"`; `equilibrium_property_plot … temperature_unit="°C"`; `calculate_equilibrium … temperature_unit="F"` | All run **in kelvin** without a word: "T=1000 K", "T=1200..1400 K", and the map spans 500-1500 K. Meanwhile `temperature_unit="celsius"` is understood as °C (step_map, calc_eq). The schema's enum `[K, C]` is not enforced server-side. | Reject anything except K/C (or accept the °C/degC/celsius/kelvin aliases consistently) with "temperature_unit must be 'K' or 'C'" | **High** (silent wrong T; the guide itself writes "1000 °C") | yes |
| N3 | `show_code target=calphad_outputs/df_crni2.csv` (equilibrium_property_plot with `DF(CRNI2)`), then run the script | `AttributeError: 'NoneType' object has no attribute 'phase_record'` in `DormantPhase('CRNI2', wks)`. The tool's own B13 workaround for line compounds is not carried into the standalone code. | The standalone script reproduces the CSV (or labels that step as calphad_tools-based) | Med | yes |
| N4 | `show_code target=2` (call #2 **failed**: phases `["FCC","BCC_A2","LIQIUD"]`) | Writes `call2_standalone.py` with `phases = ['FCC','BCC_A2','LIQIUD']`. It runs and prints the physically wrong single-phase BCC_A2 result (the old B1 bug, reintroduced via export). | Refuse failed calls, or state "this call failed in the session: …" | Med | yes |
| N5 | Any tool on a TDB with a latin-1 byte in a comment (`bad/crlf_latin1.tdb`, "café", CRLF) | `tdb_info` parses it fine. `calculate_equilibrium` and `write_database` fail with a raw `UnicodeDecodeError: 'utf-8' codec can't decode byte 0xe9 in position 73`. `check_tdb` reports only the same raw error, without the line number. Old Thermo-Calc TDBs with Å/ö in author names are common. | Read as latin-1 as a fallback (bytes in comments are harmless), or error with "non-UTF-8 byte 0xE9 at line 3 (a comment); re-save as UTF-8" | Med | yes |
| N6 | `calculate_equilibrium tdb=bad/mal2.tdb` (LIQUID constituent ZN not declared) | `KeyError: 'ZN'`. check_tdb diagnoses it well ("constituent(s) ['ZN'] not declared"), but the calc tools don't use that knowledge. | "phase LIQUID lists ZN, which is not an ELEMENT/SPECIES of the database; run check_tdb" | Med-Low | yes |
| N7 | `map_phase_diagram tdbs/AlCoCrNi_Liu2016.tdb [AL,CR,NI] temperature=1273 time_limit_s=3` | PARTIAL figure with **no lines at all** (text: "0 ZPF lines"), but with region labels from the equilibrium grid ("BCC+B2", "BCC+Al₃Ni₂+Al₈Cr₅-LT", "FCC") floating in empty space. The 2 tie-triangles listed in the text are not drawn. "4 phases found" lists only Al-Cr phases while the labels name FCC, B2 and L1₂. | Draw what was traced (the triangles), or drop the region labels for a partial map. Say "no boundaries traced before the time limit; increase time_limit_s". | Med-Low (misleading figure) | yes |
| N8 | `provenance file=@last.csv` → crni_rerun_boundaries.csv (made by `rerun_call`) | tool `rerun_call`, args `{call, changes}`, **`inputs: {}`**. The PNG from the same call has a sidecar with the full map args and the TDB sha256. | Use the effective call (#45) with its inputs for every file of the call | Low-Med | yes |
| N9 | `tdb_info tdb=bad/mal2.tdb` (undeclared ZN, HCP_A3 without CONSTITUENT, duplicate parameter, broken number) | parse_warnings list only the bad number and the undefined function "X". There is no word on ZN or the duplicate parameter, both of which make pycalphad fail or double-count. HCP_A3 shows `constituents: []` with no warning. | The same quick lint as check_tdb's syntax errors, or "run check_tdb: 4 syntax errors" | Low-Med | yes |
| N10 | `step_map vary=T start=1200 stop=1800 fixed={X(CR):0.45}` | Notes say "at 1637.45 K a phase fraction jumps (NP(LIQUID)=0.025 -> 0) although this is not an invariant reaction". The CSV shows a smooth lever-rule change: 0.975 at 1637.95 and 0.925 at 1638.95, i.e. the "jump" is just one 0.5 K step. Same for NP(FCC)=0.152 at 1651 K. | No note (scale the threshold by step size / slope). As it stands this is a false alarm on a textbook-clean case. | Low (noisy) | yes |
| N11 | `map_phase_diagram … phases=[FCC_A1,BCC_A2,LIQUID] exclude_phases=[FCC_A1] composition_unit=weight_percent` | FCC_A1 is silently dropped (conflict not mentioned). The top of the BCC miscibility gap is reported as "congruent maximum BCC_A2 / BCC_A2#2", but it is a critical point. The report also says "BCC_A2+BCC_A2 boundary missing around 820–1320 K - NOT repaired", while the figure shows the full gap. | Note the conflict; call it a "miscibility-gap critical point"; no false "missing" warning | Low | yes |
| N12 | `map_phase_diagram composition_step=0 temperature_step=-10` | Runs normally (defaults used silently) | "composition_step must be > 0" | Low | yes |
| N13 | `step_map vary=X(CR) start=0 stop=1.5` | Silently clamped to ≈0.9997 (calc_eq refuses 1.3) | Refuse or note the clamp | Low | yes |
| N14 | `calculate_equilibrium … "P": -5` | Accepted; the result equals 1 atm | "P must be > 0 Pa" | Low | yes |
| N15 | `convert_composition {"CR":18,"NI":8} balance=NI from_unit=wt%` (a typical 18-8 steel slip) | The given NI=8 is ignored and NI is printed twice. It suggests conditions `{"X(CR)":0.215,"X(NI)":0.785}`, which calc_eq rejects as over-specified. | "NI is the balance element; don't list it (did you mean balance FE?)" | Low-Med | yes |
| N16 | `session_log last=-3` | Prints "last 92 of 95 calls" (Python slice) | Reject n < 1 | Low | yes |
| N17 | `export_session steps="9999"` / `since=80 steps="12-13"` | "nothing to export (no selected successful tool calls)" | Say that call 9999 doesn't exist and that since+steps intersect to nothing | Low | yes |
| N18 | `list_files pattern="**/*.TDB"` → `[]`; `pattern=""` → `["."]` | The glob is case-sensitive although file resolution is case-insensitive (B19). An empty pattern returns "." | Case-insensitive glob or a hint; an error for an empty pattern | Low | yes |
| N19 | `query_tdb mode=element elements=[AL] max_rows=100000` | Shows about 32 rows, then "117 more line(s) not shown" | Honour max_rows or state the cap | Low | yes |
| N20 | `map_phase_diagram elements=["cr","Nii"]`; `find_databases elements=[…,"ZZ"]`; `recent_results tool="map_phase_diagramm"`; `pycalphad_help "pycalphad.nonexistent.Thing"` | No did-you-mean (NII→NI), no "unknown element ZZ", no "unknown tool", and fuzzy unrelated matches without saying "no such path" | Did-you-mean and an explicit not-found, as for phases and files | Low | yes |

The notebook-cwd point (running the exported notebook with cwd ≠ its folder makes 9 cells fail) is not a bug, since Jupyter uses the notebook's folder. Still, `WORKDIR='..'` relative to `Path.cwd()` is fragile under `python -c exec` or papermill-from-root runs, and the fallback to the recorded absolute workdir did not trigger.

## 4. Friction / UX problems (remaining or new)

- **temperature_unit handling.**
  - It is required only by calculate_equilibrium. step_map, map_phase_diagram and equilibrium_property_plot default to K silently. The guide's claim that "Every tool takes an explicit temperature_unit" is not enforced.
  - Together with N2, an agent that writes "°C" or omits the unit gets kelvin with no hint.
  - Recommendation: require the unit everywhere and echo it ("T interpreted as °C").
- **Output path semantics are unclear.**
  - A bare name goes to calphad_outputs/.
  - A name with a directory part goes to workdir/<dir> (`sub/dir/deep/name.png` was created in the workdir).
  - `calphad_outputs/../x` lands in the workdir.
  - The descriptions never say which applies; this is the root of N1.
- **Allowed-folder list.** The allowed-folder message lists `~/.calphad_agent/sgte`, which the guide does not mention. It also leaks a user home path into every refusal.
- **Notes repeated on every call.** The "left out B2_BCC, L12_FCC: the TDB rejects them by default …" note appears on every call (and in every replay step). Useful once; on the tenth call it is noise. Consider saying it once per session/TDB.
- **First error only.** calculate_equilibrium reports only the first invalid condition (T=-50 hides X=1.3).
- **Absolute paths remain.**
  - `tdb_info` still prints the absolute `file` path, and `calc_cache` lists absolute paths.
  - The exported JSONs contain absolute output paths, which also breaks the strict replay comparison (B18).
- **Long session_log.** `session_log` without `last` overflows to a `.tool_outputs` file after about 90 calls. The default could be "last 30".
- **Step start point.** step_map's first point is sometimes not the requested start: 1200.17 K for start=1200 with stop=1800, but 1200.00 with stop=1300.
- **Scheil plot.** The default start of liquidus+30 K leaves the upper 3/4 of the Scheil T-axis empty for a narrow-freezing alloy; the curve sits in the bottom strip.
- **Quantity errors.** A bad-quantity error in equilibrium_property_plot still dumps the whole ~1.5 kB syntax help, with no did-you-mean (NPP → NP), and reports only the first bad quantity.
- **What a new agent would likely misunderstand:**
  - (a) That outputs are sandboxed in calphad_outputs. They are not, if the name has a folder part (N1).
  - (b) That temperature_unit accepts "°C" (N2).
  - (c) That `@last` follows view_image (it doesn't).
  - (d) That `show_code` always yields a working script (N3/N4).
  - (e) That `find_databases` "14 others" includes broken/empty/binary files, which it silently counts.
  - Tool discovery itself is good: list_calphad_capabilities' task→tool map found the right tool for every task I tried on the first lookup.

## 5. Missing functionality still wanted

- An overwrite guard with an `overwrite` flag for every writer (N1).
- Server-side schema validation of enum arguments (N2), and type validation in general. String numbers ("1273") are silently accepted, which is fine, but enums should be checked.
- Fallback decoding for non-UTF-8 TDBs (N5).
- nbclient/jupyter in the venv, so exported notebooks can be verified (my runner exec'd the cells: replay_all.ipynb 21/21 cells OK, crni_v2.ipynb 3/3 OK).
- calculate_equilibrium with MU(EL) conditions ("unknown condition 'MU(NI)'"), even though equilibrium_property_plot accepts MU.
- `provenance` for every file a logged call wrote, wherever it is (B16).

**Own-code fallbacks:**
- Raw pycalphad cross-check of DF(CRNI2), which agrees to 1e-4 J/mol.
- Hand calculation of the W→X conversion (0.32603, correct).
- Notebook execution via exec.
- JSON diffs of the replay outputs.

## 6. Worked well

- **No hangs or crashes.** The server never hung or died in about 120 calls, many deliberately invalid. A 3 s time limit stopped cleanly (6.5 s wall) and was labelled PARTIAL.
- **Error messages.** Almost every error is now one actionable line: did-you-mean for phases and files, balance hints, T-range warnings (above 6000 K and below 298.15 K, naming the offending parameters), and conflicting-argument explanations.
- **Sandbox.** Consistent and clear, including symlink escapes.
- **Unicode and spaces.** Paths with spaces and unicode work end to end, including `show_code` scripts.
- **Session tooling.**
  - The replay's per-step hashes, input-change detection and "_outside" redirection work.
  - CSV tolerance comparison works.
  - `rerun_call` even reruns a failed call with corrected args.
  - `@last` echoes what it resolved to.
- **Reproducibility.** Repeated step_map and map runs gave byte-identical CSVs. A cache clear is harmless, and file edits are picked up (ΔGM = −25000 J/mol at x=0.5 for ΔL0 = 100 kJ, exact).
- **check_tdb.** Excellent on the new malformed file: duplicate parameter (with the pycalphad-sums vs Thermo-Calc-keeps-last explanation), undeclared species, a missing CONSTITUENT, the breakpoint G jump at 1000 K, and the extrapolated ranges.
- **Figures.** The Cr-Ni and Cu-Mg+data diagrams are clean and publication-reasonable. The new data colour key and the skipping of invalid datasets in plot_diagram_with_data are good.
