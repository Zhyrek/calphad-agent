# QA report, round 2: calphad MCP server, focus on TDB database handling

About 55 MCP calls (inspect, compare, merge, staged merge, combine, validate, edit, extend, normalise, convert, write, sensitivity, mapping), plus 5 of my own pycalphad scripts for cross-checks. All of these scripts are in the session scratchpad.

## 1. Summary

The merge workflow is much better than in round 1:
- merge_tdbs now says when it re-uses earlier decisions, labels them "(user, earlier call)" and has `forget_decisions`.
- Bad decision keys or option values are rejected with "did you mean" suggestions.
- Disordered-part twins (A1_FCC/FCC_A1) stay consistent. I checked this independently: GM differs by less than 1e-11 J/mol.
- map_phase_diagram honours REJECT_PHASE and says so.
- staged_merge and combine_databases now measure boundary shifts (0.325 and 0.449 mole fraction), not just "ΔT 0.00".
- The ternary crash is gone. The CrNi₂ "(C15)" label is gone. REJECT_PHASE survives convert_database and write_database.

**Final DB:** `calphad_outputs/CrFeNi_final.tdb`. It uses SGTE fcc-Cr, and the fcc Cr-Fe L0 is re-fitted to 11933−9.785T. Cr-Ni and Fe-Ni match their sources exactly. The Cr-Fe γ-loop matches the 82Her loop within about 0.01 X(Cr) at 1200–1500 K (checked in my own pycalphad).

**New problems, most important first:**
- merge_tdbs writes a database that mixes non-SER and SER references without any warning. check_tdb then finds that Cr never melts.
- merge_tdbs accepts "keep both REJECT_PHASE lines", which rejects **every** fcc phase, without any warning.
- check_tdb says nothing about either merge problem above. It also passes an intermediate staged_merge TDB that plain pycalphad cannot load for Cr-Fe.
- edit_parameters' compare overlay drops most of the liquidus.
- extend_phase leaves a new Fe-Ni bcc mixing ideal, with no tentative term and no warning.

## 2. Re-verification of round-1 items

| # | Item | Status | Evidence |
|---|---|---|---|
| B1 | merge_tdbs silently re-uses decisions as "user" | **FIXED** (by design: re-use is announced) | Reply starts "re-used 3 decision(s) from earlier calls … (forget_decisions=true starts over)". The header says `-> db2 (user, earlier call)`. `forget_decisions:true` lists the pending conflicts again. |
| B2 | Malformed keys or values ignored | **FIXED** | `parameter:G(FCC_A1,CR:VA)`, `"maybe"` and `system:Cr-Ni` → ValueError "decisions not applied, nothing written". It lists the valid ids and options, with "did you mean 'parameter:G(FCC_A1,CR:VA;0)'" and "did you mean 'system:CR'". |
| B3 | DIS_PART twins inconsistent | **FIXED** (fcc) | The note says "A1_FCC … follows FCC_A1's chosen values" and L(A1_FCC,CR,FE:VA;0) is copied. In CrFeNi_m1.tdb, max\|GM(FCC_A1)−GM(A1_FCC)\| over Cr-Fe-Ni at 800/1300/1800 K is 1.5e-11. staged_merge B2 now changes G(A1_FCC,CR) and G(FCC_A1,CR) together. Remaining gap: the bcc twin A2_BCC/B2_BCC has no Fe at all (see N6). |
| B4 | staged/combine understate changes | **FIXED** | staged_merge: "BOUNDARIES MOVED: Cr-Ni up to 0.325", and the B1/B2 figure shows the HCP field and the 1222 °C eutectic. combine: "Cr-Fe boundaries moved up to 0.449", grid 73.3 %. The overlay is clear. |
| B5 | map ignores REJECT_PHASE; L12→FCC_A1 rename | **PARTLY FIXED** | REJECT is honoured: "left out FCC_A1: the TDB rejects it by default". The rename still reports disordered L12_FCC as "FCC_A1", even though the same TDB has a separate (rejected) FCC_A1. The ternary still does not rename. It labels disordered fcc at 1100 °C "L1₂" (`m1_tern1100.png`), which is scientifically wrong in a figure. |
| B6 | Ternary shaded crash with L12_FCC | **FIXED** | `map_phase_diagram(CrFeNi_m1.tdb, [FE,NI,CR], 1100 C)` gives a clean figure in 3.6 s. |
| B7 | check_tdb false eval_failed for B2_BCC | **FIXED** (possibly over-fixed, see N3) | No warning on CrFeNi_m1.tdb. |
| B8 | CrNi2 labelled "CrNi₂ (C15)" | **FIXED** | The labels read "CrNi₂" only. |
| B9 | edit_parameters `reference` on add; diff header; sign text | **FIXED** | The reference is written (`QA refit` → `QA_refit`, with a warning). The header reads `+++ CrFeNi_m1_fix.tdb`. The TC text now reads "-670 -> +600 (change … +1270)". Nit: the reference warning is printed twice. |
| B10 | decision_reasons ignored for plan:base / plan:order | **STILL BROKEN** | combine_report.md: `plan:base` row has Who=`rule`, Why=`proposed: …`, although I passed "agent: accept CrNi-06Hal as base…". New, related: the combined TDB header logs my `agent:` reject decisions as "(user)". |
| B11 | normalize reports FAIL for a requested rescale | **PARTLY FIXED** | With `target:match_tdb`: "validate_edit: PASS except the intended change". With `target:[2,1]` it still gives "validate_edit: FAIL: site ratios … FCC_A1 sums to 2.0". The GM is exact: I verified 1e-11. |
| B12 | REJECT_PHASE and header lost on rewrite | **FIXED** | convert_database and write_database: "kept the source's DEFAULT_COMMAND REJECT_PHASE FCC_A1"; "source header comments kept (52 lines)". The header no longer says "Generated by <username>". |
| B13 | exclude_phases leaves disordered part as a phase without warning | **FIXED** (warned) | "WARNING: A1_FCC (the disordered part of L12_FCC) is written as a phase of its own" (same for A2_BCC). With `phases=[…,L12_FCC,…]` A1_FCC is kept as partner. |
| F1 | Inconsistent output paths | **STILL BROKEN** | merge, edit, convert and write go to `calphad_outputs/`. normalize (`CrFe_fcc21.tdb`) and extend_phase (`CrFe_bccNi.tdb`) go to the workdir root. |
| F2 | combine does not list the fcc-Cr unary conflict as a decision | **PARTLY FIXED** | It is still not a decision id. There is now a clear NOTE: "the base's win, so CrFe-82Her's subsystems with Cr change - choose another base or order". |
| F3 | evaluate_compatibility gives meaningless Δ for a non-SER DB | **PARTLY FIXED** | Stage 1 now says "B is not SER-referenced … re-reference B first". Stages 2/3 still print "Δ231 kJ/mol" and "Δ6.8e+03 kJ/mol". |
| F4 | compare_system lines without DB names; merged magnetic flag | **PARTLY FIXED** | Still "sites 10:4:16 vs 8:4:18" and "sites 1 vs 1:3(VA)" with no DB names. phase_inventory: the CSV now has per-DB magnetic data (FeNi HCP empty), but the reply text still prints one "AFM factor -3" for all three HCP_A3. |
| F5 | compare_tdbs / query_tdb have no phase_map; no non-SER flag | **STILL BROKEN** | compare_tdbs 82Her vs Cr-Fe_her: SIGMA and SIGMA_D8B are still only-A/only-B, with no reference-state warning. |
| F6 | query_tdb missing_endmembers | **MOSTLY FIXED** | Error now: "needs `phases` …; phases in …: A1_FCC, …". Per-phase `{"SIGMA_D8B":{"0":["NI"],"2":["NI"]}}` works. L12 end-members like CR:CR:VA are still listed as plainly "missing". |
| F7 | Full Python tracebacks in errors | **FIXED** | extend_phase, edit_parameters and query_tdb give one-line errors. |
| F8 | parameter_sensitivity noise at a single-phase point; `elements` required | **FIXED** | "not changed by any parameter (\|dQ\| < 1e-07 …: numerical noise only)"; "elements not given: using ['CR','FE']". GM values are correct (210 = x(1−x)·1000). |
| F9 | phase_inventory(folder) keeps only DBs with all elements | **STILL BROKEN** | `folder=tdbs, elements=[CR,FE,NI]` returns only Choi2019. It gives no hint that binary-only DBs were skipped. |
| F10 | resolve_tdb_symbol flooded by output copies | **PARTLY FIXED** | tdbs/ files are now listed first, including the Cr-Fe_her non-SER definition, plus "(5 distinct in all)". It still searches calphad_outputs, `_work` and combine intermediates (48 files). Explicit `search_paths:["tdbs"]` still adds unary50. |
| F11 | Wrong-case basename resolved silently | **FIXED** | "note: 'CrFe-82her.tdb' matched case-insensitively: tdbs/CrFe-82Her.tdb". |
| F12 | No validate-vs-sources after merge_tdbs; no overlay against a 3rd TDB | **PARTLY FIXED** | `combine_databases(validate_only, final_tdb=…)` works on a merge_tdbs/edited file. It gave Cr-Ni and Fe-Ni "reproduced", and Cr-Fe boundaries 0.048. edit_parameters `compare` still only overlays against its own input. |
| F13 | Invariant label misplaced; check_tdb Cp curves overlap | **PARTLY FIXED** | Labels in the new plots are OK. The check_tdb Cp plot still draws BCC_A2/B2_BCC and FCC_A1/L12_FCC exactly on top of each other. Colours also change meaning between panels (blue = B2_BCC for Cr, BCC_A2 for Fe). |

## 3. New bugs (including regressions)

**N1. merge_tdbs writes a mixed-reference database without warning (HIGH, reproducible)**
- Call: `merge_tdbs(tdbs=[tdbs/CrFe-82Her.tdb, tdbs/Cr-Fe_her.tdb], output=CrFe_82_her_mix.tdb, policy=ask, decisions={alias:SIGMA|SIGMA_D8B: unify:SIGMA_D8B, function:GLIQCR: db2, function:GFCCCR/GFCCFE/GLIQFE: db1, system:CR: db1, parameter:G(BCC_A2,FE:VA;0): db1, system:CR-FE: db2})`.
- It wrote the file with validation `errors: []`. Its only remark on references is "element CR: reference data differ only slightly between files".
- `check_tdb` on the result: "ERROR unary/no_melting: CR: the liquid never becomes stable up to 6000 K (+549 kJ/mol)".
- The SIGMA end-members now combine 82Her's SGTE GFCCFE with Cr-Fe_her's GBCCCR = 0.
- evaluate_compatibility and compare_system already detect "B is not SER-referenced". merge_tdbs should at least warn per conflict, or refuse to mix.

**N2. merge_tdbs lets the user reject every fcc phase without warning (MED-HIGH, reproducible)**
- Call: decisions `default:2:…REJECT_PHASE L12_FCC B2_BCC A1_FCC A2_BCC = keep` plus `default:3:…REJECT_PHASE FCC_A1 = keep`, giving `CrFeNi_bothkeep.tdb`.
- The file has both REJECT lines, so FCC_A1, L12_FCC and A1_FCC are all rejected. There was no warning.
- map_phase_diagram Cr-Ni on it shows no fcc at all: pure Ni melts from HCP and a "BCC_A2#2" gap appears (`bothkeep_CrNi.png`).
- The option text should warn "keep + keep leaves no FCC description active". A whole-line keep/drop is also too coarse: the user cannot keep `B2_BCC A2_BCC` rejected while un-rejecting `L12_FCC A1_FCC`.

**N3. check_tdb ignores REJECT_PHASE and misses order/disorder constituent mismatches (MED)**
- On `CrFeNi_bothkeep.tdb` it reports "NI: Tm … (FCC_A1 -> liquid)" with 0 warnings, although FCC_A1 is rejected and so is every other fcc. This is inconsistent with map_phase_diagram, which honours REJECT_PHASE.
- `check_tdb(staged_CrFe_CrNi/A1_CrFe-82Her+CrNi-06Hal-unaries.tdb, checks=[syntax,load])` gives 0 errors. Plain pycalphad `equilibrium(db, [CR,FE,VA], all phases)` on the same file fails: "Order (B2_BCC) and disorder (A2_BCC) model must have no interstitial sublattice or a single matching one". B2_BCC is (NI,VA)(NI,VA)(VA) while A2_BCC is (CR,NI,VA)(VA).
- The round-1 B7 fix may now hide this real error class.

**N4. staged_merge intermediate A1 cannot be loaded by plain pycalphad for Cr-Fe (MED, reproducible)**
- Same file as N3. In stage "A → A1 (+ B's unaries)", A2_BCC gains CR but B2_BCC does not.
- Every other TDB written in this session (38 files) loads and equilibrates in plain pycalphad 0.11.2.

**N5. edit_parameters compare overlay loses the liquidus (MED, reproducible)**
- Call: `edit_parameters(tdb=calphad_outputs/CrFeNi_m1.tdb, edits=[L(FCC_A1,CR,FE:VA;0) add 4833-0.41*T, TC(BCC_A2,FE,CR:VA;1) set -600], compare={elements:[FE,CR], tmin:700, tmax:2200, boundary_temperatures:[1300]})`.
- In `whatif_CrFeNi_m1/compare_FE-CR.png` the "modified" solid lines have no L/BCC boundary above x≈0.17. The text also reports "phase regions gone: … FCC_A1 + LIQUID".
- map_phase_diagram on the same output says "BCC_A2+LIQUID boundary missing around 1900–2150 K - repaired". The compare path does not run that repair.
- The boundary table at 1300 K is also mis-matched. It reports "BCC_A2 + FCC_A1|BCC_A2: +0.5086 -> +1.468e-13" (the pure-Fe edge) and lists the real new boundaries 0.2051/0.1691 as unmatched "#2" rows. It should read 0.5086→0.2051 and 0.3632→0.1691.

**N6. extend_phase adds no tentative term for a new mixing pair (MED, reproducible)**
- Call: `extend_phase(base_tdb=tdbs/CrFe-82Her.tdb, base_phase=BCC_A2, add_tdb=tdbs/CrNi-06Hal.tdb, components=[NI], output_tdb=CrFe_bccNi.tdb)`.
- Result: BCC_A2 = (CR,FE,NI)(VA) with no Fe-Ni parameter, so it is silently ideal. The `tentative` default is true and the tool claims TENT_MIX for new mixings, but there is no TENT_MIX, no message and no "end-members/pairs without description" note.
- Similarly in merge_tdbs, the bcc twin A2_BCC/B2_BCC never receives Fe while BCC_A2 does. When the user drops the CrNi REJECT line, B2_BCC is an active Cr-Ni-only bcc next to a Cr-Fe-Ni BCC_A2, and no note mentions it.

**N7. combine_databases "drop" option text contradicts the server (LOW)**
- The text says "drop it: all phases active (pycalphad ignores REJECT_PHASE anyway, so the diagrams here do not change)". map_phase_diagram now honours REJECT_PHASE, so the diagrams **do** change.

**N8. combine_databases does not ask all decisions at once (LOW-MED)**
- After I answered the two step-1 reject questions, a third (`step2:reject:db1:FCC_A1`) appeared. The guide says "Ask the user ALL decisions it lists at once", so the user is asked twice, and the second time about essentially the same FCC_A1 reject.

**N9. Header comments are truncated in dialect output (LOW)**
- In `CrFeNi_oc.tdb` (opencalphad) the merge provenance lines are cut at about 78 characters: "-> drop (u", source paths cut mid-name, "FeNi-00Ans-2SL.t". They should be wrapped, not cut.
- The merge header also records **absolute** source paths, which contain the local user directory. That is a privacy leak when sharing the DB; relative paths would be better.

**N10. Default write_database type codes use punctuation (LOW)**
- `write_database(CrFeNi_m1.tdb, elements=[CR,FE])` with no dialect writes `TYPE_DEFINITION ^ / & / * / ( / ) / '`, and phases like `PHASE FCC_A1 %'`.
- pycalphad reads them. Quote and parenthesis type codes are risky for Thermo-Calc and other parsers. Letters are used only after the punctuation runs out.

**N11. Noisy or wrong "Suspicious" heuristic (LOW)**
- map Cr-Fe of CrFeNi_m1.tdb says: "BCC_A2 and LIQUID coexist at nearly the same composition … probably two descriptions of one phase - map again with one of them in exclude_phases".
- This is a genuine near-congruent L→BCC+FCC point near pure Fe. BCC and LIQUID can never be "two descriptions of one phase", so the advice is wrong.

**N12. edit_parameters keeps the old reference on a changed value (LOW)**
- `TC(BCC_A2,FE,CR:VA;1) set -600` with no `reference` keeps "N 82Her" on the new +600. The provenance then attributes a user value to 82Her. It should default to an "edited" key, or warn.

## 4. Friction / UX (remaining or new)

- **merge_tdbs gives conflicts without consequences.** It lists the fcc-Cr conflict as "max\|Δ\|=4.57e+03", nothing more. Choosing the SGTE value (db2) turns the Cr-Fe γ-loop (max about 12 % Cr) into a fcc field that reaches about 37 % Cr and melts congruently (`m1_CrFe.png`). Only staged_merge and combine show this.
- **Paths:** see F1. normalize and extend_phase write to the workdir root.
- **Rename semantics:** "L12_FCC->FCC_A1" in a DB where FCC_A1 is a separate, rejected phase is confusing. The boundaries CSV then calls the L12_FCC phase "FCC_A1".
- **validate_tdb_edit:** "after sublattice of each before sublattice: 0,-" is cryptic.
- **staged_merge wording:** "diagrams changed: Cr-Fe; … boundaries moved <= 0.000" contradicts itself.
- **combine validate_only overwrites the earlier combine_report.md.** An edited final TDB is reported as "CHANGED, UNEXPLAINED", and there is no way to attach a decision_reason for a manual refit.
- **merge_tdbs (82Her + Cr-Fe_her) grouping header:** it says "[system:CR] 4 parameter conflicts" but lists 5, the fifth being G(BCC_A2,FE). There is no system:FE header.
- **resolve_tdb_symbol with explicit `search_paths`** still includes the unary50 cache.

## 5. Missing functionality still wanted

- A refit helper: "re-fit parameter(s) X so that binary Y reproduces source TDB Z's boundaries at T". I again did it by hand with parameter_sensitivity and edit_parameters.
- edit_parameters `compare` against a third (source) TDB, plus boundary matching by phase pair.
- A re-reference tool: convert a non-SER DB such as Cr-Fe_her to SER via SGTE unaries.
- Per-phase REJECT decisions in merges, instead of keep/drop of a whole DEFAULT_COM line.
- A suggestion from extend_phase for non-proportional sigma models (10:4:16 vs 8:4:18). It still only refuses, although now with a clean one-line error.
- compare_tdbs with phase_map and reference-state flags.

## 6. Worked well

- merge_tdbs decision handling is now robust: validation, re-use notice, `forget_decisions`, twin propagation.
- map_phase_diagram binaries are fast and correct, with REJECT-aware phase selection and mapping repair.
- Merged Cr-Ni and Fe-Ni reproduce their sources exactly (same invariants to 0.01 K). The final Cr-Fe matches 82Her within about 0.01.
- staged_merge and combine_databases now quantify boundary and area changes, and their overlays make a corrupted binary obvious.
- check_tdb caught the broken Cr reference in N1 immediately, once called.
- normalize_phase_formula_unit and extend_phase are exact. I verified FCC 2:1 with magnetic refit at 1e-11 J/mol.
- convert_database and write_database keep REJECT_PHASE and the header, check GM to 0 J/mol, and still detect the bad G(GAS,CO) entries.
- parameter_sensitivity is correct, with noise detection and inferred elements. query_tdb collisions is concise. system_coverage is fine.
- The path sandbox rejects `../../escape.tdb` with a clear message.
