# QA report, round 2: calphad MCP server, ESPEI / assessment workflow

## 1. Summary

I re-ran every round-1 item and then made about 45 further calls covering the full Cu-Mg / Cr-Ni ESPEI workflow: validation, converters, generation, 7 local MCMC jobs, 4 optimize_parameters runs, post-processing and Flux scripts.

**Round-1 bugs:** all four "silent wrong numbers" bugs are fixed.
- B1: tags are now applied in fit_report, optimize_parameters and plot_parameter_vs_data. They are auto-detected from a YAML next to the datasets, and the tool says which file it used.
- B2: a stop before the first save now gives a correct MAP. A stop with zero iterations writes no mcmc.tdb and explains why.
- B3: twin phases now get both the constant and the T coefficient.
- B4: each run gets its own report directory.
- B5–B10 are also fixed.

**New bugs (most serious first):**
1. stop_job on a background optimize_parameters run writes nothing. No TDB and no report are produced, although the tool promises "stop_job keeps the best point".
2. Restarting MCMC from a symbol-subset run does not carry `symbols` over. The job then dies with emcee's "unless you're crazy!" assertion.
3. Bundle-mode Flux scripts end with `flux job wait --all`, but no job is submitted with `--flags=waitable`.
4. Flux batch YAMLs get no `system.tags` unless the caller adds them, and nothing warns about it.
5. The lnprob "stationary" message and the burn-in detector call chains stationary while lnprob is still rising steeply.

**Still open:** absolute paths in generated YAMLs, a verbose check_espei_datasets, production hints that drop `aicc_penalty_factor` and `input_db`, AICc silently doing nothing when input_db already has VV symbols, and some plot cosmetics.

## 2. Re-verification table

| Previous item | Status | Evidence |
|---|---|---|
| B1 fit_report / optimize_parameters ignore system.tags | **FIXED** | Both now take `tags` and `espei_input`, or auto-detect the YAML next to the datasets ("tags applied (system.tags of run_mcmc.yaml (found next to the datasets))"). LIQUID SM RMS/σ is now 0.235, or 0.0235 with weight 0.1, instead of 27.5. Optimising the liquid L0/L1 improves ZPF and leaves HM_MIX sensible. |
| B2 stop before first save → mcmc.tdb all zeros | **FIXED** | save_interval=10, stopped after 1 iteration: mcmc.tdb holds the MAP of the completed iteration (VV0001 = −35533; my numpy argmax matches), with the note "MAP … of the 1 completed iterations only". Stopped at 0 iterations: "no mcmc.tdb was written (it would hold meaningless all-zero parameters)". |
| B3 update_twins copies only part of the parameter | **FIXED** | `L(FCC_A1,…;0)` and `L(A1_FCC,…;0)` are both `+19190.4451418-19.160700254*T`. The tool now evaluates the written TDB afresh and explains the pycalphad disordered-part caveat. Round 1's "no DIS_PART" claim was wrong: TYPE-DEF Y is on line 82. |
| B4 repeated optimize runs overwrite reports | **FIXED** | Directories are named `optimize_Cu-Mg-generated_<output_tdb stem>/`. |
| B5 analyze/mcmc_to_tdb/propagate ignore mcmc.symbols | **FIXED** | `analyze_mcmc trace=…/cumg_gen_2`, mcmc_to_tdb and propagate_uncertainty all work without `symbols`. (Restart does not inherit them; see N2.) |
| B6 make_phase_models ignores unknown phases/elements | **FIXED** | "phase(s) ['SIGMA'] not in CrNi-06Hal.tdb; its phases: …" and "element(s) ['FE'] not in CrNi-06Hal.tdb". |
| B7 convert_pop_to_zpf without tdb is silent | **FIXED** | It now warns "phase names ['BCC','FCC','LIQ'] were written as found… pass tdb=… or phase_map". With a tdb, unknown SIGMA is also warned about. |
| B8 Flux wait_for_workers waits for half | **FIXED** | Now `wait_for_workers(112, timeout=900)`. It falls back to ≥ half with an explicit WARNING and comments explaining why. |
| B9 job_status error lists empty ids | **FIXED** | "no job 'nonexistent-123' (known: ['1210-022957-928a', …]; see list_jobs)", with no traceback. |
| B10 wrong unit for T coefficients | **FIXED** | VV0020 now shows "0.2324 J/mol/K". |
| F: tracebacks in tool errors | **PARTLY FIXED** | Synchronous tool errors are now one line. Failed *jobs* still print the full traceback twice: in "traceback:" and again in "log tail:". |
| F: check_espei_datasets very long | **STILL BROKEN** | Still about 6 kB of absolute paths for 31 files. |
| F: cryptic message for non-dataset JSON | **STILL BROKEN** | phase_models.json and junk.json in a datasets dir still give `KeyError: 'output'`, in both check_espei_datasets and espei_validate_input. |
| F: noisy log tails | **PARTLY FIXED** | The optimize_parameters tail is clean now. ESPEI MCMC tails still show the citation banner and the "Port 8787 is already in use" dask warning. |
| F: float noise in mcmc_to_tdb | **STILL BROKEN** | `map` with an unchanged value still prints `-2.66454e-15`, `4.72937e-11`. |
| F: inconsistent analyze_mcmc output locations | **STILL BROKEN** | The default goes to `calphad_outputs/mcmc_analysis/`; `output_prefix=restart_test` writes `calphad_outputs/restart_test_*.png` at the top level. |
| F: `output` means property vs path | **STILL BROKEN** (by design) | write_thermo_dataset has `output`=property and `file`=path; write_zpf_dataset has `output`=path. Unchanged. |
| F: hidden runs[] fields in generate_espei_flux_batch | **PARTLY FIXED** | `tags`, `aicc_penalty_factor` and `restart_trace` are all accepted and written to the YAML, but the runs[] schema still lists none of them. |
| F: production hints drop aicc_penalty_factor | **STILL BROKEN** | After `espei_generate_parameters(espei_input=run_param_gen.yaml)` or `aicc_penalty_factor={LIQUID:{HM:5,SM:5}}`, the hint has `tags` but no `aicc_penalty_factor` (and no `input_db` when one was given). Following the hint would give 22 symbols instead of 21. |
| F: restart hint shows wrong chains_per_parameter | **FIXED / changed** | The restart hint now says chains_per_parameter 2, which is correct, but it omits `restart_trace`. Copying it starts a fresh run. |
| F: absolute local paths in YAMLs | **STILL BROKEN** | `phase_models`, `datasets`, `input_db`, `restart_trace` and `mcmc.scheduler` are absolute `/private/tmp/...` paths in flux_batch YAMLs. The mcmc.flux script uses `$PWD/scheduler.json`, but the YAML points to the workstation's absolute path, so a copied directory breaks on the cluster. |
| F: validate_input doesn't cross-check tags / name disabled files | **FIXED** | "datasets carry tags that system.tags of the YAML does not define: dft (4 datasets…), estimated-entropy (4…)". Disabled files are named. |
| F: write_zpf_dataset accepts any phase | **FIXED** (opt-in) | With the new `tdb=` argument: "phase(s) ['FCC','SIGMA'] not in CrNi-06Hal.tdb (FCC: did you mean ['FCC_A1']?)". Without tdb it still accepts anything silently, which is acceptable. write_thermo_dataset also checks against tdb. |
| F: no overfitting warning in generation | **STILL BROKEN** | Cr-Ni FCC: 4 L terms from 4 HM_MIX points, with no warning. |
| F: input_db with existing VV params silently disables AICc | **STILL BROKEN** | `input_db=Cu-Mg-generated.tdb` + aicc 5 gives 22 symbols, identical to the input. The same call without input_db gives 21 (LIQUID L1 loses its T term). No note. |
| F: make_phase_models includes twin phases silently | **STILL BROKEN** | Elements-only call still includes A1_FCC, A2_BCC, B2_BCC and L12_FCC with no comment. |
| F: espei_run_mcmc silently ignores unresolved YAML input_db | **PARTLY FIXED** | It now fails ("no input TDB: give input_db or run espei_generate_parameters…") instead of silently using another TDB. The message does not say that the YAML's `input_db: Cu-Mg-generated.tdb` was not found next to the YAML. |
| F: plot_diagram_with_data legend / Tmax / colours | **PARTLY FIXED** | Phase-colour legend entries ("FCC_A1 (data colour)") are there and Tmax comes from the data (1500 K). FCC_A1 vs LIQUID colours are still hard to tell apart: yellow / yellow-green in shaded style, orange-red / crimson in color style. |
| F: plot_parameter_vs_data defaults | **PARTLY FIXED** | The interaction plot has a "This work" legend entry. The x label is still "CU to MG", there is no temperature or title, and the HM_FORM endmember plot still has a 297–300 K axis and an unlabelled model line. |
| F: optimize_parameters before/after diagram | **STILL BROKEN** | The x label is still "X(*, Mg)". The diagram still uses all TDB phases and ignores phase_models: after optimising, fcc is shown as L12_FCC and bcc as B2_BCC, which looks like a phase change. |
| F: fit_report parity legend duplicates | **STILL BROKEN** | HM_FORM shows "Feufel (1995)", "King (1964)" and "Zhou (2007)" twice each (CUMG2 and LAVES files), in different colours, with no phase in the label. |
| F: propagate_uncertainty title without unit | **STILL BROKEN** (worse) | With `T=1000, temperature_unit='C'` the title reads "(T=1000)". The calculation correctly used 1273 K, but the title suggests 1000 K. |
| M: stitch restarted trace onto parent | **STILL MISSING** | analyze_mcmc on `cumg_gen_2_3` covers only the 3 new iterations, with no mention of its parent. |
| M: tags on fit_report / optimize / plot_parameter_vs_data | **FIXED** | See B1. |
| M: run-directory-aware analysis | **MOSTLY FIXED** | Symbols are read from the YAML. analyze_mcmc on a run with no mcmc.tdb does not fall back to the YAML's input_db: "FileNotFoundError: give `tdb`". |

## 3. New bugs (including regressions)

### N1. stop_job on a background optimize_parameters job loses all results (HIGH, reproducible 2/2)
- **Calls:**
  - `optimize_parameters(tdb="Cu-Mg-generated.tdb", datasets_dir="espei/cu-mg/input-data", espei_input="espei/cu-mg/run_param_gen.yaml", output_tdb="cumg_opt_bg.tdb", background=true)`, then `stop_job` after about 40 s.
  - Repeated with `parameters=["VV0021","VV0020","VV0019","VV0018","VV0001"]` and `output_tdb="cumg_opt_bg2.tdb"`.
- **Observed:** the start message says "stop_job keeps the best point". After the SIGTERM the job jumps to "Jacobian at the optimum (96%)" and then raises `JobStopped: stop requested`.
  - `calphad_outputs/cumg_opt_bg*.tdb` does not exist and the report directories are empty.
  - list_jobs shows "stopped 96%".
  - best_nll had improved from 5195 to 4632, and that work is lost.
- **Expected:** on a stop request, skip the Jacobian (or do not honour the stop inside it) and write the best-point TDB and CSVs, as promised.
- **Related:** with all 22 parameters and the default max_nfev the background run estimates "ETA ~15.4 h", so stopping is the normal way to end it. That makes this bug matter more.

### N2. MCMC restart from a symbol-subset run does not inherit `symbols` (MED–HIGH, reproducible)
- **Call:** `espei_run_mcmc(name="cumg_gen_2", restart_trace="calphad_outputs/espei_runs/cumg_gen_2", iterations=3, cores=2, data_weights={"ZPF":20})`. The parent's espei_mcmc.yaml has `symbols: [VV0018..VV0021]`.
- **Observed:** the job starts, fits 22 degrees of freedom with an 8-walker trace, and fails with `AssertionError: The number of walkers needs to be more than twice the dimension of your parameter space... unless you're crazy!` and a full traceback. The failed run leaves `cumg_gen_2_2/` behind (only mcmc.log), which pushes later runs to `_3`.
- **Expected:**
  - Inherit `symbols` from the parent run's YAML, as analyze_mcmc now does.
  - Or check before starting that the trace has as many parameter columns as there are fitted symbols, and give a clear message.
- **Check:** passing `symbols` explicitly works.

### N3. Bundle-mode Flux script waits on non-waitable jobs (MED, by inspection)
- **Call:** `generate_espei_flux_batch(mode="bundle", …)` produces `bundle.flux` with `flux submit -N1 -n1 -c 18 …` for each run, followed by `flux job wait --all`.
- **Problem:** `flux job wait` only waits for jobs submitted with `--flags=waitable`. The wait would return at once with an error, which kills the script under `set -euo pipefail`. When the batch script exits, the Flux instance shuts down and kills the running ESPEI jobs.
- **Fix:** use `flux submit --flags=waitable …`, or replace the wait with `flux queue drain`.
- **Caveat:** I could not run this here because there is no Flux; this is from reading the script against the Flux docs.

### N4. generate_espei_flux_batch writes untagged YAMLs for tagged datasets without warning (MED, reproducible)
- **Call:** run `b1` with datasets `espei/cu-mg/input-data` and no `tags`.
- **Observed:** espei_mcmc.yaml has no `system.tags` and `problems: {}`. A Cu-Mg production run would include idmix in the SM data, which is the B1 failure mode, now on the cluster.
- **Contrast:** espei_validate_input already detects this ("datasets carry tags that system.tags … does not define").
- **Expected:** run the same check here and report it under "problems" or warnings.

### N5. Wrongly reassuring convergence messages (MED, reproducible)
- **job_status / wait_job for `crni_gen` (30 iterations):** "mean lnprob over the last 6 iterations changed by +1.99e+03 vs the 6 before (near 0 relative to the spread between chains = stationary…)". In fact the mean lnprob rose monotonically in every iteration, from −31866 to −10302; my numpy check confirms this. crni_opt (10 iterations) gets the same message.
- **analyze_mcmc for the same run:** burn-in 14 "(lnprob stabilisation; stable lnprob ~ -1.01e+04 ± 8.64e+03)". The lnprob plot (`mcmc_analysis/crni_gen_lnprob.png`) shows the median still climbing from about −18000 to −8700 after iteration 14.
- **Expected:**
  - Test for a trend, not only the change relative to the spread between chains.
  - Warn "lnprob still increasing – not burned in" instead of saying "stationary".
- R-hat warnings do appear, but the summary text contradicts the plot.

### N6. A dataset unused by ESPEI is ranked worst in fit_report (LOW, reproducible)
- **Call:** `fit_report(tdb=calphad_outputs/espei_runs/crni_opt/mcmc.tdb, datasets_dir=crni_data, phase_models=crni_pm/pm_subset.json)`.
- **Observed:** row #1 is `nan nan nan … 0 HM_FORM thermo/crni2_hform.json`, with the note "not used by ESPEI". NaN sorts as worst.
- **Expected:** list it under "skipped", like disabled datasets.

### N7. optimize_parameters uses data for phases outside the given phase_models (LOW–MED)
- **Call:** `optimize_parameters(tdb=tdbs/CrNi-06Hal.tdb, datasets_dir=crni_data, phase_models=crni_pm/pm_subset.json, …)`. The subset has LIQUID, FCC_A1 and BCC_A2 only.
- **Observed:** `thermo/crni2_hform.json` (CRNI2) is included in the objective (HM_FORM n=1, RMS/σ 4.95).
- **Contrast:** espei_validate_input and ESPEI itself would ignore it ("none of its phases ['CRNI2'] are in phase_models -> ignored").
- **Impact:** the objective differs from ESPEI's for the same inputs.

### N8. Named parameters on a VV-based TDB are fitted as hidden increments; bounds then fail (MED, reproducible)
- **Call:** `optimize_parameters(tdb="Cu-Mg-generated.tdb", parameters=["L(LIQUID,CU,MG;0)","L(LIQUID,CU,MG;0)@T"], bounds={"L(LIQUID,CU,MG;0)":[-40000,-30000]}, method="lbfgsb", …)`.
- **Observed with bounds:** `ValueError: the start value lies outside the bounds`. The real start value, VV0021 = −34437.6, is inside the bounds. The error does not name the parameter.
- **Observed without bounds:** the table shows "before 0 → after −227.4" and "0 → 2.99". The TDB gets `+VV0021+T*VV0020-227.43548666 +2.98991160033*T`, i.e. additive DV0001/DV0002 offsets.
- **Inconsistency:** for numeric parameters (CrNi-06Hal) the same syntax shows absolute values ("5320 → 19190").
- **Expected:**
  - Map the named parameter to its VV symbol(s).
  - Or state clearly "fitting an increment on top of VV0021; bounds/prior refer to the increment".
  - Name the offending parameter in the bounds error.

### N9. analyze_mcmc on a 1-iteration trace reports "posterior" statistics with only a tau warning (LOW)
- **Call:** `analyze_mcmc trace=calphad_outputs/espei_runs/cumg_gen` after it was stopped at 1/40 iterations.
- **Observed:**
  - A full mean/median/95% CI table, which only reflects the initial chain spread (chain_std_deviation).
  - "acceptance fraction mean nan (min nan, max nan…)".
- **Expected:** a strong warning ("only 1 iteration: statistics reflect the initial chain spread, not the posterior"), and "n/a" instead of nan.

### N10. Minor
- **ESPEI MCMC STOPPED at 0 iterations:** prints "lnprob mean None -> None, max None -> None".
- **analyze_mcmc on that zero-iteration run:** the first error is "give `tdb`". The YAML records the input_db, and the real problem ("no completed iterations") only shows once tdb is given.
- **MAP location:** "MAP lnprob … (chain 5, iteration 2)" is 0-based while the log says "(3 of 6)". This is ambiguous.
- **mcmc_to_tdb statistic=map:** reports "burn-in 14 of 30 iterations", although the description says MAP is over the whole run.
- **convert_csv_to_thermo:** writes float noise into the JSON (`0.30000000000000004`).
- **max_nfev=30 vs 49 evaluations:** optimize_parameters reported "49 objective evaluations" with `max_nfev=30`. least_squares does not count Jacobian evaluations in nfev, but users will read this as the limit being ignored.
- **Bundle mode with odd chains_per_parameter:** files and a submit command are still produced. The problem is listed under `problems`, but a run that will fail should arguably not be scripted.
- **Internal symbol names in optimize_parameters notes:** "DV0001, DV0002 also enter A1_FCC…". Users do not know what DV symbols are.

## 4. Friction / UX problems remaining or new

- **Several YAMLs next to the datasets:** espei/cu-mg has run_param_gen.yaml (estimated-entropy weight 0.1) and run_mcmc.yaml (no weight). fit_report, optimize_parameters and plot_parameter_vs_data silently pick run_mcmc.yaml. The choice is reported, but a note like "2 YAMLs found with different tag definitions; using X, pass espei_input to choose" would avoid surprises.
- **Default background optimize_parameters is unusable for a full system:** 22 parameters gives "ETA ~15.4 h". A sensible default max_nfev or time limit for background runs, or a warning at start, would help.
- **Full Cu-Mg MCMC is slow locally:** 44–56 s per iteration with 2 cores. The tool could warn before starting ("~30 min for 40 iterations").
- **Production hints:** they omit `aicc_penalty_factor`, `input_db` (for generation) and `restart_trace`.
- **Absolute paths in Flux YAMLs:** see the table.
- **check_espei_datasets:** still verbose, and its errors are still cryptic.
- **Twin phases:** make_phase_models still includes them, and the optimize_parameters before/after diagrams still use all TDB phases.
- **Plot cosmetics:**
  - The colour pairs FCC_A1/LIQUID are hard to tell apart.
  - plot_parameter_vs_data has no T or title.
  - The propagate_uncertainty property title has no unit.
  - fit_report parity legends repeat references.
  - "X(*, Mg)" axis label.
  - plot_diagram_with_data reports "T axis up to 1826.85 °C" (an unrounded 2100 K converted to °C).
- **Failed jobs:** they print the same traceback twice.

## 5. Missing functionality still wanted

- Stitching a restart onto its parent trace for analyze_mcmc, mcmc_to_tdb and propagate_uncertainty, plus automatic inheritance of `symbols` (and settings) on restart.
- A tag and phase-name check inside generate_espei_flux_batch, reusing the validate_input logic.
- Relative or portable paths (or a `--relocatable` option) for Flux batch directories.
- A trend-based convergence and burn-in diagnostic.
- An overfitting / parameter-count warning in espei_generate_parameters, and a note when input_db already has VV symbols, since AICc then does nothing.
- An option for optimize_parameters to restrict itself to phase_models phases, both for the objective and for the comparison diagrams.
- **Fallbacks to my own Python:**
  - Compared the trace/lnprob argmax with mcmc.tdb (N2 / B2 check). It matched.
  - Showed that lnprob is monotone (N5).
  - Checked the propagate_uncertainty liquidus crossing with pycalphad: 1084.2 K from the tool vs NP(LIQ) = 0.99 at about 1084–1086 K from pycalphad. It matched.

## 6. Worked well

- **Generation:** espei_generate_parameters with run_param_gen.yaml again reproduces the tutorial Cu-Mg-generated.tdb exactly (22 VV values).
- **Tag handling:** it is now consistent across every tool, and each tool states the source of the tags.
- **Validation:** espei_validate_input catches schema errors (odd chains, unknown keys), undefined tags, disabled files (named), unmodelled phases and phases without single-phase data.
- **Converters:**
  - POP→ZPF and POP→thermo resolve LIQ/BCC/FCC via the tdb and warn about unresolved names.
  - CSV→ZPF and EXP→ZPF handle °C correctly.
  - CSV→thermo turns `_err` columns into weights correctly (0.5 kJ → weight 1.0).
  - The ACR uncertainty → weight conversion is correct.
  - write_zpf_dataset and write_thermo_dataset validate phases against a TDB with "did you mean", reject fractions > 1 and catch row-count mismatches.
- **Job control:**
  - Concurrent jobs run fine; list_jobs gives a clean overview; wait_job with a timeout and `until='done'` both behave.
  - stop_job on MCMC keeps the chains and writes the correct MAP. Stopping an already finished job is handled ("already finished").
  - Requesting Flux without Flux gives a clear error.
- **MCMC analysis:** analyze_mcmc, mcmc_to_tdb (with a reload check) and propagate_uncertainty, in both diagram and property mode, are fast and numerically consistent with ESPEI and pycalphad.
- **Diagram overlays:** plot_diagram_with_data shaded output is publication-quality: region labels, invariant temperatures, phase-colour legend and a data-based T range.
- **Flux scripts:** the per-job scripts are good (afterok chaining, scheduler-file dask, a worker wait with a sensible fallback, teardown).
