# Backlog: things to come back to

Open items from the MCP QA passes. The full reports, with exact arguments to reproduce each item, are in
[round2/](round2/). Tick items off here as they get fixed, and add new ones as they turn up.

## High: wrong results or data loss

- [ ] **Outputs overwrite user files.** An output name with a folder part (`expdata/x.csv`,
      `calphad_outputs/../x.tdb`, `victim/victim.tdb`) silently overwrites an existing file. This happened to an
      input TDB and a digitized CSV. Writers need an overwrite guard. (robustness)
- [ ] **`temperature_unit` aliases read as kelvin.** `"°C"`, `"degC"` and `"F"` are silently treated as K, because the
      K/C enum isn't enforced on the server. Validate the value, or accept the aliases. (robustness, diagrams)
- [ ] **Scheil composition not range-checked.** `scheil_solidification` accepts `{"CR": 20}` and solidifies pure Cr.
      A composition summing above 1 gives a misleading error. Reuse `calc._conds` validation. (diagrams)
- [ ] **Other missing input checks.** `step_map` clamps compositions above 1, and negative pressure is accepted.
      (robustness)
- [ ] **`stop_job` on background `optimize_parameters` writes nothing**, despite promising to keep the best point.
      (espei)
- [ ] **merge_tdbs mixes SER and non-SER references** without a warning (Cr never melts in the result). (databases)
- [ ] **`edit_figure set xlim/ylim` leaves phase labels outside the axes.** (figures)
- [ ] **`secondary_yaxis` nested `convert: {"linear": {...}}` gives an identity axis** silently, so a "T (K)" axis
      shows °C values. (figures)

## Medium

- [ ] merge "keep both REJECT lines" rejects every fcc phase without warning. (databases)
- [ ] check_tdb ignores REJECT and misses order/disorder constituent mismatches. (databases)
- [ ] staged_merge A1 intermediate TDB can't be loaded by pycalphad. (databases)
- [ ] MCMC restart doesn't inherit `symbols`, so it crashes. (espei)
- [ ] Flux bundle ends with `flux job wait --all` on jobs not submitted with `--flags=waitable` (only reviewed, not
      run). (espei)
- [ ] Flux YAMLs leave dataset tags out without warning, and use absolute workstation paths, so a copied bundle breaks on
      the cluster. (espei)
- [ ] Convergence text calls a still-rising lnprob "stationary". (espei)
- [ ] optimize_parameters: named parameters on a VV TDB are fitted as hidden increments, so bounds fail. It also uses
      datasets outside `phase_models`. (espei)
- [ ] edit_parameters compare overlay loses the liquidus and mismatches boundaries. (espei)
- [ ] extend_phase adds no tentative term. (databases)
- [ ] show_code: the script for DF of a line compound crashes, and exporting a failed call reproduces the bad call.
      (robustness)
- [ ] step_map "phase fraction jumps" note fires on normal binary melting. (diagrams)
- [ ] Non-UTF-8 TDB gives a raw UnicodeDecodeError, and an undeclared constituent gives a raw KeyError. (robustness)
- [ ] digitize_curve finds false corners and drops `x_values`, digitize_points misses markers that touch lines, and
      inset drops errorbars. (figures)

## Still broken from round 1

- [ ] Al-Cr-Ni 1000 °C isotherm is incomplete: pycalphad doesn't trace the A2/B2 tie-triangle, and the gap is drawn
      white. The reply says so in text, but the figure doesn't show it. (diagrams)
- [ ] Spurious isopleth line (B13) is still drawn, and the mapping check no longer reports it. (diagrams)
- [ ] PARTIAL ternary shows labels without lines. (diagrams)
- [ ] Phase colours and names still differ between some tools. (diagrams, figures)

## Ideas, not bugs

- Add new feature ideas from users or QA testers here.
