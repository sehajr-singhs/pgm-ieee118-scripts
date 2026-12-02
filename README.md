# IEEE 118-bus validation case for Power Grid Model: generation scripts

Scripts that build the Power Grid Model validation cases
[`tests/data/power_flow/ieee118`](https://github.com/PowerGridModel/power-grid-model/tree/main/tests/data/power_flow/ieee118) (PR #1720)
and `ieee118-time-series` (PR #1739) from MATPOWER's `case118.m`, and check them against pandapower and against Power Grid Model itself.
Run as below, they reproduce the files in both PRs byte for byte.

## Run

```bash
pip install -r requirements.txt
# case118.m from MATPOWER 8.1: https://github.com/MATPOWER/matpower/blob/master/data/case118.m
python make_ieee118.py case118.m out/ieee118                # input.json, sym_output.json, params.json, check_report.json
python make_ieee118_ts.py case118.m out/ieee118-time-series  # + update_batch.json, sym_output_batch.json, check_report_ts.json
python check_pgm.py out/ieee118                             # PGM Newton-Raphson vs sym_output.json
python check_pgm.py out/ieee118-time-series --batch         # PGM batch Newton-Raphson vs sym_output_batch.json
```

## What each script does

- `parse_matpower.py`: reads the `bus`, `gen` and `branch` matrices of a MATPOWER version 2 case file.
- `make_ieee118.py`: converts the case the same way as the `ieee14` and `matpower-case300` cases (all nodes at 100 kV, every branch as a `generic_branch`, PV generators as `sym_gen` plus `voltage_regulator`, the slack as a stiff `source`, fixed shunts as `shunt`). The expected output comes from an independent polar Newton-Raphson on the MATPOWER bus admittance matrix (MATPOWER branch model, flat start, no reactive power limits) solved to a mismatch below 1e-13 p.u., with angles relative to the slack bus. It is then checked against pandapower's own MATPOWER conversion of the same file.
- `make_ieee118_ts.py`: 24 hourly scenarios that scale every load (P and Q) and every non-slack generator's P by the IEEE RTS winter-weekday profile, solved and checked per hour the same way, plus a check against PGM's batch Newton-Raphson.
- `check_pgm.py`: runs PGM on a generated case and reports the largest difference from the expected output.
- `qlim_reference.py`: the same Newton-Raphson with the MATPOWER generator Q limits and PV/PQ switching in both directions, as a reference for [#1738](https://github.com/PowerGridModel/power-grid-model/issues/1738). With the case's limits, 6 generators end at a limit (buses 19, 32, 34, 92, 103, 105) and the generator at bus 1 stays in voltage control at -3.104 Mvar, 0.955 p.u.

## Results on my machine (pandapower 3.5.6, PGM 1.13)

| Check | Max abs. voltage difference | Max abs. angle difference |
|---|---|---|
| pandapower vs reference (single case) | 8.9e-16 p.u. | 2.6e-15 rad |
| PGM vs reference (single case) | 2.6e-15 p.u. | 3.4e-15 rad |
| PGM batch vs reference (24 hours) | 2.6e-15 p.u. | 5.4e-15 rad |

The voltages stored in `case118.m` itself differ from the reference by up to 0.017 p.u. That's expected, because they are rounded values from a different solve, so they're reported in `check_report.json` but not used as the reference.

License: MPL-2.0, the same as Power Grid Model.
