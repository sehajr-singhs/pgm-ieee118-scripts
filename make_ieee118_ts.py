"""IEEE 118-bus time-series (batch) validation case for PGM issue #984: 24 hourly scenarios.

Each hour scales every load (P and Q) and every non-slack generator's P by the same factor, the IEEE Reliability Test
System hourly load profile (winter weekday, percent of daily peak; IEEE RTS 1979, Table 4; RTS-96 keeps the same
profile). Voltage setpoints, branches and shunts stay as in the base case. The slack source takes the balance.

Expected output per hour: the same independent polar Newton-Raphson as make_ieee118.py (MATPOWER branch model, flat
start, no Q limits, |mismatch| < 1e-13 p.u.), angles relative to the slack bus. Cross-checked against pandapower per
hour and against PGM's own batch Newton-Raphson. All checks go to check_report_ts.json.

Usage: python make_ieee118_ts.py <case118.m> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from parse_matpower import load_case  # noqa: E402
from make_ieee118 import solve_matpower_nr, U_NODE, num  # noqa: E402,F401
import make_ieee118 as base_mod  # noqa: E402

PROFILE = [67, 63, 60, 59, 59, 60, 74, 86, 95, 96, 96, 95, 95, 95, 93, 94, 99, 100, 100, 96, 91, 83, 73, 63]


def fmt_batch(type_name, scenarios):
    out = ["{", '  "version": "1.0",', f'  "type": "{type_name}",', '  "is_batch": true,', '  "attributes": {},', '  "data": [']
    for si, sc in enumerate(scenarios):
        out.append("    {")
        comps = list(sc.items())
        for ci, (comp, rows) in enumerate(comps):
            out.append(f'      "{comp}": [')
            for ri, row in enumerate(rows):
                body = ", ".join(f'"{k}": {json.dumps(v)}' for k, v in row.items())
                out.append("        {" + body + "}" + ("," if ri < len(rows) - 1 else ""))
            out.append("      ]" + ("," if ci < len(comps) - 1 else ""))
        out.append("    }" + ("," if si < len(scenarios) - 1 else ""))
    out += ["  ]", "}"]
    return "\n".join(out) + "\n"


def main():
    case_path, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    c0 = load_case(case_path)
    bus0, gen0 = c0["bus"], c0["gen"]
    slack = int(bus0[bus0[:, 1] == 3][0, 0])
    i_slack = int(np.where(bus0[:, 0] == slack)[0][0])
    out_dir.mkdir(parents=True, exist_ok=True)

    # base input (identical to the ieee118 case) and its single-scenario output
    base_mod.sys.argv = ["make_ieee118.py", str(case_path), str(out_dir)]
    base_mod.main()
    for f in ("input.json.license", "sym_output.json.license", "params.json.license"):
        (out_dir / f).unlink(missing_ok=True)  # the repo now uses a central license text (#1727)

    upd, outs, report = [], [], {"profile_percent_of_peak": PROFILE, "hours": []}
    for h, pct in enumerate(PROFILE):
        a = pct / 100.0
        c = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in c0.items()}
        c["bus"][:, 2] *= a; c["bus"][:, 3] *= a
        notslack = c["gen"][:, 0] != slack
        c["gen"][notslack, 1] *= a
        v, n_it = solve_matpower_nr(c)
        ang = np.angle(v) - np.angle(v[i_slack])
        loads = [{"id": 20000 + int(b[0]), "p_specified": float(b[2] * 1e6), "q_specified": float(b[3] * 1e6)}
                 for b in c["bus"] if b[2] != 0 or b[3] != 0]
        gens = [{"id": 30000 + int(g[0]), "p_specified": float(g[1] * 1e6)} for g in c["gen"] if int(g[0]) != slack]
        upd.append({"sym_load": loads, "sym_gen": gens})
        outs.append({"node": [{"id": int(b[0]), "u_pu": float(abs(v[i])), "u_angle": float(ang[i])} for i, b in enumerate(c["bus"])]})
        rec = {"hour": h, "factor": a, "reference_nr_iterations": n_it, "vm_min": float(np.abs(v).min()), "vm_max": float(np.abs(v).max())}
        try:
            import pandapower as pp
            from pandapower.converter.pypower.from_ppc import from_ppc
            net = from_ppc({"version": "2", "baseMVA": c["baseMVA"], "bus": c["bus"].copy(), "gen": c["gen"].copy(),
                            "branch": c["branch"].copy()}, f_hz=60, validate_conversion=False)
            pp.runpp(net, algorithm="nr", init="flat", tolerance_mva=1e-10, enforce_q_lims=False, calculate_voltage_angles=True)
            va = np.deg2rad(net.res_bus.va_degree.to_numpy()); va -= va[i_slack]
            rec["pandapower_max_abs_vm_diff"] = float(np.max(np.abs(np.abs(v) - net.res_bus.vm_pu.to_numpy())))
            rec["pandapower_max_abs_va_diff_rad"] = float(np.max(np.abs(ang - va)))
        except Exception as e:  # noqa: BLE001
            rec["pandapower_error"] = repr(e)
        report["hours"].append(rec)

    (out_dir / "update_batch.json").write_text(fmt_batch("update", upd), encoding="utf-8", newline="\n")
    (out_dir / "sym_output_batch.json").write_text(fmt_batch("sym_output", outs), encoding="utf-8", newline="\n")

    # PGM itself on the batch
    try:
        from power_grid_model import PowerGridModel, CalculationMethod
        from power_grid_model.utils import json_deserialize_from_file
        inp = json_deserialize_from_file(out_dir / "input.json")
        upd_d = json_deserialize_from_file(out_dir / "update_batch.json")
        m = PowerGridModel(inp)
        res = m.calculate_power_flow(update_data=upd_d, calculation_method=CalculationMethod.newton_raphson,
                                     error_tolerance=1e-12, max_iterations=50)
        ref_u = np.array([[r["u_pu"] for r in o["node"]] for o in outs])
        ref_a = np.array([[r["u_angle"] for r in o["node"]] for o in outs])
        ids = [r["id"] for r in outs[0]["node"]]
        order = np.argsort(res["node"]["id"][0]); pos = {int(i): k for k, i in enumerate(res["node"]["id"][0])}
        sel = [pos[i] for i in ids]
        report["pgm_max_abs_u_pu_diff"] = float(np.max(np.abs(res["node"]["u_pu"][:, sel] - ref_u)))
        report["pgm_max_abs_u_angle_diff"] = float(np.max(np.abs(res["node"]["u_angle"][:, sel] - ref_a)))
    except Exception as e:  # noqa: BLE001
        report["pgm_error"] = repr(e)
    report["max_pandapower_vm_diff"] = max(h.get("pandapower_max_abs_vm_diff", np.nan) for h in report["hours"])
    report["max_pandapower_va_diff_rad"] = max(h.get("pandapower_max_abs_va_diff_rad", np.nan) for h in report["hours"])
    (out_dir / "check_report_ts.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "hours"}, indent=1))
    print("hours:", [(h["hour"], h["reference_nr_iterations"], round(h["vm_min"], 4), round(h["vm_max"], 4)) for h in report["hours"]][:6], "...")


if __name__ == "__main__":
    main()
