"""Build the IEEE 118-bus PGM validation case from MATPOWER 8.1 case118.m.

Conversion follows tests/data/power_flow/ieee14 and matpower-case300 in the PGM repo:
all nodes at 100 kV (impedance base 100 ohm on 100 MVA), every branch as generic_branch,
PV generators as sym_gen + voltage_regulator, slack as a stiff source, fixed shunts as shunt.

Expected output: an independent polar Newton-Raphson on the MATPOWER bus admittance matrix
(MATPOWER makeYbus branch model, slack bus formulation, flat start, no Q limits), solved to
1e-13, then cross-checked against pandapower's case118 and against the rounded voltages stored
in case118.m. All checks go to check_report.json.

Usage: python make_ieee118.py <case118.m> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

sys.path.insert(0, str(Path(__file__).parent))
from parse_matpower import load_case  # noqa: E402

U_NODE = 100e3
LICENSE = ("SPDX-FileCopyrightText: Contributors to the Power Grid Model project <powergridmodel@lfenergy.org>\n"
           "\nSPDX-License-Identifier: MPL-2.0\n")


def fmt_json(type_name, data):
    lines = ["{", '  "version": "1.0",', f'  "type": "{type_name}",', '  "is_batch": false,',
             '  "attributes": {},', '  "data": {']
    comps = list(data.items())
    for ci, (comp, rows) in enumerate(comps):
        lines.append(f'    "{comp}": [')
        for ri, row in enumerate(rows):
            body = ", ".join(f'"{k}": {json.dumps(v)}' for k, v in row.items())
            lines.append("      {" + body + "}" + ("," if ri < len(rows) - 1 else ""))
        lines.append("    ]" + ("," if ci < len(comps) - 1 else ""))
    lines += ["  }", "}"]
    return "\n".join(lines) + "\n"


def num(x):
    x = float(x)
    return int(x) if x.is_integer() and abs(x) < 1e15 else x


def make_ybus(c):
    bus, br = c["bus"], c["branch"]
    base = c["baseMVA"]
    idx = {int(b): i for i, b in enumerate(bus[:, 0])}
    n = len(bus)
    on = br[:, 10] == 1
    r, x, b = br[on, 2], br[on, 3], br[on, 4]
    tap = np.where(br[on, 8] == 0, 1.0, br[on, 8]) * np.exp(1j * np.deg2rad(br[on, 9]))
    ys = 1 / (r + 1j * x)
    ytt = ys + 1j * b / 2
    yff = ytt / (tap * np.conj(tap))
    yft = -ys / np.conj(tap)
    ytf = -ys / tap
    f = np.array([idx[int(v)] for v in br[on, 0]])
    t = np.array([idx[int(v)] for v in br[on, 1]])
    ysh = (bus[:, 4] + 1j * bus[:, 5]) / base
    y = sp.csr_matrix((np.r_[yff, ytt, yft, ytf], (np.r_[f, t, f, t], np.r_[f, t, t, f])), shape=(n, n))
    return (y + sp.diags(ysh)).tocsr(), idx


def solve_matpower_nr(c, tol=1e-13, max_it=30):
    bus, gen = c["bus"], c["gen"]
    base = c["baseMVA"]
    y, idx = make_ybus(c)
    n = len(bus)
    sbus = -(bus[:, 2] + 1j * bus[:, 3]) / base
    v0 = np.ones(n, complex)
    gon = gen[:, 7] == 1
    for g in gen[gon]:
        i = idx[int(g[0])]
        sbus[i] += (g[1] + 1j * g[2]) / base
        if bus[i, 1] in (2, 3):
            v0[i] = g[5]
    ref = np.where(bus[:, 1] == 3)[0]
    pv = np.where(bus[:, 1] == 2)[0]
    pq = np.where(bus[:, 1] == 1)[0]
    pvpq = np.r_[pv, pq]
    v = v0.copy()  # flat start: magnitudes 1 except PV/ref setpoints, all angles 0
    for it in range(1, max_it + 1):
        mis = v * np.conj(y @ v) - sbus
        fvec = np.r_[mis[pvpq].real, mis[pq].imag]
        if np.max(np.abs(fvec)) < tol:
            return v, it - 1
        ib = y @ v
        dv = sp.diags(v)
        dsva = 1j * dv @ np.conj(sp.diags(ib) - y @ dv)
        dsvm = dv @ np.conj(y @ sp.diags(v / np.abs(v))) + np.conj(sp.diags(ib)) @ sp.diags(v / np.abs(v))
        j = sp.vstack([sp.hstack([dsva.real[pvpq][:, pvpq], dsvm.real[pvpq][:, pq]]),
                       sp.hstack([dsva.imag[pq][:, pvpq], dsvm.imag[pq][:, pq]])]).tocsc()
        dx = spla.spsolve(j, -fvec)
        va = np.angle(v)
        vm = np.abs(v)
        va[pvpq] += dx[:len(pvpq)]
        vm[pq] += dx[len(pvpq):]
        v = vm * np.exp(1j * va)
    raise RuntimeError("no convergence")


def main():
    case_path, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    c = load_case(case_path)
    bus, gen, br = c["bus"], c["gen"], c["branch"]
    base = c["baseMVA"] * 1e6
    zbase = U_NODE ** 2 / base  # 100 ohm
    nodes = [{"id": int(b[0]), "u_rated": U_NODE} for b in bus]
    branches = []
    n_line = n_trafo = 0
    for b in br:
        if b[8] != 0:  # MATPOWER TAP != 0 marks a transformer: ids 11001, 11002, ...
            n_trafo += 1; bid = 11000 + n_trafo
        else:  # lines: ids 10001, 10002, ...
            n_line += 1; bid = 10000 + n_line
        branches.append({"id": bid, "from_node": int(b[0]), "to_node": int(b[1]),
                         "from_status": int(b[10]), "to_status": int(b[10]),
                         "r1": num(round(b[2] * zbase, 12)), "x1": num(round(b[3] * zbase, 12)), "g1": 0.0,
                         "b1": num(round(b[4] / zbase, 15)), "k": float(b[8]) if b[8] != 0 else 1.0,
                         "theta": float(np.deg2rad(b[9]))})
    loads = [{"id": 20000 + int(b[0]), "node": int(b[0]), "status": 1, "type": 0,
              "p_specified": float(b[2] * 1e6), "q_specified": float(b[3] * 1e6)}
             for b in bus if b[2] != 0 or b[3] != 0]
    slack = int(bus[bus[:, 1] == 3][0, 0])
    gens, regs, source = [], [], []
    for g in gen:
        bnum = int(g[0])
        if bnum == slack:
            source.append({"id": 60000 + bnum, "node": bnum, "status": int(g[7]), "u_ref": float(g[5]),
                           "sk": 1e40, "rx_ratio": 0.1, "z01_ratio": 1.0})
            continue
        gens.append({"id": 30000 + bnum, "node": bnum, "status": int(g[7]), "type": 0,
                     "p_specified": float(g[1] * 1e6), "q_specified": float(g[2] * 1e6)})
        regs.append({"id": 40000 + bnum, "regulated_object": 30000 + bnum, "status": 1, "u_ref": float(g[5])})
    shunts = [{"id": 50000 + int(b[0]), "node": int(b[0]), "status": 1,
               "g1": float(b[4] / c["baseMVA"] / zbase), "b1": float(b[5] / c["baseMVA"] / zbase),
               "g0": float(b[4] / c["baseMVA"] / zbase), "b0": float(b[5] / c["baseMVA"] / zbase)}
              for b in bus if b[4] != 0 or b[5] != 0]
    data = {"node": nodes, "generic_branch": branches, "sym_load": loads, "sym_gen": gens,
            "voltage_regulator": regs, "shunt": shunts, "source": source}

    # reference solution, angles relative to the slack bus
    v, n_it = solve_matpower_nr(c)
    i_slack = int(np.where(bus[:, 0] == slack)[0][0])
    ang = np.angle(v) - np.angle(v[i_slack])
    out = {"node": [{"id": int(b[0]), "u_pu": float(abs(v[i])), "u_angle": float(ang[i])}
                    for i, b in enumerate(bus)]}

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "input.json").write_text(fmt_json("input", data), encoding="utf-8", newline="\n")
    (out_dir / "sym_output.json").write_text(fmt_json("sym_output", out), encoding="utf-8", newline="\n")
    params = '{\n  "calculation_method": ["newton_raphson"],\n  "rtol": 1e-8,\n  "atol": 1e-8\n}\n'
    (out_dir / "params.json").write_text(params, encoding="utf-8", newline="\n")

    # cross-checks
    report = {"reference_nr_iterations": n_it,
              "max_mismatch_note": "solved to max |mismatch| < 1e-13 p.u."}
    vm_case = bus[:, 7]
    va_case = np.deg2rad(bus[:, 8] - bus[i_slack, 8])
    report["vs_case118_stored_rounded"] = {
        "max_abs_vm_diff": float(np.max(np.abs(np.abs(v) - vm_case))),
        "max_abs_va_diff_deg": float(np.rad2deg(np.max(np.abs(ang - va_case))))}
    try:
        import pandapower as pp
        import pandapower.networks as pn
        from pandapower.converter.pypower.from_ppc import from_ppc
        # pandapower's own MATPOWER conversion of exactly this case file
        ppc = {"version": "2", "baseMVA": c["baseMVA"], "bus": c["bus"].copy(), "gen": c["gen"].copy(),
               "branch": c["branch"].copy()}
        net = from_ppc(ppc, f_hz=60, validate_conversion=False)
        pp.runpp(net, algorithm="nr", init="flat", tolerance_mva=1e-10, enforce_q_lims=False,
                 calculate_voltage_angles=True)
        rb = net.res_bus
        # pandapower bus index order follows the MATPOWER bus order
        vm_pp = rb.vm_pu.to_numpy()
        va_pp = np.deg2rad(rb.va_degree.to_numpy())
        va_pp = va_pp - va_pp[i_slack]
        report["vs_pandapower"] = {"pandapower_version": pp.__version__,
                                   "max_abs_vm_diff": float(np.max(np.abs(np.abs(v) - vm_pp))),
                                   "max_abs_va_diff_rad": float(np.max(np.abs(ang - va_pp)))}
    except Exception as e:  # noqa: BLE001
        report["vs_pandapower"] = {"error": repr(e)}
    (out_dir / "check_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
