"""Reference IEEE 118 solution with MATPOWER generator Q limits (QMAX/QMIN), for checking PV/PQ switching (issue #1738).

Outer loop around the same polar Newton-Raphson as make_ieee118.py: a PV generator outside [Qmin, Qmax] becomes PQ at
that limit; a PQ generator at Qmin with V below its setpoint, or at Qmax with V above it, returns to PV. Repeats until
nothing changes. Generators on one bus are lumped (limits summed), as MATPOWER does.

Usage: python qlim_reference.py <case118.m>
"""
import json
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from make_ieee118 import make_ybus
from parse_matpower import load_case

c = load_case(sys.argv[1])
bus, gen, base = c["bus"], c["gen"], c["baseMVA"]
y, idx = make_ybus(c)
n = len(bus)
slack = int(np.where(bus[:, 1] == 3)[0][0])
pd = -(bus[:, 2] + 1j * bus[:, 3]) / base
pg = np.zeros(n); vset = np.ones(n); qmax = np.zeros(n); qmin = np.zeros(n); isg = np.zeros(n, bool)
for g in gen:
    i = idx[int(g[0])]
    pg[i] += g[1] / base; vset[i] = g[5]; qmax[i] += g[3] / base; qmin[i] += g[4] / base; isg[i] = True
pv = set(i for i in range(n) if isg[i] and i != slack)
fixq = {}


def nr(pvset, fixq):
    pvl = sorted(pvset)
    pq = [i for i in range(n) if i not in pvset and i != slack]
    v = np.ones(n, complex); v[slack] = vset[slack]
    for i in pvl:
        v[i] = vset[i]
    s = pd + pg.astype(complex)
    for i, q in fixq.items():
        s[i] += 1j * q
    pvpq = np.r_[pvl, pq].astype(int); pq = np.array(pq, int)
    for _ in range(40):
        mis = v * np.conj(y @ v) - s
        f = np.r_[mis[pvpq].real, mis[pq].imag]
        if np.abs(f).max() < 1e-12:
            break
        ib = y @ v; dv = sp.diags(v); vn = sp.diags(v / np.abs(v))
        dsva = 1j * dv @ np.conj(sp.diags(ib) - y @ dv)
        dsvm = dv @ np.conj(y @ vn) + np.conj(sp.diags(ib)) @ vn
        j = sp.vstack([sp.hstack([dsva.real[pvpq][:, pvpq], dsvm.real[pvpq][:, pq]]),
                       sp.hstack([dsva.imag[pq][:, pvpq], dsvm.imag[pq][:, pq]])]).tocsc()
        dx = spla.spsolve(j, -f)
        va = np.angle(v); vm = np.abs(v)
        va[pvpq] += dx[:len(pvpq)]; vm[pq] += dx[len(pvpq):]
        v = vm * np.exp(1j * va)
    else:
        raise RuntimeError("Newton-Raphson did not converge")
    qinj = (v * np.conj(y @ v)).imag - pd.imag  # generator Q at each bus
    return v, qinj


for outer in range(50):
    v, qg = nr(pv, fixq)
    changed = False
    for i in list(pv):
        if qg[i] > qmax[i] + 1e-9:
            pv.discard(i); fixq[i] = qmax[i]; changed = True
        elif qg[i] < qmin[i] - 1e-9:
            pv.discard(i); fixq[i] = qmin[i]; changed = True
    for i in list(fixq):
        vm = abs(v[i])
        if (fixq[i] == qmin[i] and vm < vset[i] - 1e-9) or (fixq[i] == qmax[i] and vm > vset[i] + 1e-9):
            del fixq[i]; pv.add(i); changed = True
    if not changed:
        break

report = {"outer_iterations": outer + 1, "buses_at_limit": sorted(int(bus[i, 0]) for i in fixq)}
for num in (1, 74, 85):
    i = idx[num]
    report[f"bus{num}"] = {"q_mvar": float(qg[i] * base), "u_pu": float(abs(v[i])), "voltage_controlled": i in pv}
print(json.dumps(report, indent=1))
