"""Minimal parser for MATPOWER version 2 case files (bus, gen, branch matrices only)."""
import re
import numpy as np


def load_case(path):
    txt = open(path, encoding="utf-8").read()
    out = {}
    m = re.search(r"mpc\.baseMVA\s*=\s*([0-9.]+)", txt)
    out["baseMVA"] = float(m.group(1))
    for name in ("bus", "gen", "branch"):
        m = re.search(rf"mpc\.{name}\s*=\s*\[(.*?)\];", txt, re.S)
        rows = []
        for line in m.group(1).splitlines():
            line = line.split("%")[0].strip().rstrip(";").strip()
            if line:
                rows.append([float(x) for x in line.split()])
        out[name] = np.array(rows)
    return out
