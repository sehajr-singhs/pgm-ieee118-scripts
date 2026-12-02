"""Run Power Grid Model on a generated IEEE 118 case and compare with the expected output.

Usage:
    python check_pgm.py <case_dir>                 # single calculation (input.json + sym_output.json)
    python check_pgm.py <case_dir> --batch         # time series (input.json + update_batch.json + sym_output_batch.json)
"""
import json
import sys
from pathlib import Path

import numpy as np
from power_grid_model import CalculationMethod, PowerGridModel
from power_grid_model.utils import json_deserialize_from_file

d = Path(sys.argv[1])
batch = "--batch" in sys.argv
inp = json_deserialize_from_file(d / "input.json")
model = PowerGridModel(inp)
if batch:
    upd = json_deserialize_from_file(d / "update_batch.json")
    res = model.calculate_power_flow(update_data=upd, calculation_method=CalculationMethod.newton_raphson,
                                     error_tolerance=1e-12, max_iterations=50)
    ref = json.load(open(d / "sym_output_batch.json"))["data"]
    ids = list(res["node"]["id"][0])
    du = da = 0.0
    for h, o in enumerate(ref):
        for n in o["node"]:
            k = ids.index(n["id"])
            du = max(du, abs(res["node"]["u_pu"][h, k] - n["u_pu"]))
            da = max(da, abs(res["node"]["u_angle"][h, k] - n["u_angle"]))
    print(json.dumps({"scenarios": len(ref), "max_abs_u_pu_diff": du, "max_abs_u_angle_diff_rad": da}, indent=1))
else:
    res = model.calculate_power_flow(calculation_method=CalculationMethod.newton_raphson, error_tolerance=1e-12,
                                     max_iterations=50)
    ref = {n["id"]: n for n in json.load(open(d / "sym_output.json"))["data"]["node"]}
    du = max(abs(u - ref[int(i)]["u_pu"]) for i, u in zip(res["node"]["id"], res["node"]["u_pu"]))
    da = max(abs(a - ref[int(i)]["u_angle"]) for i, a in zip(res["node"]["id"], res["node"]["u_angle"]))
    print(json.dumps({"max_abs_u_pu_diff": float(du), "max_abs_u_angle_diff_rad": float(da)}, indent=1))
