"""Code for solving the SAA-SMSP model."""

import gurobipy as grb
import pandas as pd
import numpy as np

class ExcelProcessor:
    def __init__(self, file_path):
        self.file_path = file_path
        self.data = None

    def read_excel(self):
        self.data = pd.read_excel(self.file_path)

    def saa_model(self, setup_duration, release_samples, processing_columns, solver_params=None):
        # Input data; vectors and sample matrices exclude the dummy job.
        job_type = self.data["board"].tolist()
        n = len(job_type)
        job_type = [object()] + job_type
        p = self.data[processing_columns].to_numpy(dtype=float)
        p = np.vstack([np.zeros_like(p[0]), p])
        release_date = np.asarray(release_samples, dtype=float)
        release_date = np.vstack([np.zeros_like(release_date[0]), release_date])
        sample_cnt = len(processing_columns)

        # Same-family setup is zero; the dummy has its own family.
        setup_time = np.ones((n + 1, n + 1))
        for i in range(n + 1):
            for j in range(n + 1):
                if job_type[i] == job_type[j]:
                    setup_time[i][j] = 0
                else:
                    setup_time[i][j] = setup_duration

        # Variable indices.
        x_dimension = list((i, j) for i in range(0, n + 1) for j in range(0, n + 1))

        sample_dimension = list((i, m) for i in range(1, n + 1) for m in range(0, sample_cnt))

        sample_dimension_2 = list((i, m) for i in range(2, n + 1) for m in range(0, sample_cnt))

        sample_dimension_3 = list((i, m) for i in range(0, n + 1) for m in range(0, sample_cnt))

        setup_dimension = list((i-1, i, m) for i in range(1, n + 1) for m in range(0, sample_cnt))

        z_dimension = list()

        for i in range(0, n):
            for j in range(0, n + 1):
                for k in range(1, n + 1):
                    z_dimension.append((i, j, i + 1, k))

        model = grb.Model()

        # Decision and reformulation variables.
        obj = model.addVar(name="obj")  # Objective value.
        x = model.addVars(x_dimension, vtype="B", name="x")  # x[i,j]=1 if job j occupies position i.
        w = model.addVars(sample_dimension, vtype="C", name="w")  # Scenario-dependent waiting time before setup at position i.
        s = model.addVars(setup_dimension, vtype="C", name="s")  # Setup time before the job in position i.
        z = model.addVars(z_dimension, vtype="B", name="z")  # Product of assignments at adjacent positions.

        # Model constraints.
        model.addConstrs(w[(i, m)] >= grb.quicksum(
            release_date[(j, m)] * x[(i - 1, j)] - release_date[(j, m)] * x[(i, j)] +
            p[(j, m)] * x[(i - 1, j)] for j in range(0, n + 1)) + grb.quicksum(
            z[(i - 2, l, i - 1, j)] * setup_time[l][j] for l in range(0, n + 1) for j in
            range(1, n + 1)) + w[(i - 1, m)] for (i, m) in sample_dimension_2)
        model.addConstrs(w[(i, m)] >= 0 for (i, m) in sample_dimension_2)
        model.addConstrs(w[(1, m)] == 0 for m in range(0, sample_cnt))
        model.addConstrs(x.sum('*', j) == 1 for j in range(0, n + 1))
        model.addConstrs(x.sum(i, '*') == 1 for i in range(0, n + 1))
        model.addConstr(x[(0, 0)] == 1)
        model.addConstrs(z[(i, l, k, j)] <= x[(i, l)] for (i, l, k, j) in z_dimension)
        model.addConstrs(z[(i, l, k, j)] <= x[(k, j)] for (i, l, k, j) in z_dimension)
        model.addConstrs(z[(i, l, k, j)] >= x[(i, l)] + x[(k, j)] - 1 for (i, l, k, j) in z_dimension)
        model.addConstrs(
            s[(i - 1, i, m)] == grb.quicksum(z[(i - 1, l, i, j)] * setup_time[l][j] for l in range(0, n + 1) for j in
                                             range(1, n + 1)) for i in range(1, n + 1) for m in range(0, sample_cnt))
        model.addConstr(obj == (1 / sample_cnt) * (
                grb.quicksum(w[(i, m)] for (i, m) in sample_dimension) + grb.quicksum(
            p[(j, m)] for (j, m) in sample_dimension_3) + grb.quicksum(
            s[(i - 1, i, m)] for i in range(1, n + 1) for m in range(0, sample_cnt))))

        # Objective and optimization.

        model.setObjective(obj, grb.GRB.MINIMIZE)
        # Solver controls are supplied by the caller.
        for parameter, value in (solver_params or {}).items():
            model.setParam(parameter, value)
        model.update()
        model.optimize()
        return model, x
