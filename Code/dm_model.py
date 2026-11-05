"""Code for solving the DM-SMSP model."""

import gurobipy as grb
import pandas as pd
import numpy as np

class ExcelProcessor:
    def __init__(self, file_path):
        self.file_path = file_path
        self.data = None

    def read_excel(self):
        self.data = pd.read_excel(self.file_path)

    def dm_model(self, setup_duration, release_mean, processing_columns, solver_params=None):
        # Input data; vectors and sample matrices exclude the dummy job.
        job_type = self.data["board"].tolist()
        n = len(job_type)
        job_type = [object()] + job_type
        release_date = [0] + list(release_mean)
        p = [0] + self.data[processing_columns].mean(axis=1).tolist()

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

        setup_dimension = list((i-1, i) for i in range(1, n + 1))

        z_dimension = list()

        for i in range(0, n):
            for j in range(0, n + 1):
                for k in range(1, n + 1):
                    z_dimension.append((i, j, i + 1, k))

        model = grb.Model()

        # Decision and reformulation variables.
        obj = model.addVar(name="obj")  # Objective value.
        x = model.addVars(x_dimension, vtype="B", name="x")  # x[i,j]=1 if job j occupies position i.
        w = model.addVars(range(1, n + 1), vtype="C", name="w")  # Waiting time before setup at position i.
        s = model.addVars(setup_dimension, vtype="C", name="s")  # Setup time before the job in position i.
        z = model.addVars(z_dimension, vtype="B", name="z")  # Product of assignments at adjacent positions.

        # Model constraints.
        model.addConstrs(w[i] >= grb.quicksum(
            release_date[j] * x[(i - 1, j)] - release_date[j] * x[(i, j)] +
            p[j] * x[(i - 1, j)] for j in range(0, n + 1)) + grb.quicksum(
            z[(i - 2, l, i - 1, j)] * setup_time[l][j] for l in range(0, n + 1) for j in
            range(1, n + 1)) + w[i - 1] for i in range(2, n + 1))
        model.addConstrs(w[i] >= 0 for i in range(2, n + 1))
        model.addConstr(w[1] == 0)
        model.addConstrs(x.sum('*', j) == 1 for j in range(0, n + 1))
        model.addConstrs(x.sum(i, '*') == 1 for i in range(0, n + 1))
        model.addConstr(x[(0, 0)] == 1)
        model.addConstrs(z[(i, l, k, j)] <= x[(i, l)] for (i, l, k, j) in z_dimension)
        model.addConstrs(z[(i, l, k, j)] <= x[(k, j)] for (i, l, k, j) in z_dimension)
        model.addConstrs(z[(i, l, k, j)] >= x[(i, l)] + x[(k, j)] - 1 for (i, l, k, j) in z_dimension)
        model.addConstrs(
            s[(i - 1, i)] == grb.quicksum(z[(i - 1, l, i, j)] * setup_time[l][j] for l in range(0, n + 1) for j in
                                          range(1, n + 1)) for i in range(1, n + 1))
        model.addConstr(obj ==
                        grb.quicksum(w[i] for i in range(1, n + 1)) + grb.quicksum(
            p[j] for j in range(1, n + 1)) + grb.quicksum(
            s[(i - 1, i)] for i in range(1, n + 1)))

        # Objective and optimization.

        model.setObjective(obj, grb.GRB.MINIMIZE)
        # Solver controls are supplied by the caller.
        for parameter, value in (solver_params or {}).items():
            model.setParam(parameter, value)
        model.update()
        model.optimize()
        return model, x
