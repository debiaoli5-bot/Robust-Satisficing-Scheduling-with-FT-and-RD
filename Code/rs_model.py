"""Code for solving the RS-MILP model."""

import gurobipy as grb
import pandas as pd
import numpy as np

class ExcelProcessor:
    def __init__(self, file_path):
        self.file_path = file_path
        self.data = None

    def read_excel(self):
        self.data = pd.read_excel(self.file_path)

    def rs_model(self, setup_duration, release_dates, processing_columns, processing_upper, target, kappa_upper, solver_params=None):
        # Input data; vectors and sample matrices exclude the dummy job.
        job_type = self.data["board"].tolist()
        n = len(job_type)
        job_type = [object()] + job_type
        release_date = [0] + list(release_dates)
        p = self.data[processing_columns].to_numpy(dtype=float)
        p = np.vstack([np.zeros_like(p[0]), p])
        p = np.column_stack([np.zeros(n + 1), p])
        mu = [0] + list(processing_upper)  # Processing-time support upper bounds.
        sample_cnt = len(processing_columns)
        tau = target  # Satisficing target supplied by the caller.
        M = kappa_upper  # Upper bound used to linearize kappa*x.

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

        setup_dimension = list((i - 1, i) for i in range(1, n + 1))

        z_dimension = list()

        for i in range(0, n):
            for j in range(0, n + 1):
                for k in range(1, n + 1):
                    z_dimension.append((i, j, i + 1, k))

        lambda_dimension = list((i, m) for i in range(1, n + 1) for m in range(1, sample_cnt + 1))

        v_dimension = list()

        for i in range(1, n + 1):
            for j in range(1, n + 2):
                for m in range(1, sample_cnt + 1):
                    v_dimension.append((i, j, m))

        model = grb.Model()

        # Decision and reformulation variables.
        x = model.addVars(x_dimension, vtype="B", name="x")  # x[i,j]=1 if job j occupies position i.
        z = model.addVars(z_dimension, vtype="B", name="z")  # Product of assignments at adjacent positions.
        kappa = model.addVar(lb=0, vtype="C", name="kappa")  # Nonnegative fragility parameter.
        theta = model.addVars(range(1, sample_cnt + 1), name="theta")  # Scenario cost epigraphs.
        s = model.addVars(setup_dimension, vtype="C", name="s")  # Setup time before the job in position i.
        lambd = model.addVars(lambda_dimension, vtype="C", name="lambd")  # Scenario-specific interval-cover dual variables.
        v = model.addVars(v_dimension, vtype="C", name="v")  # Interval epigraph variables.
        y = model.addVars(x_dimension, lb=0, name="y")  # Product kappa*x used in the RS linearization.

        # Model constraints.
        model.addConstrs(x.sum('*', j) == 1 for j in range(0, n + 1))
        model.addConstrs(x.sum(i, '*') == 1 for i in range(0, n + 1))
        model.addConstr(x[(0, 0)] == 1)
        model.addConstrs(z[(i, l, k, j)] <= x[(i, l)] for (i, l, k, j) in z_dimension)
        model.addConstrs(z[(i, l, k, j)] <= x[(k, j)] for (i, l, k, j) in z_dimension)
        model.addConstrs(z[(i, l, k, j)] >= x[(i, l)] + x[(k, j)] - 1 for (i, l, k, j) in z_dimension)
        model.addConstrs(
            s[(i - 1, i)] == grb.quicksum(z[(i - 1, l, i, j)] * setup_time[l][j] for l in range(0, n + 1) for j in
                                          range(1, n + 1)) for i in range(1, n + 1))
        model.addConstr((1 / sample_cnt) * theta.sum('*') <= tau - grb.quicksum(
            s[(i - 1, i)] for i in range(1, n + 1)))
        model.addConstrs(theta[m] >= lambd.sum('*', m) for m in range(1, sample_cnt + 1))
        model.addConstrs(grb.quicksum(lambd[(i, m)] for i in range(k, min(j + 1, n + 1))) >= grb.quicksum(
            v[(i, j, m)] for i in range(k, min(j + 1, n + 1)))
                         for k in range(1, n + 1) for j in range(k, n + 2) for m in range(1, sample_cnt + 1))
        model.addConstrs(
            v[(i, j, m)] >= grb.quicksum((j - i + 1) * x[(i - 1, q)] * mu[q] - y[(i - 1, q)] * (mu[q] - p[(q, m)])
                                         - release_date[q] * (x[(i, q)] - x[(i - 1, q)]) * (j - i) for q in range(0, n + 1)) + s[
                (i - 2, i - 1)] * (j - i + 1)
            for i in range(2, n + 1) for j in range(i, n + 2) for m in range(1, sample_cnt + 1))
        model.addConstrs(
            v[(i, j, m)] >= grb.quicksum((j - i + 1) * x[(i - 1, q)] * p[(q, m)] - release_date[q] * (x[(i, q)] - x[(i - 1, q)]) * (j - i)
                                                       for q in range(0, n + 1)) + s[(i - 2, i - 1)] * (j - i + 1)
            for i in range(2, n + 1) for j in range(i, n + 2) for m in range(1, sample_cnt + 1))
        model.addConstrs(
            v[(1, j, m)] >= grb.quicksum(
                x[(n, q)] * mu[q] - y[(n, q)] * (mu[q] - p[(q, m)]) - release_date[q] * x[(1, q)] * (j - 1)
                for q in range(0, n + 1))
            for j in range(1, n + 2) for m in range(1, sample_cnt + 1))
        model.addConstrs(
            v[(1, j, m)] >= grb.quicksum(x[(n, q)] * p[(q, m)] - release_date[q] * x[(1, q)] * (j - 1)
                                         for q in range(0, n + 1)) for j in range(1, n + 2) for m in
            range(1, sample_cnt + 1))
        model.addConstrs(y[(i, j)] >= kappa - M * (1 - x[(i, j)]) for (i, j) in x_dimension)
        model.addConstrs(y[(i, j)] <= kappa for (i, j) in x_dimension)
        model.addConstrs(y[(i, j)] <= M * x[(i, j)] for (i, j) in x_dimension)

        # Objective and optimization.

        model.setObjective(kappa, grb.GRB.MINIMIZE)
        # Solver controls are supplied by the caller.
        for parameter, value in (solver_params or {}).items():
            model.setParam(parameter, value)
        model.update()
        model.optimize()
        return model, x
