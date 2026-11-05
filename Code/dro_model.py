"""Code for solving the CVaR-based DRO-MILP model."""

import gurobipy as grb
import pandas as pd
import numpy as np

class ExcelProcessor:
    def __init__(self, file_path):
        self.file_path = file_path
        self.data = None

    def read_excel(self):
        self.data = pd.read_excel(self.file_path)

    def dro_model(self, setup_duration, release_lower, release_upper, confidence, dual_lower, dual_upper, nonnegative_dual_upper, solver_params=None):
        # Input data; vectors and sample matrices exclude the dummy job.
        job_type = self.data["board"].tolist()
        n = len(job_type)
        job_type = [object()] + job_type
        mu = [0] + self.data["value_mean"].tolist()
        zeta = [0] + self.data["value_mad"].tolist()
        process_time_lower = [0] + self.data["value_min"].tolist()
        process_time_upper = [0] + self.data["value_max"].tolist()
        r_lower = [0] + list(release_lower)
        r_upper = [0] + list(release_upper)
        tau = confidence  # CVaR confidence level supplied by the caller.
        v_l = [0] + list(dual_lower)
        v_u = [0] + list(dual_upper)
        positive_bound = [0] + list(nonnegative_dual_upper)  # Position-indexed dual bounds.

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

        v_hat_dimension = list((i, j) for i in range(1, n + 1) for j in range(1, n + 1))

        v_dimension = list(i for i in range(1, n + 1))

        eta_dimension = list(i for i in range(1, n + 2))

        z_dimension = list()

        for i in range(0, n):
            for j in range(0, n + 1):
                for k in range(1, n + 1):
                    z_dimension.append((i, j, i + 1, k))

        model = grb.Model()

        # Decision and reformulation variables.
        obj = model.addVar(name="obj")  # Objective value.
        x = model.addVars(x_dimension, vtype="B", name="x")  # x[i,j]=1 if job j occupies position i.
        z = model.addVars(z_dimension, vtype="B", name="z")  # Product of assignments at adjacent positions.
        kappa = model.addVars(1, name="kappa")  # CVaR threshold.

        v_0 = model.addVars(1, lb=-grb.GRB.INFINITY, name="v_0")  # Free probability-mass dual variable.

        v_hat = model.addVars(v_hat_dimension, lb=-grb.GRB.INFINITY, name="v_hat")  # Assignment-times-moment-dual product.

        u_hat = model.addVars(v_hat_dimension, lb=0, name="u_hat")  # Assignment-times-MAD-dual product.

        # Support/deviation dual products; suffix _ba denotes the zero-loss CVaR branch.

        alpha_hat = model.addVars(v_hat_dimension, lb=0, name="alpha_hat")

        beta_hat = model.addVars(v_hat_dimension, lb=0, name="beta_hat")

        gamma_hat = model.addVars(v_hat_dimension, lb=0, name="gamma_hat")

        xi_hat = model.addVars(v_hat_dimension, lb=0, name="xi_hat")

        alpha_ba_hat = model.addVars(v_hat_dimension, lb=0, name="alpha_ba_hat")

        beta_ba_hat = model.addVars(v_hat_dimension, lb=0, name="beta_ba_hat")

        gamma_ba_hat = model.addVars(v_hat_dimension, lb=0, name="gamma_ba_hat")

        xi_ba_hat = model.addVars(v_hat_dimension, lb=0, name="xi_ba_hat")
        eta = model.addVars(eta_dimension, lb=-grb.GRB.INFINITY, name="eta")  # Free interval potentials for release and setup terms.
        v = model.addVars(v_dimension, lb=-grb.GRB.INFINITY, name="v")  # Free mean-moment dual variables.
        u = model.addVars(v_dimension, lb=0, name="u")  # Nonnegative MAD-budget dual variables.

        u_u = positive_bound

        alpha = model.addVars(v_dimension, lb=0, name="alpha")

        alpha_u = positive_bound

        alpha_ba = model.addVars(v_dimension, lb=0, name="alpha_ba")

        alpha_ba_u = positive_bound

        beta = model.addVars(v_dimension, lb=0, name="beta")

        beta_u = positive_bound

        beta_ba = model.addVars(v_dimension, lb=0, name="beta_ba")

        beta_ba_u = positive_bound

        gamma = model.addVars(v_dimension, lb=0, name="gamma")

        gamma_u = positive_bound

        gamma_ba = model.addVars(v_dimension, lb=0, name="gamma_ba")

        gamma_ba_u = positive_bound

        xi = model.addVars(v_dimension, lb=0, name="xi")

        xi_u = positive_bound

        xi_ba = model.addVars(v_dimension, lb=0, name="xi_ba")

        xi_ba_u = positive_bound

        # Model constraints.
        model.addConstrs(x.sum('*', j) == 1 for j in range(0, n + 1))
        model.addConstrs(x.sum(i, '*') == 1 for i in range(0, n + 1))
        model.addConstr(x[(0, 0)] == 1)
        model.addConstr(
            v_0[0] - sum(process_time_upper) + kappa[0] >= grb.quicksum(
                z[(i, l, k, j)] * setup_time[l][j] for (i, l, k, j) in z_dimension) + grb.quicksum(
                -process_time_lower[j] * alpha_hat[(i, j)]
                + process_time_upper[j] * beta_hat[(i, j)]
                + mu[j] * (gamma_hat[(i, j)] - xi_hat[(i, j)])
                for (i, j) in v_hat_dimension)
            + eta.sum('*'))
        model.addConstr(v_0[0] >= grb.quicksum(-process_time_lower[j] * alpha_ba_hat[(i, j)]
                                               + process_time_upper[j] * beta_ba_hat[(i, j)]
                                               + mu[j] * (gamma_ba_hat[(i, j)] - xi_ba_hat[(i, j)])
                                               for (i, j) in v_hat_dimension))
        model.addConstrs(
            grb.quicksum(eta[i] for i in range(1, m + 1)) >= grb.quicksum((m - i) * r_upper[j] * x[(i - 1, j)]
                                                                          for i in range(2, min(m + 1, n + 1))
                                                                          for j in range(1, n + 1)) -
            grb.quicksum((m - i) * r_lower[k] * x[(i, k)] for i in range(2, min(m + 1, n + 1))
                         for k in range(1, n + 1)) + grb.quicksum((m - i) * z[(i - 2, l, i - 1, j)] * setup_time[l][j]
                                                                  for i in range(2, min(m + 1, n + 1))
                                                                  for l in range(0, n + 1)
                                                                  for j in range(1, n + 1)) for m in range(1, n + 2))
        model.addConstrs(
            grb.quicksum(eta[i] for i in range(o, m + 1)) >= grb.quicksum((m - i) * r_upper[j] * x[(i - 1, j)]
                                                                          for i in range(o, min(m + 1, n + 1))
                                                                          for j in range(1, n + 1)) -
            grb.quicksum((m - i) * r_lower[k] * x[(i, k)] for i in range(o, min(m + 1, n + 1))
                         for k in range(1, n + 1)) + grb.quicksum((m - i) * z[(i - 2, l, i - 1, j)] * setup_time[l][j]
                                                                  for i in range(o, min(m + 1, n + 1))
                                                                  for l in range(0, n + 1)
                                                                  for j in range(1, n + 1))
            for o in range(2, n + 2) for m in range(o, n + 2))
        model.addConstrs(z[(i, l, k, j)] <= x[(i, l)] for (i, l, k, j) in z_dimension)
        model.addConstrs(z[(i, l, k, j)] <= x[(k, j)] for (i, l, k, j) in z_dimension)
        model.addConstrs(z[(i, l, k, j)] >= x[(i, l)] + x[(k, j)] - 1 for (i, l, k, j) in z_dimension)
        model.addConstrs(v_hat[(i, j)] >= v_l[i] * x[(i, j)] for (i, j) in v_hat_dimension)
        model.addConstrs(v_hat[(i, j)] <= v_u[i] * x[(i, j)] for (i, j) in v_hat_dimension)
        model.addConstrs(v_hat[(i, j)] + v_l[i] * (1 - x[(i, j)]) <= v[i] for (i, j) in v_hat_dimension)
        model.addConstrs(v_hat[(i, j)] + v_u[i] * (1 - x[(i, j)]) >= v[i] for (i, j) in v_hat_dimension)
        model.addConstrs(u_hat[(i, j)] <= u_u[i] * x[(i, j)] for (i, j) in v_hat_dimension)
        model.addConstrs(u_hat[(i, j)] <= u[i] for (i, j) in v_hat_dimension)
        model.addConstrs(u_hat[(i, j)] + u_u[i] * (1 - x[(i, j)]) >= u[i] for (i, j) in v_hat_dimension)
        model.addConstrs(alpha_hat[(i, j)] <= alpha_u[i] * x[(i, j)] for (i, j) in v_hat_dimension)
        model.addConstrs(alpha_hat[(i, j)] <= alpha[i] for (i, j) in v_hat_dimension)
        model.addConstrs(alpha_hat[(i, j)] + alpha_u[i] * (1 - x[(i, j)]) >= alpha[i] for (i, j) in v_hat_dimension)
        model.addConstrs(beta_hat[(i, j)] <= beta_u[i] * x[(i, j)] for (i, j) in v_hat_dimension)
        model.addConstrs(beta_hat[(i, j)] <= beta[i] for (i, j) in v_hat_dimension)
        model.addConstrs(beta_hat[(i, j)] + beta_u[i] * (1 - x[(i, j)]) >= beta[i] for (i, j) in v_hat_dimension)
        model.addConstrs(gamma_hat[(i, j)] <= gamma_u[i] * x[(i, j)] for (i, j) in v_hat_dimension)
        model.addConstrs(gamma_hat[(i, j)] <= gamma[i] for (i, j) in v_hat_dimension)
        model.addConstrs(gamma_hat[(i, j)] + gamma_u[i] * (1 - x[(i, j)]) >= gamma[i] for (i, j) in v_hat_dimension)
        model.addConstrs(xi_hat[(i, j)] <= xi_u[i] * x[(i, j)] for (i, j) in v_hat_dimension)
        model.addConstrs(xi_hat[(i, j)] <= xi[i] for (i, j) in v_hat_dimension)
        model.addConstrs(xi_hat[(i, j)] + xi_u[i] * (1 - x[(i, j)]) >= xi[i] for (i, j) in v_hat_dimension)
        model.addConstrs(-alpha[i] + beta[i] + gamma[i] - xi[i] >= n - i - v[i] for i in range(1, n))
        model.addConstr(-alpha[n] + beta[n] + gamma[n] - xi[n] >= -v[n])
        model.addConstrs(-alpha_ba[i] + beta_ba[i] + gamma_ba[i] - xi_ba[i] >= -v[i] for i in range(1, n + 1))
        model.addConstrs(-gamma[i] - xi[i] >= -u[i] for i in range(1, n + 1))
        model.addConstrs(-gamma_ba[i] - xi_ba[i] >= -u[i] for i in range(1, n + 1))
        model.addConstrs(alpha_ba_hat[(i, j)] <= alpha_ba_u[i] * x[(i, j)] for (i, j) in v_hat_dimension)
        model.addConstrs(alpha_ba_hat[(i, j)] <= alpha_ba[i] for (i, j) in v_hat_dimension)
        model.addConstrs(
            alpha_ba_hat[(i, j)] + alpha_ba_u[i] * (1 - x[(i, j)]) >= alpha_ba[i] for (i, j) in v_hat_dimension)
        model.addConstrs(beta_ba_hat[(i, j)] <= beta_ba_u[i] * x[(i, j)] for (i, j) in v_hat_dimension)
        model.addConstrs(beta_ba_hat[(i, j)] <= beta_ba[i] for (i, j) in v_hat_dimension)
        model.addConstrs(
            beta_ba_hat[(i, j)] + beta_ba_u[i] * (1 - x[(i, j)]) >= beta_ba[i] for (i, j) in v_hat_dimension)
        model.addConstrs(gamma_ba_hat[(i, j)] <= gamma_ba_u[i] * x[(i, j)] for (i, j) in v_hat_dimension)
        model.addConstrs(gamma_ba_hat[(i, j)] <= gamma_ba[i] for (i, j) in v_hat_dimension)
        model.addConstrs(
            gamma_ba_hat[(i, j)] + gamma_ba_u[i] * (1 - x[(i, j)]) >= gamma_ba[i] for (i, j) in v_hat_dimension)
        model.addConstrs(xi_ba_hat[(i, j)] <= xi_ba_u[i] * x[(i, j)] for (i, j) in v_hat_dimension)
        model.addConstrs(xi_ba_hat[(i, j)] <= xi_ba[i] for (i, j) in v_hat_dimension)
        model.addConstrs(xi_ba_hat[(i, j)] + xi_ba_u[i] * (1 - x[(i, j)]) >= xi_ba[i] for (i, j) in v_hat_dimension)
        model.addConstr(obj == kappa[0] + 1 / (1 - tau) * (
            grb.quicksum(mu[j] * v_hat[(i, j)] for (i, j) in v_hat_dimension)) + 1 / (1 - tau) * (
                            grb.quicksum(zeta[j] * u_hat[(i, j)] for (i, j) in v_hat_dimension))
                        + 1 / (1 - tau) * v_0[0])

        # Objective and optimization.

        model.setObjective(obj, grb.GRB.MINIMIZE)
        # Solver controls are supplied by the caller.
        for parameter, value in (solver_params or {}).items():
            model.setParam(parameter, value)
        model.update()
        model.optimize()
        return model, x
