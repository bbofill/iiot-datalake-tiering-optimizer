"""Definició del model matemàtic d'optimització i derivades exactes."""

import numpy as np
import config_params as cp


class DataLakeModel:
    """Model biconvex per repartir dades (x_ij) i compressió (r_ij) en 3 capes."""

    def __init__(self, params=None):
        p = cp.get_params() if params is None else params
        self.N = int(p["N"])  # Nombre de particions (5)
        self.M = int(p["M"])  # Nombre de capes (3: Hot, Warm, Cold)
        self.D = np.array(p["D"], dtype=float)
        self.f = np.array(p["f"], dtype=float)
        self.T = np.array(p["T"], dtype=float)
        self.S = np.array(p["S"], dtype=float)
        self.c_stor = np.array(p["c_stor"], dtype=float)
        self.c_acc = np.array(p["c_acc"], dtype=float)
        self.L = np.array(p["L"], dtype=float)
        self.B = np.array(p["B"], dtype=float)
        self.alpha = float(p["alpha"])
        self.beta = float(p["beta"])
        self.r_max = float(p["r_max"])
        self.cost_scale = 100.0  # Escalat per estabilitzar SLSQP

    def pack(self, x, r):
        """Converteix les matrius x i r en un sol vector z de mida 30."""
        return np.concatenate([x.ravel(), r.ravel()])

    def unpack(self, z):
        """Separa el vector z en les matrius x (5x3) i r (5x3)."""
        n = self.N * self.M
        return z[:n].reshape(self.N, self.M), z[n:].reshape(self.N, self.M)

    def bounds(self):
        """Límits de les variables: x en [0, 1] i r en [1, r_max]."""
        n = self.N * self.M
        return [(0.0, 1.0)] * n + [(1.0, self.r_max)] * n

    def cost(self, z):
        """Cost mensual total C(x, r) en euros/mes (sense escalar)."""
        x, r = self.unpack(z)
        r_safe = np.maximum(r, 0.1)
        storage = self.c_stor[None, :] * (self.D[:, None] * x / r_safe)
        access = (self.f * self.D)[:, None] * self.c_acc[None, :] * x * (1.0 + self.alpha * (r - 1.0) ** 2)
        return float(np.sum(storage + access))

    def cost_breakdown(self, z):
        """Retorna per separat el cost de disc i el cost d'accés/CPU."""
        x, r = self.unpack(z)
        r_safe = np.maximum(r, 0.1)
        storage = float(np.sum(self.c_stor[None, :] * (self.D[:, None] * x / r_safe)))
        access = float(np.sum((self.f * self.D)[:, None] * self.c_acc[None, :] * x * (1.0 + self.alpha * (r - 1.0) ** 2)))
        return storage, access, storage + access

    def objective(self, z):
        """Funció objectiu escalada per als solvers."""
        return self.cost(z) / self.cost_scale

    def gradient(self, z, scaled=True):
        """Gradient analític exacte de C(x, r) respecte a x i r."""
        x, r = self.unpack(z)
        r_safe = np.maximum(r, 0.1)
        gx = self.c_stor[None, :] * (self.D[:, None] / r_safe) + (
            self.f * self.D
        )[:, None] * self.c_acc[None, :] * (1.0 + self.alpha * (r - 1.0) ** 2)
        gr = -self.c_stor[None, :] * (self.D[:, None] * x / (r_safe ** 2)) + (
            2.0 * self.alpha * (self.f * self.D)[:, None] * self.c_acc[None, :] * x * (r - 1.0)
        )
        grad = self.pack(gx, gr)
        return grad / self.cost_scale if scaled else grad

    def eq_cov(self, z):
        """Restricció d'igualtat: sum_j x_ij - 1 = 0 per a cada partició."""
        x, _ = self.unpack(z)
        return np.sum(x, axis=1) - 1.0

    def jac_cov(self):
        """Jacobià constant de la restricció de cobertura."""
        jac = np.zeros((self.N, 2 * self.N * self.M))
        for i in range(self.N):
            jac[i, i * self.M : (i + 1) * self.M] = 1.0
        return jac

    def g_cap(self, z, normalized=True):
        """Restricció de capacitat: espai comprimit <= S_j (normalitzada per S_j)."""
        x, r = self.unpack(z)
        r_safe = np.maximum(r, 0.1)
        raw = np.sum(self.D[:, None] * x / r_safe, axis=0) - self.S
        return raw / self.S if normalized else raw

    def jac_cap(self, z, normalized=True):
        """Jacobià analític de la restricció de capacitat."""
        x, r = self.unpack(z)
        r_safe = np.maximum(r, 0.1)
        jac = np.zeros((self.M, 2 * self.N * self.M))
        n = self.N * self.M
        for j in range(self.M):
            scale = self.S[j] if normalized else 1.0
            for i in range(self.N):
                idx = i * self.M + j
                jac[j, idx] = (self.D[i] / r_safe[i, j]) / scale
                jac[j, n + idx] = (-self.D[i] * x[i, j] / (r_safe[i, j] ** 2)) / scale
        return jac

    def g_lat(self, z, normalized=True):
        """Restricció de latència SLA: temps de lectura <= T_i (normalitzada per T_i)."""
        x, r = self.unpack(z)
        lat_mat = self.L[None, :] + (self.D[:, None] / self.B[None, :]) * (1.0 + self.beta * (r - 1.0) ** 2)
        raw = np.sum(x * lat_mat, axis=1) - self.T
        return raw / self.T if normalized else raw

    def jac_lat(self, z, normalized=True):
        """Jacobià analític de la restricció de latència SLA."""
        x, r = self.unpack(z)
        lat_mat = self.L[None, :] + (self.D[:, None] / self.B[None, :]) * (1.0 + self.beta * (r - 1.0) ** 2)
        jac = np.zeros((self.N, 2 * self.N * self.M))
        n = self.N * self.M
        for i in range(self.N):
            scale = self.T[i] if normalized else 1.0
            for j in range(self.M):
                idx = i * self.M + j
                jac[i, idx] = lat_mat[i, j] / scale
                jac[i, n + idx] = (2.0 * x[i, j] * (self.D[i] / self.B[j]) * self.beta * (r[i, j] - 1.0)) / scale
        return jac

    def max_violation(self, z):
        """Màxima violació de totes les restriccions (0 si és factible)."""
        v_cov = float(np.max(np.abs(self.eq_cov(z))))
        v_cap = float(np.max(np.maximum(0.0, self.g_cap(z, normalized=False))))
        v_lat = float(np.max(np.maximum(0.0, self.g_lat(z, normalized=False))))
        return max(v_cov, v_cap, v_lat)
