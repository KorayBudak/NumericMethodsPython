"""
Linear System Solvers - Iterative Methods Implementation

This module implements four iterative methods for solving linear systems:
- Jacobi Method
- Gauss-Seidel Method
- Conjugate Gradient Method
- GMRES (Generalized Minimal Residual) Method

Also includes ILU preconditioner support for GMRES.
"""

import numpy as np
import time
from abc import ABC, abstractmethod
from typing import Tuple, List, Optional


# =============================================================================
# Matrix Utilities
# =============================================================================

def generate_spd_matrix(n: int, seed: int = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a random symmetric positive definite matrix A and solution vector x.

    The matrix is generated as A = B @ B.T + alpha * I, where B is a random matrix
    and alpha is chosen to ensure strong diagonal dominance for Jacobi convergence.
    This ensures A is symmetric positive definite and diagonally dominant.

    Parameters
    ----------
    n : int
        Size of the matrix (n x n)
    seed : int, optional
        Random seed for reproducibility

    Returns
    -------
    A : np.ndarray
        Symmetric positive definite matrix of shape (n, n)
    b : np.ndarray
        Right-hand side vector such that the solution x is all ones
    """
    if seed is not None:
        np.random.seed(seed)

    # Generate random matrix B with smaller entries
    B = np.random.rand(n, n) * 0.5

    # Create SPD matrix: A = B @ B.T
    A = B @ B.T

    # Compute row sums to determine diagonal dominance requirement
    row_sums = np.sum(np.abs(A), axis=1)

    # Make diagonally dominant: A_ii > sum_{j!=i} |A_ij|
    # Add diagonal term to ensure strong diagonal dominance
    A = A + np.diag(row_sums * 1.5 + 1.0)

    # Create a known solution x (all ones) and compute b = A @ x
    x_true = np.ones(n)
    b = A @ x_true

    return A, b


def compute_residual(A: np.ndarray, x: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Compute the residual vector and its norm.

    Parameters
    ----------
    A : np.ndarray
        System matrix
    x : np.ndarray
        Current solution approximation
    b : np.ndarray
        Right-hand side vector

    Returns
    -------
    r : np.ndarray
        Residual vector r = b - A @ x
    norm : float
        Euclidean norm of the residual
    """
    r = b - A @ x
    norm = np.linalg.norm(r)
    return r, norm


# =============================================================================
# Preconditioner Classes
# =============================================================================

class Preconditioner(ABC):
    """Abstract base class for preconditioners."""

    @abstractmethod
    def setup(self, A: np.ndarray) -> None:
        """
        Set up the preconditioner based on matrix A.

        Parameters
        ----------
        A : np.ndarray
            System matrix
        """
        pass

    @abstractmethod
    def apply(self, r: np.ndarray) -> np.ndarray:
        """
        Apply the preconditioner: solve M @ z = r for z.

        Parameters
        ----------
        r : np.ndarray
            Right-hand side vector

        Returns
        -------
        z : np.ndarray
            Preconditioned vector
        """
        pass


class ILUPreconditioner(Preconditioner):
    """
    Incomplete LU (ILU) preconditioner with no fill-in (ILU(0)).

    Computes approximate L and U factors such that:
    - L is lower triangular with unit diagonal
    - U is upper triangular
    - L @ U approximates A
    - The sparsity pattern of L and U matches that of A
    """

    def __init__(self):
        """Initialize the ILU preconditioner."""
        self.L: Optional[np.ndarray] = None
        self.U: Optional[np.ndarray] = None
        self.n: int = 0

    def setup(self, A: np.ndarray) -> None:
        """
        Compute the ILU(0) factorization of matrix A.

        Uses the standard IKJ variant of Gaussian elimination with
        dropping entries that are not in the original sparsity pattern.

        Parameters
        ----------
        A : np.ndarray
            System matrix to factorize
        """
        self.n = A.shape[0]

        # Initialize L as identity and U as copy of A
        # We store L and U separately for clarity
        self.L = np.eye(self.n)
        self.U = A.copy()

        # Get the sparsity pattern of A
        pattern = (A != 0)

        # ILU(0) factorization using IKJ variant
        for i in range(1, self.n):
            for k in range(i):
                if self.U[i, k] != 0:  # Only process non-zero entries
                    # Compute multiplier
                    if abs(self.U[k, k]) < 1e-14:
                        # Avoid division by very small pivot
                        continue
                    multiplier = self.U[i, k] / self.U[k, k]

                    # Store in L (only if in original pattern)
                    if pattern[i, k]:
                        self.L[i, k] = multiplier

                    # Update row i of U
                    for j in range(k + 1, self.n):
                        if pattern[i, j]:
                            self.U[i, j] = self.U[i, j] - multiplier * self.U[k, j]

                    # Zero out the entry in U (it's now in L)
                    self.U[i, k] = 0.0

    def apply(self, r: np.ndarray) -> np.ndarray:
        """
        Apply the ILU preconditioner: solve L @ U @ z = r.

        This is done in two steps:
        1. Solve L @ y = r (forward substitution)
        2. Solve U @ z = y (backward substitution)

        Parameters
        ----------
        r : np.ndarray
            Right-hand side vector

        Returns
        -------
        z : np.ndarray
            Preconditioned vector
        """
        if self.L is None or self.U is None:
            raise RuntimeError("Preconditioner not set up. Call setup() first.")

        # Forward substitution: solve L @ y = r
        y = np.zeros(self.n)
        for i in range(self.n):
            y[i] = r[i]
            for j in range(i):
                y[i] -= self.L[i, j] * y[j]
            # L[i, i] = 1, so no division needed

        # Backward substitution: solve U @ z = y
        z = np.zeros(self.n)
        for i in range(self.n - 1, -1, -1):
            z[i] = y[i]
            for j in range(i + 1, self.n):
                z[i] -= self.U[i, j] * z[j]
            if abs(self.U[i, i]) < 1e-14:
                z[i] = 0.0
            else:
                z[i] /= self.U[i, i]

        return z


class ICPreconditioner(Preconditioner):
    """
    Incomplete Cholesky (IC) preconditioner with no fill-in (IC(0)).

    Computes approximate lower triangular factor L such that:
    - L @ L.T approximates A
    - The sparsity pattern of L matches the lower triangle of A
    """

    def __init__(self):
        """Initialize the IC preconditioner."""
        self.L: Optional[np.ndarray] = None
        self.n: int = 0

    def setup(self, A: np.ndarray) -> None:
        """
        Compute the IC(0) factorization of matrix A.

        Parameters
        ----------
        A : np.ndarray
            System matrix to factorize (assumed symmetric positive definite)
        """
        self.n = A.shape[0]
        self.L = np.zeros((self.n, self.n))

        # Get the sparsity pattern of A
        pattern = (A != 0)

        A_copy = A.copy()
        for i in range(self.n):
            # Diagonal element
            sum_sq = sum(self.L[i, k]**2 for k in range(i))
            diag_val = A_copy[i, i] - sum_sq

            if diag_val <= 0:
                # Fallback if not positive definite due to approximation
                self.L[i, i] = np.sqrt(max(A_copy[i, i], 1e-14))
            else:
                self.L[i, i] = np.sqrt(diag_val)

            # Off-diagonal elements
            for j in range(i + 1, self.n):
                if pattern[j, i]:
                    sum_cross = sum(self.L[i, k] * self.L[j, k] for k in range(i))
                    self.L[j, i] = (A_copy[j, i] - sum_cross) / self.L[i, i]

    def apply(self, r: np.ndarray) -> np.ndarray:
        """
        Apply the IC preconditioner: solve L @ L.T @ z = r.

        Parameters
        ----------
        r : np.ndarray
            Right-hand side vector

        Returns
        -------
        z : np.ndarray
            Preconditioned vector
        """
        if self.L is None:
            raise RuntimeError("Preconditioner not set up. Call setup() first.")

        # Forward substitution: solve L @ y = r
        y = np.zeros(self.n)
        for i in range(self.n):
            y[i] = r[i]
            for j in range(i):
                y[i] -= self.L[i, j] * y[j]
            y[i] /= self.L[i, i]

        # Backward substitution: solve L.T @ z = y
        z = np.zeros(self.n)
        for i in range(self.n - 1, -1, -1):
            z[i] = y[i]
            for j in range(i + 1, self.n):
                z[i] -= self.L[j, i] * z[j]
            z[i] /= self.L[i, i]

        return z


class IdentityPreconditioner(Preconditioner):
    """Identity preconditioner (no preconditioning)."""

    def setup(self, A: np.ndarray) -> None:
        """No setup needed for identity preconditioner."""
        pass

    def apply(self, r: np.ndarray) -> np.ndarray:
        """Return the input unchanged."""
        return r.copy()


# =============================================================================
# Base Solver Class
# =============================================================================

class IterativeSolver(ABC):
    """Abstract base class for iterative solvers."""

    def __init__(self, tol: float = 1e-10, max_iter: int = 1000):
        """
        Initialize the solver.

        Parameters
        ----------
        tol : float
            Tolerance for stopping criterion
        max_iter : int
            Maximum number of iterations
        """
        self.tol = tol
        self.max_iter = max_iter
        self.iteration_history: List[float] = []
        self.iterations = 0
        self.final_residual = 0.0

    @abstractmethod
    def solve(self, A: np.ndarray, b: np.ndarray, x0: np.ndarray = None) -> np.ndarray:
        """
        Solve the linear system A @ x = b.

        Parameters
        ----------
        A : np.ndarray
            System matrix
        b : np.ndarray
            Right-hand side vector
        x0 : np.ndarray, optional
            Initial guess (default: zero vector)

        Returns
        -------
        x : np.ndarray
            Approximate solution
        """
        pass

    def get_history(self) -> List[float]:
        """Return the iteration history (residual norms)."""
        return self.iteration_history


# =============================================================================
# Jacobi Method
# =============================================================================

class JacobiSolver(IterativeSolver):
    """
    Jacobi iterative method for solving linear systems.

    The Jacobi method updates each component using:
    x_i^{k+1} = (b_i - sum_{j!=i} A_ij * x_j^k) / A_ii
    """

    def solve(self, A: np.ndarray, b: np.ndarray, x0: np.ndarray = None) -> np.ndarray:
        """
        Solve A @ x = b using the Jacobi method.

        Parameters
        ----------
        A : np.ndarray
            System matrix (should be diagonally dominant for convergence)
        b : np.ndarray
            Right-hand side vector
        x0 : np.ndarray, optional
            Initial guess

        Returns
        -------
        x : np.ndarray
            Approximate solution
        """
        n = len(b)

        # Initialize solution
        if x0 is None:
            x = np.zeros(n)
        else:
            x = x0.copy()

        # Reset history
        self.iteration_history = []

        # Extract diagonal
        D = np.diag(A)
        D_inv = 1.0 / D

        # Compute R = A - diag(A)
        R = A - np.diag(D)

        # Initial residual
        _, r_norm = compute_residual(A, x, b)
        self.iteration_history.append(r_norm)

        # Iterate
        for k in range(self.max_iter):
            # Jacobi update: x^{k+1} = D^{-1} @ (b - R @ x^k)
            x_new = D_inv * (b - R @ x)
            x = x_new

            # Compute residual
            _, r_norm = compute_residual(A, x, b)
            self.iteration_history.append(r_norm)

            # Check convergence
            if r_norm < self.tol:
                break

        self.iterations = len(self.iteration_history) - 1
        self.final_residual = self.iteration_history[-1]

        return x


# =============================================================================
# Gauss-Seidel Method
# =============================================================================

class GaussSeidelSolver(IterativeSolver):
    """
    Gauss-Seidel iterative method for solving linear systems.

    The Gauss-Seidel method uses the most recent values:
    x_i^{k+1} = (b_i - sum_{j<i} A_ij * x_j^{k+1} - sum_{j>i} A_ij * x_j^k) / A_ii
    """

    def solve(self, A: np.ndarray, b: np.ndarray, x0: np.ndarray = None) -> np.ndarray:
        """
        Solve A @ x = b using the Gauss-Seidel method.

        Parameters
        ----------
        A : np.ndarray
            System matrix
        b : np.ndarray
            Right-hand side vector
        x0 : np.ndarray, optional
            Initial guess

        Returns
        -------
        x : np.ndarray
            Approximate solution
        """
        n = len(b)

        # Initialize solution
        if x0 is None:
            x = np.zeros(n)
        else:
            x = x0.copy()

        # Reset history
        self.iteration_history = []

        # Initial residual
        _, r_norm = compute_residual(A, x, b)
        self.iteration_history.append(r_norm)

        # Iterate
        for k in range(self.max_iter):
            # Gauss-Seidel update using numpy vector operations
            # For each element i, compute:
            # x[i] = (b[i] - A[i, :i] @ x[:i] - A[i, i+1:] @ x[i+1:]) / A[i, i]
            # where x[:i] contains updated values and x[i+1:] contains old values
            for i in range(n):
                # Use numpy dot products for the two parts
                # sum_{j<i} A_ij * x_j^{k+1} (updated values)
                forward_sum = np.dot(A[i, :i], x[:i])
                # sum_{j>i} A_ij * x_j^k (old values)
                backward_sum = np.dot(A[i, i+1:], x[i+1:])
                # Update x[i]
                x[i] = (b[i] - forward_sum - backward_sum) / A[i, i]

            # Compute residual
            _, r_norm = compute_residual(A, x, b)
            self.iteration_history.append(r_norm)

            # Check convergence
            if r_norm < self.tol:
                break

        self.iterations = len(self.iteration_history) - 1
        self.final_residual = self.iteration_history[-1]

        return x


# =============================================================================
# Conjugate Gradient Method
# =============================================================================

class ConjugateGradientSolver(IterativeSolver):
    """
    Conjugate Gradient method for solving symmetric positive definite systems.

    The CG method is optimal for SPD systems, converging in at most n iterations
    in exact arithmetic.
    Supports optional preconditioning via split preconditioning.
    """

    def __init__(self, tol: float = 1e-10, max_iter: int = 1000,
                 preconditioner: Optional[Preconditioner] = None):
        """
        Initialize the CG solver.

        Parameters
        ----------
        tol : float
            Tolerance for stopping criterion
        max_iter : int
            Maximum number of iterations
        preconditioner : Preconditioner, optional
            Preconditioner object to use. If None, no preconditioning is applied.
        """
        super().__init__(tol, max_iter)
        self.preconditioner = preconditioner

    def solve(self, A: np.ndarray, b: np.ndarray, x0: np.ndarray = None) -> np.ndarray:
        """
        Solve A @ x = b using the Conjugate Gradient method.

        Parameters
        ----------
        A : np.ndarray
            Symmetric positive definite matrix
        b : np.ndarray
            Right-hand side vector
        x0 : np.ndarray, optional
            Initial guess

        Returns
        -------
        x : np.ndarray
            Approximate solution
        """
        n = len(b)

        # Initialize solution
        if x0 is None:
            x = np.zeros(n)
        else:
            x = x0.copy()

        # Reset history
        self.iteration_history = []

        # Set up preconditioner if provided
        if self.preconditioner is not None:
            self.preconditioner.setup(A)

        # Initial residual
        r = b - A @ x
        r_norm = np.linalg.norm(r)
        self.iteration_history.append(r_norm)

        # Check if already converged
        if r_norm < self.tol:
            self.iterations = 0
            self.final_residual = r_norm
            return x

        # Apply preconditioner to initial residual
        if self.preconditioner is not None:
            z = self.preconditioner.apply(r)
        else:
            z = r.copy()

        # Initial search direction
        p = z.copy()
        rz_old = np.dot(r, z)

        # Iterate
        for k in range(self.max_iter):
            # Compute step size
            Ap = A @ p
            alpha = rz_old / np.dot(p, Ap)

            # Update solution and residual
            x = x + alpha * p
            r = r - alpha * Ap

            # Compute new residual norm
            r_norm = np.linalg.norm(r)
            self.iteration_history.append(r_norm)

            # Check convergence
            if r_norm < self.tol:
                break

            # Apply preconditioner
            if self.preconditioner is not None:
                z = self.preconditioner.apply(r)
            else:
                z = r.copy()

            # Update search direction
            rz_new = np.dot(r, z)
            beta = rz_new / rz_old
            p = z + beta * p
            rz_old = rz_new

        self.iterations = len(self.iteration_history) - 1
        self.final_residual = self.iteration_history[-1]

        return x


# =============================================================================
# GMRES Method
# =============================================================================

class GMRESSolver(IterativeSolver):
    """
    GMRES (Generalized Minimal Residual) method for solving general linear systems.

    GMRES minimizes the residual over a Krylov subspace of increasing dimension.
    This implementation uses restarted GMRES with a specified restart parameter.
    Supports optional preconditioning via left preconditioning.
    """

    def __init__(self, tol: float = 1e-10, max_iter: int = 1000, restart: int = 30,
                 preconditioner: Optional[Preconditioner] = None):
        """
        Initialize the GMRES solver.

        Parameters
        ----------
        tol : float
            Tolerance for stopping criterion
        max_iter : int
            Maximum number of iterations
        restart : int
            Number of iterations before restart
        preconditioner : Preconditioner, optional
            Preconditioner object to use. If None, no preconditioning is applied.
        """
        super().__init__(tol, max_iter)
        self.restart = restart
        self.preconditioner = preconditioner

    def _arnoldi(self, A: np.ndarray, Q: np.ndarray, k: int) -> Tuple[np.ndarray, float]:
        """
        Perform one step of Arnoldi iteration.

        Parameters
        ----------
        A : np.ndarray
            System matrix
        Q : np.ndarray
            Orthonormal basis (modified in place)
        k : int
            Current iteration index

        Returns
        -------
        h : np.ndarray
            New column of Hessenberg matrix
        q : np.ndarray
            New basis vector (normalized)
        """
        n = A.shape[0]
        h = np.zeros(k + 2)

        # Compute A @ q_k (with preconditioning if available)
        if self.preconditioner is not None:
            # Apply preconditioner: z = M^{-1} @ A @ q_k
            w = A @ Q[:, k]
            q = self.preconditioner.apply(w)
        else:
            q = A @ Q[:, k]

        # Gram-Schmidt orthogonalization
        for i in range(k + 1):
            h[i] = np.dot(Q[:, i], q)
            q = q - h[i] * Q[:, i]

        # Normalize
        h[k + 1] = np.linalg.norm(q)
        if h[k + 1] > 1e-14:
            q = q / h[k + 1]

        return h, q

    def _solve_least_squares(self, H: np.ndarray, g: np.ndarray) -> np.ndarray:
        """
        Solve the least squares problem min ||H @ y - g||.

        Parameters
        ----------
        H : np.ndarray
            Upper Hessenberg matrix
        g : np.ndarray
            Right-hand side

        Returns
        -------
        y : np.ndarray
            Solution
        """
        # Use numpy's least squares solver
        y, _, _, _ = np.linalg.lstsq(H, g, rcond=None)
        return y

    def solve(self, A: np.ndarray, b: np.ndarray, x0: np.ndarray = None) -> np.ndarray:
        """
        Solve A @ x = b using the GMRES method.

        Parameters
        ----------
        A : np.ndarray
            System matrix
        b : np.ndarray
            Right-hand side vector
        x0 : np.ndarray, optional
            Initial guess

        Returns
        -------
        x : np.ndarray
            Approximate solution
        """
        n = len(b)

        # Initialize solution
        if x0 is None:
            x = np.zeros(n)
        else:
            x = x0.copy()

        # Reset history
        self.iteration_history = []

        # Set up preconditioner if provided
        if self.preconditioner is not None:
            self.preconditioner.setup(A)

        # Initial residual (always use original residual for convergence check)
        r = b - A @ x
        r_norm = np.linalg.norm(r)
        self.iteration_history.append(r_norm)

        # Check if already converged
        if r_norm < self.tol:
            self.iterations = 0
            self.final_residual = r_norm
            return x

        total_iter = 0

        while total_iter < self.max_iter:
            # Compute residual
            r = b - A @ x

            # Apply preconditioner to residual for Krylov subspace
            if self.preconditioner is not None:
                z = self.preconditioner.apply(r)
                beta = np.linalg.norm(z)
            else:
                z = r
                beta = np.linalg.norm(r)

            # Initialize Krylov subspace
            Q = np.zeros((n, self.restart + 1))
            Q[:, 0] = z / beta

            # Hessenberg matrix
            H = np.zeros((self.restart + 1, self.restart))

            # Right-hand side for least squares
            g = np.zeros(self.restart + 1)
            g[0] = beta

            # Build Krylov subspace
            for k in range(self.restart):
                total_iter += 1

                # Arnoldi step
                h, q = self._arnoldi(A, Q, k)

                # Store Hessenberg column
                H[:k + 2, k] = h

                # Store new basis vector
                if k + 1 < self.restart + 1:
                    Q[:, k + 1] = q

                # Solve least squares problem
                y = self._solve_least_squares(H[:k + 2, :k + 1], g[:k + 2])

                # Update solution
                x_new = x + Q[:, :k + 1] @ y

                # Compute residual norm (use original residual)
                _, r_norm = compute_residual(A, x_new, b)
                self.iteration_history.append(r_norm)

                # Check convergence
                if r_norm < self.tol:
                    self.iterations = len(self.iteration_history) - 1
                    self.final_residual = r_norm
                    return x_new

                if total_iter >= self.max_iter:
                    break

            # Update solution for restart
            y = self._solve_least_squares(H[:self.restart + 1, :self.restart], g[:self.restart + 1])
            x = x + Q[:, :self.restart] @ y

        self.iterations = len(self.iteration_history) - 1
        self.final_residual = self.iteration_history[-1]

        return x


# =============================================================================
# Comparison Function
# =============================================================================

def run_comparison(A: np.ndarray, b: np.ndarray, tol: float = 1e-10, max_iter: int = 1000) -> List[dict]:
    """
    Run all solvers on the same linear system and compare performance.

    Parameters
    ----------
    A : np.ndarray
        System matrix
    b : np.ndarray
        Right-hand side vector
    tol : float
        Tolerance for stopping criterion
    max_iter : int
        Maximum number of iterations

    Returns
    -------
    results : List[dict]
        List of results for each solver
    """
    solvers = [
        ("Jacobi", JacobiSolver(tol=tol, max_iter=max_iter)),
        ("Gauss-Seidel", GaussSeidelSolver(tol=tol, max_iter=max_iter)),
        ("Conjugate Gradient", ConjugateGradientSolver(tol=tol, max_iter=max_iter)),
        ("CG+IC", ConjugateGradientSolver(tol=tol, max_iter=max_iter, preconditioner=ICPreconditioner())),
        ("GMRES", GMRESSolver(tol=tol, max_iter=max_iter)),
        ("GMRES+ILU", GMRESSolver(tol=tol, max_iter=max_iter, preconditioner=ILUPreconditioner())),
    ]

    results = []

    for name, solver in solvers:
        # Time the solve
        start_time = time.perf_counter()
        x = solver.solve(A, b)
        end_time = time.perf_counter()

        runtime = end_time - start_time

        results.append({
            "name": name,
            "iterations": solver.iterations,
            "final_residual": solver.final_residual,
            "runtime": runtime,
            "solution": x,
            "history": solver.get_history()
        })

    return results


def print_comparison_table(results: List[dict], matrix_size: int = None) -> None:
    """
    Print a formatted comparison table.

    Parameters
    ----------
    results : List[dict]
        Results from run_comparison
    matrix_size : int, optional
        Size of the matrix for display in header
    """
    # Table header
    print("\n" + "=" * 70)
    if matrix_size is not None:
        print(f"LINEAR SYSTEM SOLVER COMPARISON (Matrix Size: {matrix_size}x{matrix_size})")
    else:
        print("LINEAR SYSTEM SOLVER COMPARISON")
    print("=" * 70)
    print(f"{'Method':<20} {'Iterations':>12} {'Final Residual':>18} {'Runtime (s)':>15}")
    print("-" * 70)

    # Table rows
    for r in results:
        print(f"{r['name']:<20} {r['iterations']:>12} {r['final_residual']:>18.6e} {r['runtime']:>15.6f}")

    print("=" * 70)

    # Summary
    print("\nSummary:")
    fastest = min(results, key=lambda x: x["runtime"])
    fewest_iter = min(results, key=lambda x: x["iterations"])
    print(f"  Fastest runtime: {fastest['name']} ({fastest['runtime']:.6f} s)")
    print(f"  Fewest iterations: {fewest_iter['name']} ({fewest_iter['iterations']} iterations)")

    # CG preconditioning comparison
    cg_results = [r for r in results if r['name'] in ['Conjugate Gradient', 'CG+IC']]
    if len(cg_results) >= 2:
        print("\nCG Preconditioning Comparison:")
        for r in cg_results:
            print(f"  {r['name']}: {r['iterations']} iterations, {r['runtime']:.6f} s")

        # Calculate improvement
        cg_plain = next((r for r in cg_results if r['name'] == 'Conjugate Gradient'), None)
        cg_ic = next((r for r in cg_results if r['name'] == 'CG+IC'), None)

        if cg_plain and cg_ic:
            if cg_plain['iterations'] > 0:
                iter_reduction = (1 - cg_ic['iterations'] / cg_plain['iterations']) * 100
                print(f"  Iteration reduction with IC: {iter_reduction:.1f}%")

    # GMRES preconditioning comparison
    gmres_results = [r for r in results if r['name'].startswith('GMRES')]
    if len(gmres_results) >= 2:
        print("\nGMRES Preconditioning Comparison:")
        for r in gmres_results:
            print(f"  {r['name']}: {r['iterations']} iterations, {r['runtime']:.6f} s")

        # Calculate improvement
        gmres_plain = next((r for r in gmres_results if r['name'] == 'GMRES'), None)
        gmres_ilu = next((r for r in gmres_results if r['name'] == 'GMRES+ILU'), None)

        if gmres_plain and gmres_ilu:
            if gmres_plain['iterations'] > 0:
                iter_reduction = (1 - gmres_ilu['iterations'] / gmres_plain['iterations']) * 100
                print(f"  Iteration reduction with ILU: {iter_reduction:.1f}%")


def print_overview_table(all_results: dict) -> None:
    """
    Print an overview table showing performance across different matrix sizes.

    Parameters
    ----------
    all_results : dict
        Dictionary mapping matrix size to results list
    """
    sizes = sorted(all_results.keys())
    solver_names = [r['name'] for r in all_results[sizes[0]]]

    print("\n" + "=" * 90)
    print("OVERVIEW: SOLVER PERFORMANCE ACROSS MATRIX SIZES")
    print("=" * 90)

    # Iterations table
    print("\nIterations by Matrix Size:")
    print("-" * 90)
    header = f"{'Method':<20}"
    for size in sizes:
        header += f" n={size:>8}"
    print(header)
    print("-" * 90)

    for i, name in enumerate(solver_names):
        row = f"{name:<20}"
        for size in sizes:
            iterations = all_results[size][i]['iterations']
            row += f" {iterations:>10}"
        print(row)

    print("-" * 90)

    # Runtime table
    print("\nRuntime (seconds) by Matrix Size:")
    print("-" * 90)
    header = f"{'Method':<20}"
    for size in sizes:
        header += f" n={size:>8}"
    print(header)
    print("-" * 90)

    for i, name in enumerate(solver_names):
        row = f"{name:<20}"
        for size in sizes:
            runtime = all_results[size][i]['runtime']
            row += f" {runtime:>10.4f}"
        print(row)

    print("-" * 90)

    # Final residual table
    print("\nFinal Residual Norm by Matrix Size:")
    print("-" * 90)
    header = f"{'Method':<20}"
    for size in sizes:
        header += f" n={size:>8}"
    print(header)
    print("-" * 90)

    for i, name in enumerate(solver_names):
        row = f"{name:<20}"
        for size in sizes:
            residual = all_results[size][i]['final_residual']
            row += f" {residual:>10.2e}"
        print(row)

    print("-" * 90)


# =============================================================================
# Main Function
# =============================================================================

def main():
    """
    Main function to demonstrate the iterative solvers.

    Generates random SPD linear systems of various sizes, runs all solvers,
    and prints comparison tables for each size plus an overview table.
    """
    print("=" * 70)
    print("ITERATIVE LINEAR SYSTEM SOLVERS")
    print("=" * 70)

    # System parameters
    matrix_sizes = [100, 200, 500]  # Multiple matrix sizes
    seed = 42  # For reproducibility
    tol = 1e-10
    max_iter = 1000

    # Store all results for overview
    all_results = {}

    for n in matrix_sizes:
        print(f"\n{'='*70}")
        print(f"TESTING MATRIX SIZE: {n}x{n}")
        print(f"{'='*70}")

        print(f"\nGenerating random {n}x{n} symmetric positive definite matrix...")

        # Generate random SPD system
        A, b = generate_spd_matrix(n, seed=seed)

        print(f"Matrix condition number: {np.linalg.cond(A):.2f}")
        print(f"Right-hand side vector norm: {np.linalg.norm(b):.6f}")

        # Run comparison
        print("\nRunning all solvers...")
        results = run_comparison(A, b, tol=tol, max_iter=max_iter)

        # Store results for overview
        all_results[n] = results

        # Print comparison table for this size
        print_comparison_table(results, matrix_size=n)

        # Verify solutions
        print("\nSolution verification (error from true solution x = [1, 1, ..., 1]):")
        x_true = np.ones(n)
        for r in results:
            error = np.linalg.norm(r["solution"] - x_true)
            print(f"  {r['name']}: {error:.6e}")

    # Print overview table
    print_overview_table(all_results)

    return all_results


if __name__ == "__main__":
    main()
