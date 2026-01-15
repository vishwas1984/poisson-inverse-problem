"""
Poisson Inverse Problem Solver using FEniCSx

Solves the inverse problem of recovering the source term f from observations
of the solution u to the Poisson equation:
    -Δu = f  in Ω
     u = 0  on ∂Ω

Uses adjoint-based gradient computation with Tikhonov regularization.
"""

import numpy as np
from mpi4py import MPI
from dolfinx import mesh, fem
from dolfinx.fem import petsc as fem_petsc
import ufl
from petsc4py import PETSc
from scipy.optimize import minimize
from dataclasses import dataclass
from typing import Callable, Optional, Tuple


@dataclass
class InverseResult:
    """Results from inverse problem solution."""
    f_recovered: np.ndarray
    u_recovered: np.ndarray
    f_true: np.ndarray
    u_true: np.ndarray
    u_obs: np.ndarray
    objective_history: list
    converged: bool
    iterations: int
    final_objective: float
    error_f_L2: float
    error_f_rel: float
    error_u_L2: float
    error_u_rel: float


class PoissonInverseSolver:
    """
    Solver for the Poisson inverse source problem.

    Parameters
    ----------
    nx : int
        Number of mesh elements in each direction
    alpha : float
        Tikhonov regularization parameter
    """

    def __init__(self, nx: int = 20, alpha: float = 1e-5):
        self.nx = nx
        self.alpha = alpha
        self._setup_problem()

    def _setup_problem(self):
        """Set up the finite element problem."""
        # Create mesh
        self.domain = mesh.create_unit_square(MPI.COMM_WORLD, self.nx, self.nx)
        self.V = fem.functionspace(self.domain, ("Lagrange", 1))
        self.ndofs = self.V.dofmap.index_map.size_local

        # Boundary condition
        def boundary_marker(x):
            return (np.isclose(x[0], 0) | np.isclose(x[0], 1) |
                    np.isclose(x[1], 0) | np.isclose(x[1], 1))

        boundary_dofs = fem.locate_dofs_geometrical(self.V, boundary_marker)
        u_bc = fem.Function(self.V)
        u_bc.x.array[:] = 0.0
        self.bc = fem.dirichletbc(u_bc, boundary_dofs)

        # Assemble matrices
        u_trial = ufl.TrialFunction(self.V)
        self.v_test = ufl.TestFunction(self.V)

        self.a_form = fem.form(ufl.inner(ufl.grad(u_trial), ufl.grad(self.v_test)) * ufl.dx)
        self.A = fem_petsc.assemble_matrix(self.a_form, bcs=[self.bc])
        self.A.assemble()

        m_form = fem.form(u_trial * self.v_test * ufl.dx)
        self.M = fem_petsc.assemble_matrix(m_form)
        self.M.assemble()

        # Create solvers
        self.solver = PETSc.KSP().create(self.domain.comm)
        self.solver.setOperators(self.A)
        self.solver.setType(PETSc.KSP.Type.CG)
        self.solver.getPC().setType(PETSc.PC.Type.HYPRE)
        self.solver.setTolerances(rtol=1e-10)

        self.mass_solver = PETSc.KSP().create(self.domain.comm)
        self.mass_solver.setOperators(self.M)
        self.mass_solver.setType(PETSc.KSP.Type.CG)
        self.mass_solver.getPC().setType(PETSc.PC.Type.JACOBI)
        self.mass_solver.setTolerances(rtol=1e-12)

        # Work vectors
        self.b_vec = self.A.createVecRight()
        self.Mv = PETSc.Vec().createSeq(self.ndofs)
        self.grad_rhs = self.M.createVecRight()
        self.grad_vec = self.M.createVecRight()

        # Work functions
        self.u_work = fem.Function(self.V)
        self.p_work = fem.Function(self.V)
        self.f_work = fem.Function(self.V)
        self.misfit_func = fem.Function(self.V)

    def mass_inner(self, u_arr: np.ndarray, v_arr: np.ndarray) -> float:
        """Compute L² inner product (u, v)_M = u^T M v."""
        u_vec = PETSc.Vec().createWithArray(u_arr.copy())
        v_vec = PETSc.Vec().createWithArray(v_arr.copy())
        self.M.mult(v_vec, self.Mv)
        return u_vec.dot(self.Mv)

    def solve_poisson(self, f_func: fem.Function, result: Optional[fem.Function] = None) -> fem.Function:
        """Solve -Δu = f with u=0 on boundary."""
        if result is None:
            result = fem.Function(self.V)

        L_form = fem.form(f_func * self.v_test * ufl.dx)
        with self.b_vec as b:
            b[:] = 0.0
        fem_petsc.assemble_vector(self.b_vec, L_form)
        fem_petsc.apply_lifting(self.b_vec, [self.a_form], [[self.bc]])
        self.b_vec.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        fem_petsc.set_bc(self.b_vec, [self.bc])

        self.solver.solve(self.b_vec, result.x.petsc_vec)
        result.x.scatter_forward()
        return result

    def objective(self, f_values: np.ndarray, u_obs: fem.Function) -> float:
        """Compute objective J(f) = ½‖u(f) - u_obs‖² + (α/2)‖f‖²."""
        self.f_work.x.array[:] = f_values
        self.solve_poisson(self.f_work, self.u_work)

        misfit = self.u_work.x.array - u_obs.x.array
        J_data = 0.5 * self.mass_inner(misfit, misfit)
        J_reg = 0.5 * self.alpha * self.mass_inner(f_values, f_values)

        return J_data + J_reg

    def gradient(self, f_values: np.ndarray, u_obs: fem.Function) -> np.ndarray:
        """
        Compute gradient using adjoint method.

        The objective is J = (1/2)(u-u_obs)^T M (u-u_obs) + (α/2) f^T M f
        The Euclidean gradient w.r.t. coefficient vector f is:
        ∇J = M * (p + α*f)  where p solves the adjoint -Δp = u - u_obs
        """
        self.f_work.x.array[:] = f_values
        self.solve_poisson(self.f_work, self.u_work)

        misfit = self.u_work.x.array - u_obs.x.array
        self.misfit_func.x.array[:] = misfit
        self.solve_poisson(self.misfit_func, self.p_work)

        # Assemble gradient: ∫(p + αf)φ_i dx = M*(p + αf)
        grad_form = fem.form((self.p_work + self.alpha * self.f_work) * self.v_test * ufl.dx)
        with self.grad_rhs as g:
            g[:] = 0.0
        fem_petsc.assemble_vector(self.grad_rhs, grad_form)

        return self.grad_rhs.array.copy()

    def objective_and_gradient(self, f_values: np.ndarray, u_obs: fem.Function) -> Tuple[float, np.ndarray]:
        """Compute objective and gradient efficiently."""
        self.f_work.x.array[:] = f_values
        self.solve_poisson(self.f_work, self.u_work)

        misfit = self.u_work.x.array - u_obs.x.array

        # Objective: J = (1/2)(u-u_obs)^T M (u-u_obs) + (α/2) f^T M f
        J_data = 0.5 * self.mass_inner(misfit, misfit)
        J_reg = 0.5 * self.alpha * self.mass_inner(f_values, f_values)
        J = J_data + J_reg

        # Gradient via adjoint: ∇J = M*(p + αf)
        self.misfit_func.x.array[:] = misfit
        self.solve_poisson(self.misfit_func, self.p_work)

        grad_form = fem.form((self.p_work + self.alpha * self.f_work) * self.v_test * ufl.dx)
        with self.grad_rhs as g:
            g[:] = 0.0
        fem_petsc.assemble_vector(self.grad_rhs, grad_form)

        return J, self.grad_rhs.array.copy()

    def solve(self,
              true_source: Callable,
              noise_level: float = 0.01,
              maxiter: int = 200,
              gtol: float = 1e-10,
              verbose: bool = True,
              seed: Optional[int] = 42) -> InverseResult:
        """
        Solve the inverse problem.

        Parameters
        ----------
        true_source : callable
            Function f(x) returning the true source term
        noise_level : float
            Standard deviation of Gaussian noise added to observations
        maxiter : int
            Maximum optimization iterations
        gtol : float
            Gradient tolerance for convergence
        verbose : bool
            Print progress information
        seed : int, optional
            Random seed for reproducibility

        Returns
        -------
        InverseResult
            Results including recovered source and errors
        """
        # Set up true source
        f_true = fem.Function(self.V)
        f_true.interpolate(true_source)

        # Generate observations
        u_true = self.solve_poisson(f_true)

        if seed is not None:
            np.random.seed(seed)
        u_obs = fem.Function(self.V)
        u_obs.x.array[:] = u_true.x.array + noise_level * np.random.randn(self.ndofs)

        if verbose:
            print(f"Mesh: {self.nx}x{self.nx}, DOFs: {self.ndofs}")
            print(f"Regularization α = {self.alpha:.0e}")
            print(f"Noise level: {noise_level}")

        # Optimization
        objective_history = []

        def callback(xk):
            J = self.objective(xk, u_obs)
            objective_history.append(J)
            if verbose and len(objective_history) % 20 == 0:
                print(f"  Iter {len(objective_history):3d}: J = {J:.6e}")

        f_init = np.zeros(self.ndofs)

        if verbose:
            print("Running L-BFGS-B optimization...")

        result = minimize(
            fun=lambda x: self.objective_and_gradient(x, u_obs)[0],
            x0=f_init,
            method='L-BFGS-B',
            jac=lambda x: self.objective_and_gradient(x, u_obs)[1],
            callback=callback,
            options={'maxiter': maxiter, 'gtol': gtol}
        )

        # Extract solution
        f_recovered = fem.Function(self.V)
        f_recovered.x.array[:] = result.x
        u_recovered = self.solve_poisson(f_recovered)

        # Compute errors
        error_f = f_recovered.x.array - f_true.x.array
        error_u = u_recovered.x.array - u_true.x.array

        error_f_L2 = np.sqrt(self.mass_inner(error_f, error_f))
        norm_f_true = np.sqrt(self.mass_inner(f_true.x.array, f_true.x.array))

        error_u_L2 = np.sqrt(self.mass_inner(error_u, error_u))
        norm_u_true = np.sqrt(self.mass_inner(u_true.x.array, u_true.x.array))

        if verbose:
            print(f"\nConverged: {result.success}")
            print(f"Iterations: {result.nit}")
            print(f"Source f: L² error = {error_f_L2:.4f} ({100*error_f_L2/norm_f_true:.1f}% relative)")
            print(f"Solution u: L² error = {error_u_L2:.6f} ({100*error_u_L2/norm_u_true:.2f}% relative)")

        return InverseResult(
            f_recovered=f_recovered.x.array.copy(),
            u_recovered=u_recovered.x.array.copy(),
            f_true=f_true.x.array.copy(),
            u_true=u_true.x.array.copy(),
            u_obs=u_obs.x.array.copy(),
            objective_history=objective_history,
            converged=result.success,
            iterations=result.nit,
            final_objective=result.fun,
            error_f_L2=error_f_L2,
            error_f_rel=error_f_L2 / norm_f_true,
            error_u_L2=error_u_L2,
            error_u_rel=error_u_L2 / norm_u_true,
        )

    def get_coordinates(self) -> np.ndarray:
        """Get mesh coordinates for plotting."""
        return self.V.tabulate_dof_coordinates()[:, :2]

    def get_function(self, values: np.ndarray) -> fem.Function:
        """Create a FEM function from coefficient values."""
        func = fem.Function(self.V)
        func.x.array[:] = values
        return func
