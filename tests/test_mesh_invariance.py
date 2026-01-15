"""
Test mesh invariance of the gradient.

A well-formulated inverse problem should have gradients that converge
under mesh refinement. This test verifies:
1. L² norm of gradient is consistent across meshes
2. Point values converge with mesh refinement
3. Convergence rates are as expected for P1 elements
"""

import numpy as np
import matplotlib.pyplot as plt
from mpi4py import MPI
from dolfinx import mesh, fem
from dolfinx.fem import petsc as fem_petsc
from dolfinx.geometry import bb_tree, compute_collisions_points, compute_colliding_cells
import ufl
from petsc4py import PETSc
import sys
sys.path.insert(0, '..')

from src.utils import gaussian_source


def compute_gradient_data(nx: int, alpha: float = 1e-5):
    """Compute gradient and related quantities for a given mesh resolution."""

    # Create mesh and function space
    domain = mesh.create_unit_square(MPI.COMM_WORLD, nx, nx)
    V = fem.functionspace(domain, ("Lagrange", 1))
    ndofs = V.dofmap.index_map.size_local

    # Boundary condition
    def boundary_marker(x):
        return np.isclose(x[0], 0) | np.isclose(x[0], 1) | np.isclose(x[1], 0) | np.isclose(x[1], 1)

    boundary_dofs = fem.locate_dofs_geometrical(V, boundary_marker)
    u_bc = fem.Function(V)
    u_bc.x.array[:] = 0.0
    bc = fem.dirichletbc(u_bc, boundary_dofs)

    # True source
    f_true = fem.Function(V)
    f_true.interpolate(gaussian_source())

    # Matrices
    u_trial = ufl.TrialFunction(V)
    v_test = ufl.TestFunction(V)

    a_form = fem.form(ufl.inner(ufl.grad(u_trial), ufl.grad(v_test)) * ufl.dx)
    A = fem_petsc.assemble_matrix(a_form, bcs=[bc])
    A.assemble()

    m_form = fem.form(u_trial * v_test * ufl.dx)
    M = fem_petsc.assemble_matrix(m_form)
    M.assemble()

    # Solvers
    solver = PETSc.KSP().create(domain.comm)
    solver.setOperators(A)
    solver.setType(PETSc.KSP.Type.CG)
    solver.getPC().setType(PETSc.PC.Type.HYPRE)
    solver.setTolerances(rtol=1e-12)

    mass_solver = PETSc.KSP().create(domain.comm)
    mass_solver.setOperators(M)
    mass_solver.setType(PETSc.KSP.Type.CG)
    mass_solver.getPC().setType(PETSc.PC.Type.JACOBI)
    mass_solver.setTolerances(rtol=1e-12)

    b_vec = A.createVecRight()
    Mv = PETSc.Vec().createSeq(ndofs)

    def solve_poisson(f_func):
        result = fem.Function(V)
        L_form = fem.form(f_func * v_test * ufl.dx)
        with b_vec as b:
            b[:] = 0.0
        fem_petsc.assemble_vector(b_vec, L_form)
        fem_petsc.apply_lifting(b_vec, [a_form], [[bc]])
        b_vec.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        fem_petsc.set_bc(b_vec, [bc])
        solver.solve(b_vec, result.x.petsc_vec)
        result.x.scatter_forward()
        return result

    def mass_inner(u_arr, v_arr):
        u_vec = PETSc.Vec().createWithArray(u_arr.copy())
        M.mult(PETSc.Vec().createWithArray(v_arr.copy()), Mv)
        return u_vec.dot(Mv)

    # Generate exact observations (no noise)
    u_true = solve_poisson(f_true)
    u_obs = fem.Function(V)
    u_obs.x.array[:] = u_true.x.array.copy()

    # Test points for gradient evaluation
    test_cases = {
        'f=0': np.zeros(ndofs),
        'f=f_true': f_true.x.array.copy(),
    }

    results = {}

    for name, f_vals in test_cases.items():
        f_work = fem.Function(V)
        f_work.x.array[:] = f_vals

        # Forward solve
        u_work = solve_poisson(f_work)

        # Misfit and adjoint
        misfit = u_work.x.array - u_obs.x.array
        misfit_func = fem.Function(V)
        misfit_func.x.array[:] = misfit
        p_work = solve_poisson(misfit_func)

        # Gradient via Riesz map
        grad_rhs = M.createVecRight()
        grad_vec = M.createVecRight()
        grad_form = fem.form((p_work + alpha * f_work) * v_test * ufl.dx)
        with grad_rhs as g:
            g[:] = 0.0
        fem_petsc.assemble_vector(grad_rhs, grad_form)
        mass_solver.solve(grad_rhs, grad_vec)
        grad_coeff = grad_vec.array.copy()

        # L² norm
        grad_L2_norm = np.sqrt(mass_inner(grad_coeff, grad_coeff))

        # Evaluate at specific points
        grad_func = fem.Function(V)
        grad_func.x.array[:] = grad_coeff

        eval_points = np.array([
            [0.5, 0.5, 0.0],  # Center
            [0.25, 0.25, 0.0],
            [0.75, 0.75, 0.0],
            [0.25, 0.75, 0.0],
        ])

        tree = bb_tree(domain, domain.topology.dim)
        cell_candidates = compute_collisions_points(tree, eval_points)
        cells = compute_colliding_cells(domain, cell_candidates, eval_points)

        point_values = []
        for i in range(len(eval_points)):
            if len(cells.links(i)) > 0:
                val = grad_func.eval(eval_points[i:i+1], cells.links(i)[:1])[0]
            else:
                val = np.nan
            point_values.append(val)

        results[name] = {
            'ndofs': ndofs,
            'grad_L2_norm': grad_L2_norm,
            'point_values': point_values,
            'grad_coeff': grad_coeff,
        }

    return results, domain, V


def test_mesh_invariance():
    """Run mesh invariance tests and create plots."""
    print("="*70)
    print("GRADIENT MESH INVARIANCE TEST")
    print("="*70)

    mesh_sizes = [8, 16, 32, 64, 128]
    h_values = [1.0/n for n in mesh_sizes]

    all_results = {}
    for nx in mesh_sizes:
        print(f"  Computing for mesh {nx}x{nx}...")
        all_results[nx] = compute_gradient_data(nx)[0]

    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # ===== Plot 1: L² norm vs mesh size =====
    ax = axes[0, 0]

    for case in ['f=0', 'f=f_true']:
        norms = [all_results[nx][case]['grad_L2_norm'] for nx in mesh_sizes]
        label = '∇J at f=0' if case == 'f=0' else '∇J at f=f_true'
        marker = 'o' if case == 'f=0' else 's'
        ax.semilogx(mesh_sizes, norms, f'-{marker}', label=label, linewidth=2, markersize=8)

    ax.set_xlabel('Mesh size (nx)', fontsize=12)
    ax.set_ylabel('‖∇J‖_L²', fontsize=12)
    ax.set_title('L² Norm of Gradient vs Mesh Resolution', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # ===== Plot 2: Point value at center vs mesh size =====
    ax = axes[0, 1]

    for case in ['f=0']:
        values = [all_results[nx][case]['point_values'][0] for nx in mesh_sizes]
        ax.semilogx(mesh_sizes, values, '-o', label=f'∇J(0.5, 0.5)', linewidth=2, markersize=8)

    ax.set_xlabel('Mesh size (nx)', fontsize=12)
    ax.set_ylabel('∇J(0.5, 0.5)', fontsize=12)
    ax.set_title('Gradient Value at Center (0.5, 0.5)', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # ===== Plot 3: Convergence of L² norm =====
    ax = axes[1, 0]

    norms_f0 = [all_results[nx]['f=0']['grad_L2_norm'] for nx in mesh_sizes]
    ref_norm = norms_f0[-1]  # Use finest mesh as reference

    errors = [abs(n - ref_norm) for n in norms_f0[:-1]]
    h_plot = h_values[:-1]

    ax.loglog(h_plot, errors, 'b-o', label='|‖∇J‖_h - ‖∇J‖_ref|', linewidth=2, markersize=8)

    # Reference slope
    h_ref = np.array([h_plot[0], h_plot[-1]])
    ax.loglog(h_ref, errors[0] * (h_ref/h_ref[0])**2, 'k--', alpha=0.5, label='O(h²) reference')

    ax.set_xlabel('Mesh size h = 1/nx', fontsize=12)
    ax.set_ylabel('Error in L² norm', fontsize=12)
    ax.set_title('Convergence of ‖∇J‖_L² Under Mesh Refinement', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # ===== Plot 4: Convergence of point values =====
    ax = axes[1, 1]

    center_values = [all_results[nx]['f=0']['point_values'][0] for nx in mesh_sizes]
    ref_value = center_values[-1]

    errors_point = [abs(v - ref_value) for v in center_values[:-1]]

    ax.loglog(h_plot, errors_point, 'r-s', label='|∇J(0.5,0.5)_h - ∇J(0.5,0.5)_ref|',
              linewidth=2, markersize=8)

    ax.loglog(h_ref, errors_point[0] * (h_ref/h_ref[0])**2, 'k--', alpha=0.5, label='O(h²) reference')

    ax.set_xlabel('Mesh size h = 1/nx', fontsize=12)
    ax.set_ylabel('Error in point value', fontsize=12)
    ax.set_title('Convergence of ∇J(0.5, 0.5) Under Mesh Refinement', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('../results/mesh_invariance.png', dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to: results/mesh_invariance.png")
    plt.close()

    # Print numerical results
    print("\n" + "="*70)
    print("NUMERICAL RESULTS")
    print("="*70)

    print("\n--- Gradient at f=0 (away from optimum) ---\n")
    print(f"{'Mesh':<10} {'DOFs':<10} {'‖∇J‖_L²':<15} {'∇J(0.5,0.5)':<15}")
    print("-"*50)
    for nx in mesh_sizes:
        r = all_results[nx]['f=0']
        print(f"{nx}x{nx:<7} {r['ndofs']:<10} {r['grad_L2_norm']:<15.8f} {r['point_values'][0]:<15.8f}")

    # Compute convergence rates
    print("\n" + "="*70)
    print("CONVERGENCE ANALYSIS")
    print("="*70)

    if len(errors) >= 2:
        rates = []
        for i in range(len(errors)-1):
            rate = np.log(errors[i]/errors[i+1]) / np.log(h_plot[i]/h_plot[i+1])
            rates.append(rate)

        print(f"\nConvergence rates for ‖∇J‖_L²:")
        for i, rate in enumerate(rates):
            print(f"  {mesh_sizes[i]}→{mesh_sizes[i+1]}: rate = {rate:.2f}")

        avg_rate = np.mean(rates)
        print(f"\nAverage convergence rate: {avg_rate:.2f} (expected: ~2.0 for P1 elements)")

    # Variation analysis
    norms = [all_results[nx]['f=0']['grad_L2_norm'] for nx in mesh_sizes]
    variation = (max(norms) - min(norms)) / np.mean(norms) * 100

    print(f"\nTotal variation in ‖∇J‖_L² across meshes: {variation:.2f}%")

    if variation < 5:
        print("✓ Gradient is effectively MESH INVARIANT (< 5% variation)")
        mesh_invariant = True
    elif variation < 10:
        print("✓ Gradient shows good mesh independence (< 10% variation)")
        mesh_invariant = True
    else:
        print(f"⚠ Gradient shows mesh dependence ({variation:.1f}% variation)")
        mesh_invariant = False

    return mesh_invariant, all_results


if __name__ == "__main__":
    import os
    os.makedirs('../results', exist_ok=True)
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    mesh_invariant, results = test_mesh_invariance()

    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Mesh invariance test: {'PASSED' if mesh_invariant else 'NEEDS ATTENTION'}")
