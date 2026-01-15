"""
Test gradient accuracy using finite difference verification.

This script verifies that the adjoint-based gradient computation is correct
by comparing it to finite difference approximations at various step sizes.
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, '..')

from src.solver import PoissonInverseSolver
from src.utils import gaussian_source


def test_gradient_accuracy(nx: int = 20, alpha: float = 1e-5, n_tests: int = 5):
    """
    Test gradient accuracy using finite differences.

    For a correct gradient, the error should decrease as O(h) for forward
    differences and O(h²) for central differences.
    """
    print("="*70)
    print("GRADIENT ACCURACY TEST (Finite Difference Verification)")
    print("="*70)

    # Set up solver
    solver = PoissonInverseSolver(nx=nx, alpha=alpha)
    print(f"\nMesh: {nx}x{nx}, DOFs: {solver.ndofs}")
    print(f"Regularization α = {alpha:.0e}")

    # Create true source and observations
    from dolfinx import fem
    f_true = fem.Function(solver.V)
    f_true.interpolate(gaussian_source())
    u_true = solver.solve_poisson(f_true)

    u_obs = fem.Function(solver.V)
    u_obs.x.array[:] = u_true.x.array.copy()  # No noise for clean test

    # Test at a specific point (not at optimum)
    np.random.seed(42)
    f_test = np.random.randn(solver.ndofs) * 2.0  # Random test point

    # Compute adjoint gradient
    grad_adjoint = solver.gradient(f_test, u_obs)

    # Test various step sizes
    step_sizes = np.logspace(-2, -8, 13)
    errors_forward = []
    errors_central = []

    print("\nComputing finite difference gradients...")

    # Pick random directions to test
    np.random.seed(123)
    n_directions = min(10, solver.ndofs)
    test_directions = np.random.choice(solver.ndofs, n_directions, replace=False)

    for h in step_sizes:
        error_forward = 0.0
        error_central = 0.0

        for idx in test_directions:
            # Forward difference
            f_plus = f_test.copy()
            f_plus[idx] += h
            J_plus = solver.objective(f_plus, u_obs)
            J_base = solver.objective(f_test, u_obs)
            grad_fd_forward = (J_plus - J_base) / h

            # Central difference
            f_minus = f_test.copy()
            f_minus[idx] -= h
            J_minus = solver.objective(f_minus, u_obs)
            grad_fd_central = (J_plus - J_minus) / (2 * h)

            # Errors
            error_forward += (grad_adjoint[idx] - grad_fd_forward)**2
            error_central += (grad_adjoint[idx] - grad_fd_central)**2

        errors_forward.append(np.sqrt(error_forward / n_directions))
        errors_central.append(np.sqrt(error_central / n_directions))

    # Print results
    print("\n" + "-"*70)
    print(f"{'Step size h':<15} {'Forward diff err':<20} {'Central diff err':<20}")
    print("-"*70)
    for h, ef, ec in zip(step_sizes, errors_forward, errors_central):
        print(f"{h:<15.2e} {ef:<20.6e} {ec:<20.6e}")

    # Compute convergence rates
    print("\n" + "="*70)
    print("CONVERGENCE ANALYSIS")
    print("="*70)

    # Find optimal step size (before round-off dominates)
    optimal_idx_forward = np.argmin(errors_forward)
    optimal_idx_central = np.argmin(errors_central)

    print(f"\nOptimal step size (forward): h = {step_sizes[optimal_idx_forward]:.2e}, "
          f"error = {errors_forward[optimal_idx_forward]:.2e}")
    print(f"Optimal step size (central): h = {step_sizes[optimal_idx_central]:.2e}, "
          f"error = {errors_central[optimal_idx_central]:.2e}")

    # Compute rates in the convergent regime
    convergent_range = slice(0, optimal_idx_forward + 1)
    if optimal_idx_forward >= 2:
        h_conv = step_sizes[convergent_range]
        e_forward_conv = errors_forward[convergent_range]
        e_central_conv = errors_central[convergent_range]

        # Fit log-log slope
        rate_forward = np.polyfit(np.log(h_conv), np.log(e_forward_conv), 1)[0]
        rate_central = np.polyfit(np.log(h_conv), np.log(e_central_conv), 1)[0]

        print(f"\nConvergence rates (before round-off):")
        print(f"  Forward difference: O(h^{rate_forward:.2f}) [expected: O(h^1)]")
        print(f"  Central difference: O(h^{rate_central:.2f}) [expected: O(h^2)]")

    # Verify gradient is correct
    min_error = min(errors_central)
    if min_error < 1e-6:
        print("\n✓ GRADIENT IS CORRECT (central diff error < 1e-6)")
        gradient_correct = True
    elif min_error < 1e-4:
        print("\n✓ Gradient is approximately correct (central diff error < 1e-4)")
        gradient_correct = True
    else:
        print(f"\n✗ Gradient may have errors (central diff error = {min_error:.2e})")
        gradient_correct = False

    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.loglog(step_sizes, errors_forward, 'b-o', label='Forward difference', linewidth=2, markersize=6)
    ax.loglog(step_sizes, errors_central, 'r-s', label='Central difference', linewidth=2, markersize=6)

    # Add reference slopes
    h_ref = np.array([1e-2, 1e-5])
    ax.loglog(h_ref, 1e-2 * h_ref, 'b--', alpha=0.5, label='O(h) reference')
    ax.loglog(h_ref, 1e-2 * h_ref**2, 'r--', alpha=0.5, label='O(h²) reference')

    ax.set_xlabel('Step size h', fontsize=12)
    ax.set_ylabel('Gradient error (RMSE)', fontsize=12)
    ax.set_title('Gradient Accuracy: Adjoint vs Finite Differences', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([1e-9, 1e-1])

    plt.tight_layout()
    plt.savefig('../results/gradient_accuracy.png', dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to: results/gradient_accuracy.png")
    plt.close()

    return gradient_correct, errors_forward, errors_central, step_sizes


def test_gradient_at_multiple_points():
    """Test gradient accuracy at multiple points in parameter space."""
    print("\n" + "="*70)
    print("TESTING GRADIENT AT MULTIPLE POINTS")
    print("="*70)

    solver = PoissonInverseSolver(nx=15, alpha=1e-5)

    from dolfinx import fem
    f_true = fem.Function(solver.V)
    f_true.interpolate(gaussian_source())
    u_true = solver.solve_poisson(f_true)
    u_obs = fem.Function(solver.V)
    u_obs.x.array[:] = u_true.x.array.copy()

    h = 1e-5  # Step size for finite differences

    test_points = [
        ("Zero", np.zeros(solver.ndofs)),
        ("True source", f_true.x.array.copy()),
        ("Random 1", np.random.randn(solver.ndofs)),
        ("Random 2", np.random.randn(solver.ndofs) * 5),
    ]

    print(f"\nUsing step size h = {h:.0e}")
    print("-"*70)
    print(f"{'Test point':<20} {'Max |grad|':<15} {'FD error':<15} {'Relative err':<15}")
    print("-"*70)

    all_passed = True
    for name, f_test in test_points:
        grad_adj = solver.gradient(f_test, u_obs)

        # Central difference for a few components
        n_check = min(20, solver.ndofs)
        indices = np.random.choice(solver.ndofs, n_check, replace=False)

        errors = []
        for idx in indices:
            f_plus = f_test.copy()
            f_plus[idx] += h
            f_minus = f_test.copy()
            f_minus[idx] -= h
            grad_fd = (solver.objective(f_plus, u_obs) - solver.objective(f_minus, u_obs)) / (2*h)
            errors.append(abs(grad_adj[idx] - grad_fd))

        max_error = max(errors)
        max_grad = np.max(np.abs(grad_adj))
        rel_error = max_error / max_grad if max_grad > 1e-12 else max_error

        print(f"{name:<20} {max_grad:<15.6e} {max_error:<15.6e} {rel_error:<15.6e}")

        if rel_error > 1e-3:
            all_passed = False

    print("-"*70)
    if all_passed:
        print("✓ All gradient tests passed (relative error < 1e-3)")
    else:
        print("✗ Some gradient tests failed")

    return all_passed


if __name__ == "__main__":
    import os
    os.makedirs('../results', exist_ok=True)
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    print("\n" + "="*70)
    print(" GRADIENT ACCURACY TESTS ")
    print("="*70 + "\n")

    # Test 1: Finite difference convergence
    correct, _, _, _ = test_gradient_accuracy()

    # Test 2: Multiple points
    passed = test_gradient_at_multiple_points()

    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Finite difference test: {'PASSED' if correct else 'FAILED'}")
    print(f"Multiple points test: {'PASSED' if passed else 'FAILED'}")
