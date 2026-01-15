"""
Visualize the reconstruction results for the Poisson inverse problem.

Creates comparison plots of:
1. True vs recovered source term
2. True vs recovered solution
3. Convergence history
4. Effect of regularization parameter
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation
from mpl_toolkits.axes_grid1 import make_axes_locatable
import sys
sys.path.insert(0, '..')

from src.solver import PoissonInverseSolver
from src.utils import gaussian_source, two_gaussians_source, sinusoidal_source


def plot_field(ax, coords, values, title, vmin=None, vmax=None, cmap='viridis'):
    """Plot a scalar field on triangular mesh."""
    x, y = coords[:, 0], coords[:, 1]

    # Create triangulation
    triang = Triangulation(x, y)

    # Plot
    if vmin is None:
        vmin = values.min()
    if vmax is None:
        vmax = values.max()

    im = ax.tripcolor(triang, values, shading='gouraud', cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=12)
    ax.set_xlabel('x')
    ax.set_ylabel('y')

    # Add colorbar
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.1)
    plt.colorbar(im, cax=cax)

    return im


def visualize_single_reconstruction(source_func, source_name, nx=40, alpha=1e-5,
                                   noise_level=0.01, filename=None):
    """Visualize reconstruction for a single source."""

    print(f"\n{'='*60}")
    print(f"Reconstruction: {source_name}")
    print(f"{'='*60}")

    solver = PoissonInverseSolver(nx=nx, alpha=alpha)
    result = solver.solve(source_func, noise_level=noise_level, verbose=True)

    coords = solver.get_coordinates()

    # Create figure
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Row 1: Source term
    vmin_f = min(result.f_true.min(), result.f_recovered.min())
    vmax_f = max(result.f_true.max(), result.f_recovered.max())

    plot_field(axes[0, 0], coords, result.f_true, 'True Source f', vmin=vmin_f, vmax=vmax_f)
    plot_field(axes[0, 1], coords, result.f_recovered, 'Recovered Source f', vmin=vmin_f, vmax=vmax_f)
    plot_field(axes[0, 2], coords, result.f_recovered - result.f_true,
               f'Error (L²={result.error_f_L2:.4f}, {result.error_f_rel*100:.1f}%)',
               cmap='RdBu_r')

    # Row 2: Solution
    vmin_u = min(result.u_true.min(), result.u_recovered.min())
    vmax_u = max(result.u_true.max(), result.u_recovered.max())

    plot_field(axes[1, 0], coords, result.u_true, 'True Solution u', vmin=vmin_u, vmax=vmax_u)
    plot_field(axes[1, 1], coords, result.u_recovered, 'Recovered Solution u', vmin=vmin_u, vmax=vmax_u)
    plot_field(axes[1, 2], coords, result.u_recovered - result.u_true,
               f'Error (L²={result.error_u_L2:.6f}, {result.error_u_rel*100:.2f}%)',
               cmap='RdBu_r')

    plt.suptitle(f'{source_name}\n(nx={nx}, α={alpha:.0e}, noise={noise_level})', fontsize=14)
    plt.tight_layout()

    if filename:
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Saved: {filename}")

    plt.close()
    return result


def visualize_regularization_effect(source_func, source_name):
    """Show effect of different regularization parameters."""

    print(f"\n{'='*60}")
    print(f"Regularization Study: {source_name}")
    print(f"{'='*60}")

    alphas = [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
    nx = 40
    noise_level = 0.01

    results = []
    for alpha in alphas:
        print(f"\nα = {alpha:.0e}...")
        solver = PoissonInverseSolver(nx=nx, alpha=alpha)
        result = solver.solve(source_func, noise_level=noise_level, verbose=False)
        results.append(result)
        coords = solver.get_coordinates()

    # Plot
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    vmin = min(r.f_true.min() for r in results)
    vmax = max(r.f_true.max() for r in results)

    for i, (alpha, result) in enumerate(zip(alphas, results)):
        plot_field(axes[i], coords, result.f_recovered,
                   f'α = {alpha:.0e}\nError: {result.error_f_rel*100:.1f}%',
                   vmin=vmin, vmax=vmax)

    plt.suptitle(f'Effect of Regularization Parameter\n{source_name}', fontsize=14)
    plt.tight_layout()
    plt.savefig('../results/regularization_effect.png', dpi=150, bbox_inches='tight')
    print("\nSaved: results/regularization_effect.png")
    plt.close()

    # Plot error vs alpha
    fig, ax = plt.subplots(figsize=(10, 6))

    f_errors = [r.error_f_rel * 100 for r in results]
    u_errors = [r.error_u_rel * 100 for r in results]

    ax.semilogx(alphas, f_errors, 'b-o', label='Source f error (%)', linewidth=2, markersize=8)
    ax.semilogx(alphas, u_errors, 'r-s', label='Solution u error (%)', linewidth=2, markersize=8)

    ax.set_xlabel('Regularization α', fontsize=12)
    ax.set_ylabel('Relative Error (%)', fontsize=12)
    ax.set_title(f'Error vs Regularization Parameter\n{source_name}', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('../results/error_vs_alpha.png', dpi=150, bbox_inches='tight')
    print("Saved: results/error_vs_alpha.png")
    plt.close()

    return results


def visualize_convergence(source_func, source_name, nx=40, alpha=1e-5, noise_level=0.01):
    """Visualize optimization convergence."""

    solver = PoissonInverseSolver(nx=nx, alpha=alpha)
    result = solver.solve(source_func, noise_level=noise_level, verbose=False)

    fig, ax = plt.subplots(figsize=(10, 6))

    iterations = range(1, len(result.objective_history) + 1)
    ax.semilogy(iterations, result.objective_history, 'b-', linewidth=2)

    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Objective J(f)', fontsize=12)
    ax.set_title(f'Optimization Convergence\n{source_name} (α={alpha:.0e})', fontsize=14)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('../results/convergence.png', dpi=150, bbox_inches='tight')
    print("\nSaved: results/convergence.png")
    plt.close()


def visualize_noise_effect(source_func, source_name):
    """Show effect of different noise levels."""

    print(f"\n{'='*60}")
    print(f"Noise Level Study: {source_name}")
    print(f"{'='*60}")

    noise_levels = [0.0, 0.001, 0.005, 0.01, 0.02, 0.05]
    nx = 40
    alpha = 1e-5

    results = []
    for noise in noise_levels:
        print(f"\nnoise = {noise}...")
        solver = PoissonInverseSolver(nx=nx, alpha=alpha)
        result = solver.solve(source_func, noise_level=noise, verbose=False)
        results.append(result)
        coords = solver.get_coordinates()

    # Plot
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    vmin = min(r.f_true.min() for r in results)
    vmax = max(r.f_true.max() for r in results)

    for i, (noise, result) in enumerate(zip(noise_levels, results)):
        plot_field(axes[i], coords, result.f_recovered,
                   f'noise = {noise}\nError: {result.error_f_rel*100:.1f}%',
                   vmin=vmin, vmax=vmax)

    plt.suptitle(f'Effect of Observation Noise\n{source_name} (α={alpha:.0e})', fontsize=14)
    plt.tight_layout()
    plt.savefig('../results/noise_effect.png', dpi=150, bbox_inches='tight')
    print("\nSaved: results/noise_effect.png")
    plt.close()

    return results


def create_summary_figure():
    """Create a summary figure with multiple test cases."""

    print("\n" + "="*60)
    print("Creating Summary Figure")
    print("="*60)

    test_cases = [
        (gaussian_source(), "Gaussian"),
        (two_gaussians_source(), "Two Gaussians"),
        (sinusoidal_source(), "Sinusoidal"),
    ]

    fig, axes = plt.subplots(len(test_cases), 4, figsize=(16, 12))

    for row, (source_func, name) in enumerate(test_cases):
        print(f"\nProcessing {name}...")
        solver = PoissonInverseSolver(nx=40, alpha=1e-5)
        result = solver.solve(source_func, noise_level=0.01, verbose=False)
        coords = solver.get_coordinates()

        # True source
        vmin_f = min(result.f_true.min(), result.f_recovered.min())
        vmax_f = max(result.f_true.max(), result.f_recovered.max())

        plot_field(axes[row, 0], coords, result.f_true, f'{name}: True f',
                   vmin=vmin_f, vmax=vmax_f)
        plot_field(axes[row, 1], coords, result.f_recovered, f'{name}: Recovered f',
                   vmin=vmin_f, vmax=vmax_f)

        vmin_u = min(result.u_true.min(), result.u_recovered.min())
        vmax_u = max(result.u_true.max(), result.u_recovered.max())

        plot_field(axes[row, 2], coords, result.u_true, f'{name}: True u',
                   vmin=vmin_u, vmax=vmax_u)
        plot_field(axes[row, 3], coords, result.u_recovered, f'{name}: Recovered u',
                   vmin=vmin_u, vmax=vmax_u)

        # Add error text
        axes[row, 1].text(0.5, -0.15, f'f error: {result.error_f_rel*100:.1f}%',
                          transform=axes[row, 1].transAxes, ha='center', fontsize=10)
        axes[row, 3].text(0.5, -0.15, f'u error: {result.error_u_rel*100:.2f}%',
                          transform=axes[row, 3].transAxes, ha='center', fontsize=10)

    plt.suptitle('Poisson Inverse Problem: Source Reconstruction Results', fontsize=14)
    plt.tight_layout()
    plt.savefig('../results/summary.png', dpi=150, bbox_inches='tight')
    print("\nSaved: results/summary.png")
    plt.close()


def cross_section_comparison(source_func, source_name, nx=40, alpha=1e-5, noise_level=0.01):
    """Plot cross-sections of true vs recovered fields."""

    solver = PoissonInverseSolver(nx=nx, alpha=alpha)
    result = solver.solve(source_func, noise_level=noise_level, verbose=False)

    from dolfinx import fem
    from dolfinx.geometry import bb_tree, compute_collisions_points, compute_colliding_cells

    # Create line of points at y=0.5
    n_points = 100
    x_line = np.linspace(0, 1, n_points)
    points = np.column_stack([x_line, 0.5*np.ones(n_points), np.zeros(n_points)])

    # Evaluate functions
    f_true_func = solver.get_function(result.f_true)
    f_rec_func = solver.get_function(result.f_recovered)
    u_true_func = solver.get_function(result.u_true)
    u_rec_func = solver.get_function(result.u_recovered)

    domain = solver.domain
    tree = bb_tree(domain, domain.topology.dim)
    cell_candidates = compute_collisions_points(tree, points)
    cells = compute_colliding_cells(domain, cell_candidates, points)

    f_true_line = np.zeros(n_points)
    f_rec_line = np.zeros(n_points)
    u_true_line = np.zeros(n_points)
    u_rec_line = np.zeros(n_points)

    for i in range(n_points):
        if len(cells.links(i)) > 0:
            cell = cells.links(i)[:1]
            f_true_line[i] = f_true_func.eval(points[i:i+1], cell)[0]
            f_rec_line[i] = f_rec_func.eval(points[i:i+1], cell)[0]
            u_true_line[i] = u_true_func.eval(points[i:i+1], cell)[0]
            u_rec_line[i] = u_rec_func.eval(points[i:i+1], cell)[0]

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(x_line, f_true_line, 'b-', label='True f', linewidth=2)
    axes[0].plot(x_line, f_rec_line, 'r--', label='Recovered f', linewidth=2)
    axes[0].set_xlabel('x', fontsize=12)
    axes[0].set_ylabel('f(x, 0.5)', fontsize=12)
    axes[0].set_title('Source Term Cross-Section at y=0.5', fontsize=14)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(x_line, u_true_line, 'b-', label='True u', linewidth=2)
    axes[1].plot(x_line, u_rec_line, 'r--', label='Recovered u', linewidth=2)
    axes[1].set_xlabel('x', fontsize=12)
    axes[1].set_ylabel('u(x, 0.5)', fontsize=12)
    axes[1].set_title('Solution Cross-Section at y=0.5', fontsize=14)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)

    plt.suptitle(f'{source_name}', fontsize=14)
    plt.tight_layout()
    plt.savefig('../results/cross_section.png', dpi=150, bbox_inches='tight')
    print("\nSaved: results/cross_section.png")
    plt.close()


if __name__ == "__main__":
    import os
    os.makedirs('../results', exist_ok=True)
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    print("\n" + "="*70)
    print(" RECONSTRUCTION VISUALIZATION ")
    print("="*70)

    # 1. Single reconstruction visualization
    visualize_single_reconstruction(
        gaussian_source(), "Gaussian Source",
        filename='../results/reconstruction_gaussian.png'
    )

    visualize_single_reconstruction(
        two_gaussians_source(), "Two Gaussians Source",
        filename='../results/reconstruction_two_gaussians.png'
    )

    # 2. Regularization effect
    visualize_regularization_effect(gaussian_source(), "Gaussian Source")

    # 3. Convergence history
    visualize_convergence(gaussian_source(), "Gaussian Source")

    # 4. Noise effect
    visualize_noise_effect(gaussian_source(), "Gaussian Source")

    # 5. Summary figure
    create_summary_figure()

    # 6. Cross-section comparison
    cross_section_comparison(gaussian_source(), "Gaussian Source")

    print("\n" + "="*70)
    print("All visualizations complete!")
    print("Results saved to: results/")
    print("="*70)
