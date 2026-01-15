"""
Utility functions for the Poisson inverse problem solver.
"""

import numpy as np
from mpi4py import MPI
from dolfinx import mesh, fem
from dolfinx.geometry import bb_tree, compute_collisions_points, compute_colliding_cells
from typing import Tuple


def create_mesh(nx: int) -> Tuple[mesh.Mesh, fem.FunctionSpace]:
    """Create a unit square mesh with given resolution."""
    domain = mesh.create_unit_square(MPI.COMM_WORLD, nx, nx)
    V = fem.functionspace(domain, ("Lagrange", 1))
    return domain, V


def evaluate_at_points(func: fem.Function, points: np.ndarray) -> np.ndarray:
    """
    Evaluate a FEM function at specified points.

    Parameters
    ----------
    func : fem.Function
        FEniCSx function to evaluate
    points : np.ndarray
        Points of shape (n_points, 2) or (n_points, 3)

    Returns
    -------
    np.ndarray
        Function values at the points
    """
    domain = func.function_space.mesh

    # Ensure 3D coordinates
    if points.shape[1] == 2:
        points_3d = np.hstack([points, np.zeros((len(points), 1))])
    else:
        points_3d = points

    tree = bb_tree(domain, domain.topology.dim)
    cell_candidates = compute_collisions_points(tree, points_3d)
    cells = compute_colliding_cells(domain, cell_candidates, points_3d)

    values = np.zeros(len(points))
    for i in range(len(points)):
        if len(cells.links(i)) > 0:
            values[i] = func.eval(points_3d[i:i+1], cells.links(i)[:1])[0]
        else:
            values[i] = np.nan

    return values


def gaussian_source(center: Tuple[float, float] = (0.5, 0.5),
                    amplitude: float = 10.0,
                    width: float = 50.0):
    """
    Create a Gaussian source function.

    Parameters
    ----------
    center : tuple
        Center of the Gaussian (x0, y0)
    amplitude : float
        Peak amplitude
    width : float
        Width parameter (larger = narrower peak)

    Returns
    -------
    callable
        Function f(x) for use with FEniCSx interpolate
    """
    x0, y0 = center

    def source(x):
        return amplitude * np.exp(-width * ((x[0] - x0)**2 + (x[1] - y0)**2))

    return source


def two_gaussians_source(centers=((0.3, 0.3), (0.7, 0.7)),
                         amplitudes=(10.0, 8.0),
                         width: float = 50.0):
    """Create a source with two Gaussian bumps."""
    def source(x):
        result = np.zeros_like(x[0])
        for (x0, y0), amp in zip(centers, amplitudes):
            result += amp * np.exp(-width * ((x[0] - x0)**2 + (x[1] - y0)**2))
        return result

    return source


def sinusoidal_source(kx: float = 2.0, ky: float = 2.0, amplitude: float = 10.0):
    """Create a sinusoidal source f(x,y) = A * sin(kx*pi*x) * sin(ky*pi*y)."""
    def source(x):
        return amplitude * np.sin(kx * np.pi * x[0]) * np.sin(ky * np.pi * x[1])

    return source
