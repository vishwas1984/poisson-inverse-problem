# Poisson Inverse Problem Solver

A FEniCSx-based solver for the inverse source problem in Poisson's equation. Given noisy observations of the solution, recover the source term using adjoint-based optimization with Tikhonov regularization.

## Problem Formulation

**Forward Problem:**
```
-Δu = f   in Ω = [0,1]²
 u = 0    on ∂Ω
```

**Inverse Problem:**
Given noisy observations `u_obs ≈ u(f_true) + noise`, find `f` that minimizes:

```
J(f) = ½‖u(f) - u_obs‖²_L² + (α/2)‖f‖²_L²
```

where α is the Tikhonov regularization parameter.

## Features

- Adjoint-based gradient computation for efficient optimization
- L-BFGS-B optimization with scipy
- Mesh-invariant gradient formulation via Riesz map
- Comprehensive test suite:
  - Gradient accuracy verification via finite differences
  - Mesh invariance tests
- Visualization tools for reconstruction analysis

## Installation

### Prerequisites

Install FEniCSx via conda:

```bash
conda create -n fenics-env -c conda-forge fenics-dolfinx python=3.12
conda activate fenics-env
conda install -c conda-forge scipy matplotlib
```

### Clone Repository

```bash
git clone https://github.com/yourusername/poisson-inverse-problem.git
cd poisson-inverse-problem
```

## Usage

### Basic Example

```python
from src.solver import PoissonInverseSolver
from src.utils import gaussian_source

# Create solver
solver = PoissonInverseSolver(nx=40, alpha=1e-5)

# Define true source
source = gaussian_source(center=(0.5, 0.5), amplitude=10.0, width=50.0)

# Solve inverse problem
result = solver.solve(source, noise_level=0.01)

print(f"Source error: {result.error_f_rel*100:.1f}%")
print(f"Solution error: {result.error_u_rel*100:.2f}%")
```

### Running Tests

```bash
# Test gradient accuracy
cd tests
python test_gradient_accuracy.py

# Test mesh invariance
python test_mesh_invariance.py
```

### Generate Visualizations

```bash
cd scripts
python visualize_reconstruction.py
```

## Project Structure

```
poisson-inverse-problem/
├── src/
│   ├── __init__.py
│   ├── solver.py          # Main inverse problem solver
│   └── utils.py           # Utility functions
├── tests/
│   ├── test_gradient_accuracy.py    # Finite difference verification
│   └── test_mesh_invariance.py      # Mesh convergence tests
├── scripts/
│   └── visualize_reconstruction.py  # Visualization scripts
├── results/               # Output directory for plots
├── README.md
└── requirements.txt
```

## Mathematical Background

### Adjoint Method

The gradient of the objective is computed efficiently using the adjoint method:

1. **Forward solve:** `-Δu = f` with `u = 0` on boundary
2. **Compute misfit:** `r = u - u_obs`
3. **Adjoint solve:** `-Δp = r` with `p = 0` on boundary
4. **Gradient:** `∇J = p + αf`

This requires only 2 PDE solves per gradient evaluation, regardless of the parameter dimension.

### Mesh Invariance

The gradient is computed using the L² Riesz representation to ensure mesh invariance:

```
M * grad = ∫(p + αf)φᵢ dx
```

where M is the mass matrix. This ensures the gradient converges under mesh refinement.

## Results

### Reconstruction Example

With 1% noise and α = 10⁻⁵:
- Source term f: ~30% relative L² error
- Solution u: ~3% relative L² error

The solution is recovered more accurately than the source term - this is expected as the inverse problem is ill-posed.

### Gradient Verification

The adjoint gradient matches finite differences to machine precision:
- Forward difference: O(h) convergence
- Central difference: O(h²) convergence

### Mesh Invariance

The gradient converges with O(h²) accuracy under mesh refinement, confirming proper formulation.

## References

1. Borzì, A., & Schulz, V. (2011). Computational optimization of systems governed by partial differential equations.
2. Hinze, M., Pinnau, R., Ulbrich, M., & Ulbrich, S. (2008). Optimization with PDE constraints.
3. FEniCSx documentation: https://docs.fenicsproject.org/

## License

MIT License
