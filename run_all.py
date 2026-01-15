#!/usr/bin/env python
"""
Run all tests and generate all visualizations.
"""

import os
import sys

# Change to project root
project_root = os.path.dirname(os.path.abspath(__file__))
os.chdir(project_root)

# Create results directory
os.makedirs('results', exist_ok=True)

print("="*70)
print(" POISSON INVERSE PROBLEM - FULL TEST SUITE ")
print("="*70)

# Run gradient accuracy test
print("\n\n" + "="*70)
print(" 1. GRADIENT ACCURACY TEST ")
print("="*70)
os.chdir(os.path.join(project_root, 'tests'))
exec(open('test_gradient_accuracy.py').read())

# Run mesh invariance test
print("\n\n" + "="*70)
print(" 2. MESH INVARIANCE TEST ")
print("="*70)
os.chdir(os.path.join(project_root, 'tests'))
exec(open('test_mesh_invariance.py').read())

# Run visualization
print("\n\n" + "="*70)
print(" 3. RECONSTRUCTION VISUALIZATION ")
print("="*70)
os.chdir(os.path.join(project_root, 'scripts'))
exec(open('visualize_reconstruction.py').read())

print("\n\n" + "="*70)
print(" ALL TESTS AND VISUALIZATIONS COMPLETE ")
print("="*70)
print(f"\nResults saved to: {os.path.join(project_root, 'results')}")
print("\nGenerated files:")
for f in sorted(os.listdir(os.path.join(project_root, 'results'))):
    print(f"  - {f}")
