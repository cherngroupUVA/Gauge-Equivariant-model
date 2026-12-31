# Lattice Gauge Theory Simulations and Dataset Generation

This repository provides Julia implementations for numerical simulations of lattice gauge theories and gauge–matter systems. The primary objective is to generate physical observables and simulation datasets for the development and benchmarking of gauge-equivariant machine learning models.

The implementations cover quantum link models, SU(2) and SU(3) gauge–matter systems, and four-dimensional pure gauge theories.

## Repository Structure

```text
.
├── QLM.jl
├── GaugeMatter.jl
├── Topological.jl
└── README.md
```

## Code Overview

### `QLM.jl` — Quantum Link Model

This script implements numerical simulations of the quantum link model (QLM) and generates time-dependent trajectories for studying its dynamics.

**Main functionalities:**

- Numerical simulation of the quantum link model.
- Computation of time-dependent physical configurations.
- Generation and storage of simulation trajectories.
- Preparation of sequential datasets for machine learning applications.

### `GaugeMatter.jl` — Gauge–Matter Models

This script computes physical observables for lattice models describing matter coupled to non-Abelian gauge fields.

**Main functionalities:**

- Support for SU(2) and SU(3) gauge groups.
- Simulation of gauge–matter systems at different particle fillings.
- Computation of system energies.
- Computation of local particle densities.
- Generation of datasets relating gauge-field configurations to physical observables.

The generated datasets can be used to train and benchmark machine learning models that approximate the mapping from gauge fields to gauge-invariant physical observables.

### `Topological.jl` — Four-Dimensional Pure Gauge Theory

This script generates four-dimensional lattice gauge-field configurations and computes their associated physical and topological observables.

**Main functionalities:**

- Generation of four-dimensional lattice gauge fields.
- Computation of the total gauge action.
- Computation of the local topological charge density.
- Extraction and organization of gauge-field features.
- Preparation of input features and target observables for machine learning applications.

## Summary

| Script | Physical system | Primary outputs |
|---|---|---|
| `QLM.jl` | Quantum link model | Time-dependent trajectories |
| `GaugeMatter.jl` | SU(2)/SU(3) gauge–matter models | Energy and particle density |
| `Topological.jl` | Four-dimensional pure gauge theory | Gauge configurations, action, and topological charge density |

## Requirements

All simulation codes are written in Julia.

- [Julia Programming Language](https://julialang.org/)
- Julia packages specified in the import statements of each script.

The required packages can be installed through the Julia package manager.

## Usage

Each simulation script can be executed independently. Before running a simulation, adjust the relevant physical and numerical parameters within the corresponding script, including lattice dimensions, gauge group, coupling constants, particle filling, and simulation parameters, where applicable.

The generated datasets are intended for subsequent analysis and machine learning workflows.

## Research Applications

The codes in this repository are primarily developed for research at the intersection of lattice gauge theory, computational physics, and machine learning, with particular emphasis on:

- Gauge-equivariant graph neural networks.
- Symmetry-preserving machine learning architectures.
- Prediction of gauge-invariant physical observables.
- Learning spatial and temporal correlations in lattice systems.
- Data-driven modeling of lattice gauge theories.

## Citation

If you use this repository or its generated datasets in your research, please cite the associated publication.

