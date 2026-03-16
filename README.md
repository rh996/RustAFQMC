# RustAFQMC
**This codebase is experimental and under active development using automatic agentic research.**
A modern Rust implementation of the **Auxiliary-Field Quantum Monte Carlo (AFQMC)** framework.

## Overview

Rust-ALM is a high-performance, type-safe framework for **Auxiliary-Field Quantum Monte Carlo (AFQMC)** simulations and data analysis. It provides a modular approach to defining lattice models and performing robust error analysis, optimized for modern multi-core architectures.

## Core Principles

-   **Trait-Based Modularity**: Defines models via a flexible `Hamiltonian` trait.
-   **High Performance**: Leverages the `faer` linear algebra library for efficient UDV stabilization and matrix operations.
-   **Native Parallelism**: Built-in multi-threading support using `rayon`.
-   **Integrated Analysis**: Direct implementation of Jackknife resampling, autocorrelation estimation, and Maximum Entropy (MaxEnt) spectral analysis.

## Crate Structure

The project is organized as a Rust workspace:

-   `alm-algebra`: Core types for operators, UDV states, and lattice structures.
-   `alm-core`: Monte Carlo solvers (BSS, Projective) and field update logic.
-   `alm-hamiltonian`: Definitions of physical models (Hubbard, t-V, Kondo, LRC, etc.).
-   `alm-analysis`: Statistical analysis tools and observable management.

## Getting Started

### Prerequisites

-   Rust (stable version, 1.75+)
-   Cargo

### Running the Program

To run the full test suite (including simulation benchmarks):

```bash
cargo test --workspace
```

To run a specific simulation test (e.g., Hubbard 4x4):

```bash
cargo test -p alm-core -- --nocapture
```

## Purpose

This project aims to provide a more maintainable, performant, and developer-friendly alternative to legacy Fortran-based AFQMC codes while maintaining rigorous physical validation against established benchmarks.

This project is built by the framework similar to **Autoresearch** and **Ralph loop**.
