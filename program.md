# Rust-ALM Design Document

## 1. Overview
Rust-ALM is a modern reimagining of the Algorithms for Lattice Fermions (ALF) framework. It provides a high-performance, type-safe environment for Auxiliary-Field Quantum Monte Carlo (AFQMC) simulations and subsequent data analysis, optimized for single-node execution.

## 2. Core Architectural Principles
- **Trait-Based Modularity:** Replace Fortran submodules with a `Hamiltonian` trait for extensible model definitions.
- **Shared-Memory Parallelism:** Utilize `rayon` for multi-core scaling (sweeps, parallel tempering, and analysis) without the overhead of MPI.
- **Integrated Analysis:** Port the full suite of ALF analysis tools (Jackknife, MaxEnt, Autocorrelation) as first-class components of the library.
- **Modern Linear Algebra:** Use `faer` for high-performance, cache-friendly UDV decompositions and sparse matrix-vector products.

## 3. System Components

### 3.1. `alm-algebra`
- **Operator Type:** Sparse $P^T O P$ matrix representation.
- **UDV State:** Container for $U, D, V$ matrices with QR-based stabilization.
- **Fourier Transforms:** Specialized FFTs for K-space to R-space conversion of lattice observables.

### 3.2. `alm-core`
- **Solvers:** BSS (Finite T) and Projective (Ground State) Monte Carlo loops.
- **Field Manager:** Logic for Ising, Discrete, and Langevin fields.
- **Update Schemes:** Sequential flips, global moves, and HMC.

### 3.3. `alm-analysis` (Extracted from @ALF/Analysis)
- **Error Analysis:** Implementation of Jackknife resampling and Autocorrelation time estimation.
- **MaxEnt:** A Rust port of the Stochastic and Classic Maximum Entropy spectral functions.
- **Observables:** 
    - `Scalar`: Binning and analysis of scalar quantities.
    - `EqualTime`: Analysis of equal-time lattice correlations (Fourier transforms, background subtraction).
    - `TimeDisplaced`: Analysis of imaginary-time correlations and susceptibilities.
- **Data Converters:** Native HDF5/TOML management to replace legacy shell/Python conversion scripts.

### 3.4. `alm-hamiltonian`
- **Hamiltonian Trait:** Interface for hopping/interaction operators and wavefunctions.
- **Predefined Models:** Hubbard (SU(N)/Mz), Kondo, t-V.

### 3.5. `rust-alm-cli`
- **Unified Workflow:** Combine simulation and analysis into a single executable.
- **Strongly Typed Configuration:** Use TOML with `serde` for parameter validation, replacing legacy Fortran namelists.
- **Auto-Refinement:** Built-in logic to detect common simulation issues (e.g., insufficient bins for analysis) and suggest or apply fixes automatically.

## 4. Rust Program Plan

### Phase 1: Foundation (Weeks 1-3)
- [ ] Initialize workspace.
- [ ] Implement `alm-algebra`: `Operator` struct and UDV stabilization.
- [ ] Port basic `alm-analysis` kernels: Jackknife and Autocorrelation routines.

### Phase 2: Simulation Kernels (Weeks 4-6)
- [ ] Implement `Field` types and BSS/Projective core loops.
- [ ] Add Symmetric Trotter decomposition.
- [ ] Integrate `rayon` for multi-threaded sweeps.

### Phase 3: Analysis Suite (Weeks 7-9)
- [ ] Build `alm-analysis` observable structures (Scalar, EqualTime, TimeDisplaced).
- [ ] Implement Fourier transformation logic for lattice correlations.
- [ ] Port MaxEnt kernels (PH, PP, P channels) and the stochastic solver wrapper.
- [ ] Implement HDF5 data layout for seamless bin storage and retrieval.

### Phase 4: Hamiltonians & Integration (Weeks 10-12)
- [ ] Define the `Hamiltonian` trait.
- [ ] Implement the Hubbard model with validation against ALF benchmarks.
- [ ] Create `rust-alm-cli` for running simulations and post-processing in a unified workflow.
- [ ] Implement auto-refinement logic for simulation parameters.

### Phase 5: Optimization (Weeks 13+)
- [ ] SIMD optimization for linear algebra hot-paths via `faer`.
- [ ] Profile and optimize analysis bottlenecks (especially MaxEnt).

## 5. Technology Stack
- **Language:** Rust 1.75+
- **Linear Algebra:** `faer` (Performance)
- **Parallelism:** `rayon` (Data parallelism)
- **Serialization:** `serde`, `toml`, `hdf5`
- **CLI:** `clap`
