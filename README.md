# Parallel Wavefront Computation Project

This repository implements and compares **Sequential**, **Shared-Memory (FastFlow)**, and **Distributed-Memory (MPI)** approaches for diagonal wavefront computation on an $N \times N$ matrix, where each upper-diagonal element is computed from a vector dot product followed by a cube root.

## Authors
- [**Javeria Kaleem**](https://github.com/Javeria54)
- [**Maheen Sabir**](https://github.com/Maheen-Sabir)
 

## Project Files
- `sequential.cpp`: Baseline sequential diagonal wavefront implementation.
- `ff-parallel.cpp`: FastFlow `ff_Farm` shared-memory prototype.
- `ff_chunk_parallel.cpp`: FastFlow `ff_Farm` implementation with configurable worker count, chunk size, and on-demand scheduling.
- `mpi-parallel.cpp`: MPI distributed-memory implementation using modulo rank assignment and broadcasts per diagonal.
- `Makefile`: Build rules using `mpicxx -std=c++20 -O3`.
- `test-script.slurm`: Slurm batch script for compiling and running Sequential, FastFlow, and MPI benchmarks.
- `Wavefront_Report.pdf`: Project report with execution time, speedup, and efficiency analysis.

## Prerequisites
- C++20-compatible compiler (`g++` / `mpicxx`)
- MPI implementation (e.g., OpenMPI / MPICH)
- [FastFlow](https://github.com/fastflow/fastflow) headers in `./fastflow` (if running FastFlow targets)
- `hpc_helpers.hpp` in `./include`

## Build & Run

### Using `Makefile`
```bash
make all
