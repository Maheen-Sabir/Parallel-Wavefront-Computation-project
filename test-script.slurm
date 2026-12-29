#!/bin/bash
#SBATCH --job-name=wavefront_calculation   # Job name
#SBATCH --output=wavefront_output.txt      # Output file name with job ID
#SBATCH --error=wavefront_error.txt        # Error file name with job ID
#SBATCH --nodes=4                          # Number of nodes
#SBATCH --ntasks=8                 	   # Total number of MPI tasks



# Parameters for running the MPI program
N=512                              # Size of the matrix
min=0                               # Minimum random value
max=1000                            # Maximum random value

# Compile the Sequential program
echo "========== Wavefront computation Sequential =========="
g++ -std=c++20 -I ./include sequential.cpp -o sequential

# Run the sequential wavefront computation program
./sequential 

  
# Compile the FastFlow-based program
echo "========== Wavefront computation via FastFlow =========="
g++ -std=c++20 -I ./include  -I ./fastflow   -DNO_DEFAULT_MAPPING ff-parallel.cpp -o ff-parallel

# Run the FastFlow-based wavefront computation program
./ff-parallel
 
# Compile the FastFlow with no of worker and chunksize  program
echo "========== Wavefront computation via FastFlow =========="
g++ -std=c++20 -I ./include  -I ./fastflow   -DNO_DEFAULT_MAPPING ff_chunk_parallel.cpp -o ff_chunk_parallel

# Run the FastFlow-based wavefront computation program
./ff_chunk_parallel 500 0 100 10 10 


# Compile the MPI-based program
mpicxx --version
mpicxx -Wall -O3  -std=c++20 -I ./include mpi-parallel.cpp -o mpi-parallel
make mpi-parallel

# Run the MPI program
echo "========== Wavefront computation via MPI =========="
mpirun -n 8 ./mpi-parallel $N $min $max

