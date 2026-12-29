#include <iostream>
#include <vector>
#include <cmath>
#include <cassert>
#include <random>
#include <hpc_helpers.hpp>
#include <mpi.h>

using namespace std;

int random(const int &min, const int &max) {
	static std::mt19937 generator(117);
	std::uniform_int_distribution<int> distribution(min,max);
	return distribution(generator);
};		

void print_matrix(const std::vector<double> &M, const uint64_t &N, int &rank) {
  std::cout << "Matrix (" << N << "x" << N << "):by "<<rank <<"\n";
    for (uint64_t i = 0; i < N; ++i) {
        for (uint64_t j = 0; j < N; ++j) {
            std::cout << M[i * N + j] << "\t";  // Print each element
        }
        std::cout << std::endl;  // New line after each row
    }
}

// dot_product function: Computes cubic root of dot product
double dot_product(const std::vector<double>& v1, const std::vector<double>& v2) {
    assert(v1.size() == v2.size());
    double result = 0.0;
    for (size_t i = 0; i < v1.size(); ++i)
        result += v1[i] * v2[i];
    return std::cbrt(result);
}

void mpi_parallel_i_wavefront(std::vector<double>& M, const uint64_t& N, int rank, int size) {
    // k loop sequentially process hoti hai (each diagonal)
    for (uint64_t k = 0; k < N; ++k) {
        // For each element in the diagonal
        for (uint64_t i = 0; i < (N - k); ++i) {
            // Assign iteration i to a process using modulus approach
            if (i % size == static_cast<uint64_t>(rank)) {
                std::vector<double> v1(k), v2(k);
                for (uint64_t j = 0; j < k; ++j) {
                    v1[j] = M[i * N + j];
                    v2[j] = M[(j + 1) * N + (i + k)];
                }
                M[i * N + (i + k)] = dot_product(v1, v2);
               
	    }
        }
        // Synchronize the computed diagonal values among all processes.
        // For each diagonal element, broadcast the computed value from the owning process.
        for (uint64_t i = 0; i < (N - k); ++i) {
            double value = 0.0;
            int owner = i % size;  // Using the same assignment rule
            if (rank == owner) {
                value = M[i * N + (i + k)];
	            //print_matrix(M, N,rank);
            }
	     
            MPI_Bcast(&value, 1, MPI_DOUBLE, owner, MPI_COMM_WORLD);
            // Update the matrix on all processes

            M[i * N + (i + k)] = value;

	}
    }

}

int main(int argc, char** argv) {

    MPI_Init(&argc, &argv);
    
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int min    = 0;      // default minimum time (in microseconds)
	int max    = 1000;   // default maximum time (in microseconds)
	uint64_t N = 512;    // default size of the matrix (NxN)
	
	if (argc != 1 && argc != 2 && argc != 4) {
		std::printf("use: %s N [min max]\n", argv[0]);
		std::printf("     N size of the square matrix\n");
		std::printf("     min waiting time (us)\n");
		std::printf("     max waiting time (us)\n");		
		return -1;
	}
	if (argc > 1) {
		N = std::stol(argv[1]);
		if (argc > 2) {
			min = std::stol(argv[2]);
			max = std::stol(argv[3]);
		}
	}

	// allocate the matrix
	std::vector<double> M(N*N, -1.0);

	uint64_t expected_totaltime=0;
	// init function
	auto init=[&]() {
		for(uint64_t k = 0; k< N; ++k) {  
			for(uint64_t i = 0; i< (N-k); ++i) {  
				int t = random(min,max);
				M[i*N+(i+k)] = t;
				expected_totaltime +=t;				
			}
		}
	};
	

	init();
    
    
    std::printf("Estimated compute time ~ %f (ms)\n", expected_totaltime/1000.0);
    TIMERSTART(mpi_parallel_i_wavefront);
    MPI_Barrier(MPI_COMM_WORLD);
    // Call the parallel wavefront computation with MPI parallelism on the i loop
    mpi_parallel_i_wavefront(M, N, rank, size);
    
    MPI_Barrier(MPI_COMM_WORLD);
    TIMERSTOP(mpi_parallel_i_wavefront);
    
   
    if (rank == 0) {
      
        // Optionally, print a small section of the matrix for verification.
        //  print_matrix(M, N, rank);
    }
    
    
    MPI_Finalize();
    return 0;

}
