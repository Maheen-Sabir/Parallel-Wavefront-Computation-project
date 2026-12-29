#include <iostream>
#include <vector>
#include <thread>
#include <random>
#include <cassert>
#include <hpc_helpers.hpp>

int random(const int &min, const int &max) {
	static std::mt19937 generator(117);
	std::uniform_int_distribution<int> distribution(min,max);
	return distribution(generator);
};		
void print_matrix(const std::vector<double> &M, const uint64_t &N) {
    std::cout << "Matrix (" << N << "x" << N << "):\n";
    for (uint64_t i = 0; i < N; ++i) {
        for (uint64_t j = 0; j < N; ++j) {
            std::cout << M[i * N + j] << "\t";  // Print each element
        }
        std::cout << std::endl; 
    }
}

// emulate DotProduct
double dot_product(const std::vector<double> &v1, const std::vector<double> &v2) {
    assert(v1.size() == v2.size());
    double result = 0.0;
    for(size_t i = 0; i < v1.size(); ++i) {
        result += v1[i] * v2[i];
    }
    return std::cbrt(result);   // Taking cubic root of the dot product
}

void sequential_wavefront(std::vector<double> &M, const uint64_t &N) {
    for(uint64_t k = 0; k < N; ++k) { // for each upper diagonal
        for(uint64_t i = 0; i < (N - k); ++i) { // for each element in the diagonal
            std::vector<double> v1(k), v2(k);
            for(uint64_t j = 0; j < k; ++j) {
                v1[j] = M[i * N + j];
				v2[j] = M[(j + 1) * N + (i + k)];
                
            }
            M[i * N + (i + k)] = dot_product(v1, v2);
        }
    }
}


int main(int argc, char *argv[]) {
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
	
	TIMERSTART(sequential_wavefront);
	sequential_wavefront(M, N); 
    TIMERSTOP(sequential_wavefront);
	//print_matrix(M, N);

    return 0;
}
