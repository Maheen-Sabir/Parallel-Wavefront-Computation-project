#include <iostream>
#include <vector>
#include <random>
#include <cassert>
#include <cmath>
#include <hpc_helpers.hpp>
#include <ff/ff.hpp>
#include <ff/farm.hpp>

using namespace ff;
using namespace std;

int random(const int &min, const int &max) {
    static std::mt19937 generator(117);
    std::uniform_int_distribution<int> distribution(min,max);
    return distribution(generator);
}

void print_matrix(const vector<double> &M, const uint64_t &N) {
    cout << "Matrix (" << N << "x" << N << "):\n";
    for (uint64_t i = 0; i < N; ++i) {
        for (uint64_t j = 0; j < N; ++j) {
            cout << M[i * N + j] << "\t";
        }
        cout << endl;
    }
}

// Dot product function with cubic root
inline double dot_product(const vector<double> &v1, const vector<double> &v2) {
    assert(v1.size() == v2.size());
    double result = 0.0;
    for(size_t i = 0; i < v1.size(); ++i) {
        result += v1[i] * v2[i];
    }
    return cbrt(result);
}

// Worker class for computing a single element in the upper triangular matrix
struct Worker : ff_node_t<pair<uint64_t, uint64_t>> {
    vector<double> &M;
    uint64_t N;
    Worker(vector<double> &matrix, uint64_t size) : M(matrix), N(size) {}

    pair<uint64_t, uint64_t>* svc(pair<uint64_t, uint64_t>* task) {
        uint64_t i = task->first, k = task->second;
       
        if (k > 0) {
            vector<double> v1(k), v2(k);
            for (uint64_t j = 0; j < k; ++j) {
                if (i * N + j >= M.size() || (j + 1) * N + (i + k) >= M.size()) {
                    cerr << "Out of bounds access prevented!\n";
                    return nullptr;
                }
                v1[j] = M[i * N + j];
                v2[j] = M[(j + 1) * N + (i + k)];
            }
            M[i * N + (i + k)] = dot_product(v1, v2);
        }
        

        delete task;
        return nullptr;
    }
};


void parallel_wavefront(vector<double> &M, uint64_t N) {
    for(uint64_t k = 0; k < N; ++k) { // Process each upper diagonal sequentially
        vector<std::unique_ptr<ff_node>> workers;
for(uint64_t i = 0; i < (N - k); ++i) {
    workers.push_back(std::make_unique<Worker>(M, N));  // Use std::make_unique
}

ff_Farm<> farm(std::move(workers)); // Pass unique_ptr vector correctly

        farm.remove_collector(); // We don't need a collector
        farm.set_scheduling_ondemand(); // Avoid unnecessary task stealing overhead

        // Adding the emitter to push tasks to workers
        struct Emitter : ff_node_t<pair<uint64_t, uint64_t>> {
            uint64_t k, N;
            Emitter(uint64_t k, uint64_t N) : k(k), N(N) {}

            pair<uint64_t, uint64_t>* svc(pair<uint64_t, uint64_t>*) {
                for(uint64_t i = 0; i < (N - k); ++i) {
                    ff_send_out(new pair<uint64_t, uint64_t>(i, k));
                }
                return EOS; // End of stream
            }
        };

        Emitter emitter(k, N);
        farm.add_emitter(emitter);

        farm.run_and_wait_end(); // Run farm for current diagonal
    }
}


int main(int argc, char *argv[]) {
    int min = 0, max = 1000;
    uint64_t N = 512;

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

    
    vector<double> M(N * N, -1);
    uint64_t expected_totaltime=0;

    auto init = [&]() {
        for(uint64_t k = 0; k< N; ++k) {
            for(uint64_t i = 0; i< (N-k); ++i) {
	            int t = random(min,max);
		        M[i*N+(i+k)] = t;
                expected_totaltime +=t;
	    }
        }
    };

    //cout << "with -1\n";
    //print_matrix(M, N);
    init();
    std::printf("Estimated compute time ~ %f (ms)\n", expected_totaltime/1000.0);
    //cout << "after initializarion\n";
    //print_matrix(M, N);
    cout << "Starting parallel wavefront computation...\n";
    TIMERSTART(parallel_wavefront);
    parallel_wavefront(M, N);
    TIMERSTOP(parallel_wavefront);
    //print_matrix(M, N);
    cout << "Completed!\n";
    return 0;
}
