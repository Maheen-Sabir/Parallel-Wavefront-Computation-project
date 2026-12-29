
#include <iostream>
#include <vector>
#include <random>
#include <thread>
#include <cassert>
#include <cmath>
#include <memory>
#include <hpc_helpers.hpp>
#include <ff/ff.hpp>
#include <ff/farm.hpp>

using namespace ff;
using namespace std;

int random(const int &min, const int &max) {
    static std::mt19937 generator(117);
    std::uniform_int_distribution<int> distribution(min, max);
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

inline double dot_product(const vector<double> &v1, const vector<double> &v2) {
    assert(v1.size() == v2.size());
    double result = 0.0;
    for (size_t i = 0; i < v1.size(); ++i) {
        result += v1[i] * v2[i];
    }
    return cbrt(result);
}

// Define Task and TaskChunk structures.
struct Task {
    uint64_t i;
    uint64_t k;
};

struct TaskChunk {
    std::vector<Task> tasks;
};

// Worker class that processes a chunk of tasks.
struct Worker : ff_node_t<TaskChunk> {
    vector<double> &M;
    uint64_t N;
    Worker(vector<double> &matrix, uint64_t size) : M(matrix), N(size) {}

    TaskChunk* svc(TaskChunk* taskChunk) {
        for (const auto &task : taskChunk->tasks) {
          // std::cout << "Worker " << std::this_thread::get_id()
          //          << " processing task: i = " << task.i
          //          << ", k = " << task.k << std::endl;
          uint64_t i = task.i;
            uint64_t k = task.k;
            if (k > 0) {
                vector<double> v1(k), v2(k);
                for (uint64_t j = 0; j < k; ++j) {
                    if (i * N + j >= M.size() || (j + 1) * N + (i + k) >= M.size()) {
                        cerr << "Out of bounds access prevented!\n";
                        continue;
                    }
                    v1[j] = M[i * N + j];
                    v2[j] = M[(j + 1) * N + (i + k)];
                }
                M[i * N + (i + k)] = dot_product(v1, v2);
            }
        }
        delete taskChunk;
        return GO_ON;
    }
};

// Emitter class that groups tasks into chunks.
struct Emitter : ff_node_t<TaskChunk> {
    uint64_t k, N;
    const size_t CHUNK_SIZE;
    Emitter(uint64_t k, uint64_t N, size_t chunkSize)
        : k(k), N(N), CHUNK_SIZE(chunkSize) {}

    TaskChunk* svc(TaskChunk*) {
        TaskChunk* chunk = new TaskChunk();
        for (uint64_t i = 0; i < (N - k); ++i) {
            chunk->tasks.push_back(Task{i, k});
            if (chunk->tasks.size() == CHUNK_SIZE) {
                ff_send_out(chunk);
                // Set pointer to nullptr to avoid double deletion.
                chunk = new TaskChunk();
            }
        }
        // If there are remaining tasks in the chunk, send them out.
        if (!chunk->tasks.empty()) {
            ff_send_out(chunk);
            // Prevent deletion since ownership has been transferred.
            chunk = nullptr;
        }
        if (chunk)
            delete chunk;
        return EOS; // End of stream.
    }
};

void parallel_wavefront(vector<double> &M, uint64_t N, uint64_t n_worker,uint64_t chunk) {
    const uint64_t num_workers = n_worker;  // Fixed number of worker threads.
    const uint64_t CHUNK_SIZE = chunk;  // Number of tasks per chunk.

    for (uint64_t k = 0; k < N; ++k) { // For each upper diagonal.
        vector<std::unique_ptr<ff_node>> workers;
        for (size_t i = 0; i < num_workers; ++i) {
            workers.push_back(std::make_unique<Worker>(M, N));
        }
        ff_Farm<> farm(std::move(workers));
        farm.remove_collector();      // Collector not needed.
        farm.set_scheduling_ondemand(); // On-demand scheduling.

        // Initialize the emitter with the current diagonal index.
        Emitter emitter(k, N, CHUNK_SIZE);
        farm.add_emitter(emitter);

        farm.run_and_wait_end();
    }
}

int main(int argc, char *argv[]) {

    //default values of arguments
    uint64_t N = 512;
    int min = 0;
    int max = 1000;
    uint64_t num_workers = 8;  
    uint64_t CHUNK_SIZE = 10;

    if (argc != 1 && argc != 2 && argc != 6) {
        std::printf("use: %s N [min max]\n", argv[0]);
        std::printf("     N size of the square matrix\n");
        std::printf("     min waiting time (us)\n");
        std::printf("     max waiting time (us)\n");
        std::printf("     number of worker \n");
        std::printf("     chunk size \n");
        return -1;
    }

    if (argc > 1) {
        N = std::stol(argv[1]);
        if (argc > 2) {
            min = std::stol(argv[2]);
            max = std::stol(argv[3]);
            num_workers= std::stol(argv[4]);
            CHUNK_SIZE= std::stol(argv[5]);
        }
    }

    vector<double> M(N * N, -1);
    uint64_t expected_totaltime = 0;

    auto init = [&]() {
        for (uint64_t k = 0; k < N; ++k) {
            for (uint64_t i = 0; i < (N - k); ++i) {
                int t = random(min, max);
                M[i * N + (i + k)] = t;
                expected_totaltime += t;
            }
        }
    };

    init();
    std::printf("Estimated compute time ~ %f (ms)\n", expected_totaltime / 1000.0);
    cout << "Starting parallel wavefront computation...\n";
    TIMERSTART(parallel_wavefront);
    parallel_wavefront(M, N,num_workers,CHUNK_SIZE);
    TIMERSTOP(parallel_wavefront);
    //print_matrix(M,N);
    cout << "Completed!\n";
    return 0;
}