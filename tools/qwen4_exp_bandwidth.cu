// Device and host-link calibration for the Flash-Next single-sequence measurements.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <vector>

#define CHECK(call)                                                                                                  \
    do {                                                                                                             \
        auto status = (call);                                                                                        \
        if (status != cudaSuccess) {                                                                                 \
            std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(status));                                     \
            std::exit(1);                                                                                            \
        }                                                                                                            \
    } while (0)

__global__ void stream_read(const uint4 *data, unsigned *checksums, unsigned count) {
    unsigned thread = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned value = 0;
    for (unsigned i = thread; i < count; i += gridDim.x * blockDim.x) {
        uint4 words = data[i];
        value += words.x + words.y + words.z + words.w;
    }
    for (int offset = 16; offset; offset >>= 1) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    if (threadIdx.x % 32 == 0)
        checksums[thread / 32] = value;
}

int measure_device() {
    constexpr unsigned bytes = 512u << 20, count = bytes / sizeof(uint4);
    constexpr unsigned threads = 256, blocks = 82 * 16, warps = blocks * threads / 32;
    constexpr unsigned repeats = 32;
    uint4 *source, *destination;
    unsigned *checksums;
    std::vector<unsigned> host(warps);
    CHECK(cudaMalloc(&source, bytes));
    CHECK(cudaMalloc(&destination, bytes));
    CHECK(cudaMalloc(&checksums, warps * sizeof(unsigned)));
    CHECK(cudaMemset(source, 1, bytes));
    cudaEvent_t begin, end;
    CHECK(cudaEventCreate(&begin));
    CHECK(cudaEventCreate(&end));

    std::puts("trial operation ms_per_iteration GB_per_second checksum");
    for (int trial = 0; trial < 8; ++trial) {
        for (int order = 0; order < 2; ++order) {
            bool copy = (trial + order) % 2;
            CHECK(cudaEventRecord(begin));
            for (unsigned r = 0; r < repeats; ++r) {
                if (copy)
                    CHECK(cudaMemcpyAsync(destination, source, bytes, cudaMemcpyDeviceToDevice));
                else
                    stream_read<<<blocks, threads>>>(source, checksums, count);
            }
            CHECK(cudaGetLastError());
            CHECK(cudaEventRecord(end));
            CHECK(cudaEventSynchronize(end));
            float ms;
            CHECK(cudaEventElapsedTime(&ms, begin, end));
            unsigned value = 0;
            if (copy) {
                CHECK(cudaMemcpy(&value, destination + trial, sizeof(value), cudaMemcpyDeviceToHost));
                if (value != 0x01010101u)
                    return 2;
            } else {
                CHECK(cudaMemcpy(host.data(), checksums, host.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
                for (unsigned part : host)
                    value += part;
                if (value != count * 4u * 0x01010101u)
                    return 3;
            }
            double gbps = (copy ? 2. : 1.) * repeats * bytes / (ms * 1e6);
            std::printf("%d %s %.3f %.3f %u\n", trial, copy ? "d2d" : "read", ms / repeats, gbps, value);
        }
    }
    CHECK(cudaEventDestroy(begin));
    CHECK(cudaEventDestroy(end));
    CHECK(cudaFree(checksums));
    CHECK(cudaFree(destination));
    CHECK(cudaFree(source));
    return 0;
}

int measure_pcie() {
    constexpr size_t chunk = 32u << 20, chunks = 4, bytes = chunk * chunks, repeats = 64;
    unsigned char *input, *output, *upload, *download;
    cudaStream_t to_gpu, from_gpu;
    CHECK(cudaHostAlloc(&input, bytes, cudaHostAllocDefault));
    CHECK(cudaHostAlloc(&output, bytes, cudaHostAllocDefault));
    CHECK(cudaMalloc(&upload, bytes));
    CHECK(cudaMalloc(&download, bytes));
    CHECK(cudaStreamCreateWithFlags(&to_gpu, cudaStreamNonBlocking));
    CHECK(cudaStreamCreateWithFlags(&from_gpu, cudaStreamNonBlocking));
    for (size_t i = 0; i < chunks; ++i)
        std::memset(input + i * chunk, 51 + i, chunk);
    CHECK(cudaMemset(download, 117, bytes));
    CHECK(cudaDeviceSynchronize());

    const char *names[] = {"h2d", "d2h", "both"};
    std::puts("trial direction bytes_per_direction seconds GB_per_second_per_direction");
    for (int trial = 0; trial < 6; ++trial) {
        for (int order = 0; order < 3; ++order) {
            int mode = trial % 2 ? 2 - order : order;
            CHECK(cudaMemset(upload, 0, bytes));
            CHECK(cudaDeviceSynchronize());
            std::memset(output, 0, bytes);
            auto begin = std::chrono::steady_clock::now();
            for (size_t i = 0; i < repeats; ++i) {
                size_t offset = (i % chunks) * chunk;
                if (mode != 1)
                    CHECK(cudaMemcpyAsync(upload + offset, input + offset, chunk, cudaMemcpyHostToDevice, to_gpu));
                if (mode != 0)
                    CHECK(
                        cudaMemcpyAsync(output + offset, download + offset, chunk, cudaMemcpyDeviceToHost, from_gpu));
            }
            CHECK(cudaStreamSynchronize(to_gpu));
            CHECK(cudaStreamSynchronize(from_gpu));
            double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
            if (mode != 0) {
                for (size_t i = 0; i < bytes; ++i)
                    if (output[i] != 117)
                        return 2;
            }
            if (mode != 1) {
                CHECK(cudaMemcpy(output, upload, bytes, cudaMemcpyDeviceToHost));
                if (std::memcmp(input, output, bytes))
                    return 3;
            }
            std::printf("%d %s %zu %.9f %.5f\n", trial, names[mode], chunk * repeats, seconds,
                        chunk * repeats / (seconds * 1e9));
        }
    }
    CHECK(cudaStreamDestroy(from_gpu));
    CHECK(cudaStreamDestroy(to_gpu));
    CHECK(cudaFree(download));
    CHECK(cudaFree(upload));
    CHECK(cudaFreeHost(output));
    CHECK(cudaFreeHost(input));
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && !std::strcmp(argv[1], "device"))
        return measure_device();
    if (argc == 2 && !std::strcmp(argv[1], "pcie"))
        return measure_pcie();
    std::fprintf(stderr, "usage: %s device|pcie\n", argv[0]);
    return 1;
}
