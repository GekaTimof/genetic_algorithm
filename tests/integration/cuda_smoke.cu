#include <cuda_runtime.h>

#include <array>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

void checkCuda(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) {
        checkCuda(cudaMalloc(reinterpret_cast<void**>(&m_data), count * sizeof(int)));
    }
    ~DeviceBuffer() { cudaFree(m_data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    int* data() const { return m_data; }

private:
    int* m_data = nullptr;
};

__global__ void writeIndices(int* output, int count) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index < count) {
        output[index] = index * 3 + 7;
    }
}

int main() {
    try {
        int deviceCount = 0;
        checkCuda(cudaGetDeviceCount(&deviceCount));
        if (deviceCount == 0) {
            throw std::runtime_error("No CUDA device available");
        }
        checkCuda(cudaSetDevice(0));
        cudaDeviceProp properties{};
        checkCuda(cudaGetDeviceProperties(&properties, 0));
        int runtimeVersion = 0;
        int driverVersion = 0;
        checkCuda(cudaRuntimeGetVersion(&runtimeVersion));
        checkCuda(cudaDriverGetVersion(&driverVersion));
        std::cout << "device=" << properties.name << '\n'
                  << "compute_capability=" << properties.major << '.' << properties.minor << '\n'
                  << "runtime_version=" << runtimeVersion << '\n'
                  << "driver_api_version=" << driverVersion << '\n';

        constexpr std::array<int, 5> blockSizes{16, 32, 64, 128, 256};
        constexpr std::array<int, 5> counts{1, 17, 257, 1000, 1048579};
        for (const int count : counts) {
            DeviceBuffer output(static_cast<std::size_t>(count));
            std::vector<int> host(static_cast<std::size_t>(count));
            const auto bytes = static_cast<std::size_t>(count) * sizeof(int);
            for (const int threads : blockSizes) {
                checkCuda(cudaMemset(output.data(), 0xff, bytes));
                const int blocks = (count + threads - 1) / threads;
                writeIndices<<<blocks, threads>>>(output.data(), count);
                checkCuda(cudaGetLastError());
                checkCuda(cudaDeviceSynchronize());
                checkCuda(cudaMemcpy(host.data(), output.data(), bytes, cudaMemcpyDeviceToHost));
                for (int index = 0; index < count; ++index) {
                    if (host[static_cast<std::size_t>(index)] != index * 3 + 7) {
                        throw std::runtime_error("GPU mismatch at index " + std::to_string(index));
                    }
                }
                std::cout << "PASS count=" << count << " threads=" << threads << '\n';
            }
        }
        std::cout << "PASS: 25 GPU kernel tests; all output elements verified on CPU\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
