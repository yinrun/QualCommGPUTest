// Test program for llama.cpp style kernel
// Compares baseline (matmul.cl) with llama.cpp style implementation

#include <CL/cl.h>
#include <iostream>
#include <vector>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <cstdlib>
#include <cmath>
#include <cstdint>

// Half precision (fp16) support
typedef uint16_t cl_half;

// Convert float to half (fp16)
cl_half float_to_half(float f) {
    uint32_t x = *((uint32_t*)&f);
    uint32_t sign = (x >> 16) & 0x8000;
    uint32_t exp = (x >> 23) & 0xff;
    uint32_t mantissa = x & 0x7fffff;

    if (exp == 0xff) {
        return sign | 0x7c00 | (mantissa ? 0x200 : 0);
    }
    if (exp == 0) {
        return sign;
    }

    int32_t new_exp = exp - 127 + 15;
    if (new_exp >= 31) {
        return sign | 0x7c00;
    }
    if (new_exp <= 0) {
        return sign;
    }

    return sign | (new_exp << 10) | (mantissa >> 13);
}

// Convert half to float (fp16 to fp32)
float half_to_float(cl_half h) {
    uint32_t sign = (h & 0x8000) << 16;
    uint32_t exp = (h & 0x7c00) >> 10;
    uint32_t mantissa = h & 0x3ff;

    if (exp == 0x1f) {
        return *((float*)&sign) + (mantissa ? 0.0f/0.0f : 1.0f/0.0f);
    }
    if (exp == 0) {
        if (mantissa == 0) return *((float*)&sign);
        exp = 1;
        while ((mantissa & 0x400) == 0) {
            mantissa <<= 1;
            exp--;
        }
        mantissa &= 0x3ff;
    }

    uint32_t new_exp = (exp + 127 - 15) << 23;
    uint32_t new_mantissa = mantissa << 13;
    uint32_t result = sign | new_exp | new_mantissa;
    return *((float*)&result);
}

// Helper functions
std::string readKernelFile(const char* filename) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Cannot open kernel file " << filename << std::endl;
        return "";
    }
    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

void checkError(cl_int err, const char* operation) {
    if (err != CL_SUCCESS) {
        std::cerr << "Error: " << operation << " failed (" << err << ")" << std::endl;
        exit(1);
    }
}

cl_device_id getGPUDevice(cl_platform_id platform) {
    cl_uint numDevices;
    clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, nullptr, &numDevices);
    if (numDevices == 0) {
        std::cerr << "Error: No GPU device found" << std::endl;
        exit(1);
    }
    cl_device_id* devices = new cl_device_id[numDevices];
    clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, numDevices, devices, nullptr);
    cl_device_id device = devices[0];
    delete[] devices;
    return device;
}

void initMatrix(std::vector<cl_half>& matrix, int size) {
    for (int i = 0; i < size; i++) {
        float val = (static_cast<float>(rand()) / RAND_MAX) * 2.0f - 1.0f;
        matrix[i] = float_to_half(val);
    }
}

double benchmarkMatmul(cl_context context, cl_command_queue queue, cl_kernel kernel,
                      const std::vector<cl_half>& A, const std::vector<cl_half>& B,
                      std::vector<cl_half>& C, int M, int N, int K,
                      size_t* globalSize, size_t* localSize) {
    cl_int err;

    // Create buffers
    cl_mem bufA = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                  sizeof(cl_half) * M * K, (void*)A.data(), &err);
    checkError(err, "clCreateBuffer A");

    cl_mem bufB = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                  sizeof(cl_half) * K * N, (void*)B.data(), &err);
    checkError(err, "clCreateBuffer B");

    cl_mem bufC = clCreateBuffer(context, CL_MEM_WRITE_ONLY,
                                  sizeof(cl_half) * M * N, nullptr, &err);
    checkError(err, "clCreateBuffer C");

    // Set kernel arguments
    err = clSetKernelArg(kernel, 0, sizeof(cl_mem), &bufA);
    checkError(err, "clSetKernelArg A");
    err = clSetKernelArg(kernel, 1, sizeof(cl_mem), &bufB);
    checkError(err, "clSetKernelArg B");
    err = clSetKernelArg(kernel, 2, sizeof(cl_mem), &bufC);
    checkError(err, "clSetKernelArg C");
    err = clSetKernelArg(kernel, 3, sizeof(int), &M);
    checkError(err, "clSetKernelArg M");
    err = clSetKernelArg(kernel, 4, sizeof(int), &N);
    checkError(err, "clSetKernelArg N");
    err = clSetKernelArg(kernel, 5, sizeof(int), &K);
    checkError(err, "clSetKernelArg K");

    // Warmup
    for (int i = 0; i < 3; i++) {
        err = clEnqueueNDRangeKernel(queue, kernel, 2, nullptr, globalSize, localSize, 0, nullptr, nullptr);
        checkError(err, "clEnqueueNDRangeKernel");
        clFinish(queue);
    }

    // Benchmark
    const int iterations = 10;
    cl_event events[iterations];
    cl_ulong totalTime = 0;

    for (int i = 0; i < iterations; i++) {
        err = clEnqueueNDRangeKernel(queue, kernel, 2, nullptr, globalSize, localSize, 0, nullptr, &events[i]);
        checkError(err, "clEnqueueNDRangeKernel");
    }
    clFinish(queue);

    for (int i = 0; i < iterations; i++) {
        cl_ulong startTime, endTime;
        clGetEventProfilingInfo(events[i], CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &startTime, nullptr);
        clGetEventProfilingInfo(events[i], CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &endTime, nullptr);
        totalTime += (endTime - startTime);
        clReleaseEvent(events[i]);
    }

    double avgTime = (double)totalTime / iterations / 1e6; // Convert to milliseconds

    // Cleanup
    clReleaseMemObject(bufA);
    clReleaseMemObject(bufB);
    clReleaseMemObject(bufC);

    return avgTime;
}

int main(int argc, char* argv[]) {
    cl_int err;

    // Get platform
    cl_platform_id platform;
    err = clGetPlatformIDs(1, &platform, nullptr);
    checkError(err, "clGetPlatformIDs");

    // Get device
    cl_device_id device = getGPUDevice(platform);

    // Print device info
    char deviceName[128];
    clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(deviceName), deviceName, nullptr);
    std::cout << "GPU: " << deviceName << std::endl;

    // Create context
    cl_context context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
    checkError(err, "clCreateContext");

    cl_command_queue queue = clCreateCommandQueue(context, device, CL_QUEUE_PROFILING_ENABLE, &err);
    checkError(err, "clCreateCommandQueue");

    // Parse test parameters
    int M = 256, N = 4096, K = 14336;
    if (argc >= 4) {
        M = std::stoi(argv[1]);
        N = std::stoi(argv[2]);
        K = std::stoi(argv[3]);
    } else if (argc == 2) {
        M = std::stoi(argv[1]);
        N = 4096;
        K = 14336;
    }

    std::cout << "Matrix: [" << M << ", " << K << "] * [" << K << ", " << N << "] = [" << M << ", " << N << "]" << std::endl;
    std::cout << std::endl;

    // Initialize matrices
    std::vector<cl_half> A(M * K);
    std::vector<cl_half> B(K * N);
    std::vector<cl_half> C_baseline(M * N);
    std::vector<cl_half> C_llama(M * N);

    initMatrix(A, M * K);
    initMatrix(B, K * N);

    std::cout << std::fixed << std::setprecision(3);

    // Test baseline kernel
    std::cout << "=== Baseline Kernel (matmul.cl) ===" << std::endl;
    std::string baselineSource = readKernelFile("matmul.cl");
    if (baselineSource.empty()) {
        std::cerr << "Error: Cannot load matmul.cl" << std::endl;
        return 1;
    }

    const char* baselineSrc = baselineSource.c_str();
    cl_program baselineProgram = clCreateProgramWithSource(context, 1, &baselineSrc, nullptr, &err);
    checkError(err, "clCreateProgramWithSource baseline");

    err = clBuildProgram(baselineProgram, 1, &device, "", nullptr, nullptr);
    if (err != CL_SUCCESS) {
        char buildLog[4096];
        clGetProgramBuildInfo(baselineProgram, device, CL_PROGRAM_BUILD_LOG, sizeof(buildLog), buildLog, nullptr);
        std::cerr << "Build log:\n" << buildLog << std::endl;
        checkError(err, "clBuildProgram baseline");
    }

    cl_kernel baselineKernel = clCreateKernel(baselineProgram, "matmul", &err);
    checkError(err, "clCreateKernel baseline");

    size_t baselineGlobalSize[2] = {(size_t)M, (size_t)N};
    size_t baselineLocalSize[2] = {32, 16};
    double baselineTime = benchmarkMatmul(context, queue, baselineKernel, A, B, C_baseline, M, N, K, baselineGlobalSize, baselineLocalSize);
    double baselineGflops = (2.0 * M * N * K) / (baselineTime * 1e6);
    std::cout << "Time: " << baselineTime << " ms" << std::endl;
    std::cout << "Performance: " << baselineGflops << " GFLOPS" << std::endl;
    std::cout << std::endl;

    // Test llama.cpp style kernel
    std::cout << "=== llama.cpp Style Kernel (matmul_llama_style.cl) ===" << std::endl;
    std::string llamaSource = readKernelFile("matmul_llama_style.cl");
    if (llamaSource.empty()) {
        std::cerr << "Error: Cannot load matmul_llama_style.cl" << std::endl;
        return 1;
    }

    const char* llamaSrc = llamaSource.c_str();
    cl_program llamaProgram = clCreateProgramWithSource(context, 1, &llamaSrc, nullptr, &err);
    checkError(err, "clCreateProgramWithSource llama");

    err = clBuildProgram(llamaProgram, 1, &device, "", nullptr, nullptr);
    if (err != CL_SUCCESS) {
        char buildLog[4096];
        clGetProgramBuildInfo(llamaProgram, device, CL_PROGRAM_BUILD_LOG, sizeof(buildLog), buildLog, nullptr);
        std::cerr << "Build log:\n" << buildLog << std::endl;
        checkError(err, "clBuildProgram llama");
    }

    cl_kernel llamaKernel = clCreateKernel(llamaProgram, "matmul_llama_style", &err);
    checkError(err, "clCreateKernel llama");

    // llama.cpp style: work group is 128 (1D), global size is number of blocks
    // Each block is 64x64, so we need (M+63)/64 blocks in M, (N+63)/64 blocks in N
    size_t llamaGlobalSize[2] = {(size_t)((M + 63) / 64), (size_t)((N + 63) / 64)};
    size_t llamaLocalSize[2] = {128, 1};  // 128 work items in 1D
    double llamaTime = benchmarkMatmul(context, queue, llamaKernel, A, B, C_llama, M, N, K, llamaGlobalSize, llamaLocalSize);
    double llamaGflops = (2.0 * M * N * K) / (llamaTime * 1e6);
    std::cout << "Time: " << llamaTime << " ms" << std::endl;
    std::cout << "Performance: " << llamaGflops << " GFLOPS" << std::endl;
    std::cout << std::endl;

    // Compare results
    std::cout << "=== Comparison ===" << std::endl;
    double improvement = ((llamaGflops - baselineGflops) / baselineGflops) * 100.0;
    std::cout << "Baseline:   " << baselineGflops << " GFLOPS" << std::endl;
    std::cout << "llama style: " << llamaGflops << " GFLOPS" << std::endl;
    std::cout << "Improvement: " << std::showpos << improvement << "%" << std::noshowpos << std::endl;
    std::cout << "Speedup:    " << (baselineTime / llamaTime) << "x" << std::endl;
    std::cout << std::endl;

    // Verify correctness (simple check)
    bool correct = true;
    int diffCount = 0;
    const float tolerance = 0.1f;
    for (int i = 0; i < M * N && diffCount < 10; i++) {
        float baselineVal = half_to_float(C_baseline[i]);
        float llamaVal = half_to_float(C_llama[i]);
        if (std::abs(baselineVal - llamaVal) > tolerance) {
            if (diffCount == 0) {
                std::cout << "Warning: Results differ (showing first 10 differences):" << std::endl;
            }
            std::cout << "  C[" << i << "]: baseline=" << baselineVal << ", llama=" << llamaVal << std::endl;
            diffCount++;
            correct = false;
        }
    }
    if (correct) {
        std::cout << "✓ Results match (within tolerance)" << std::endl;
    } else {
        std::cout << "✗ Results differ!" << std::endl;
    }

    // Cleanup
    clReleaseKernel(baselineKernel);
    clReleaseProgram(baselineProgram);
    clReleaseKernel(llamaKernel);
    clReleaseProgram(llamaProgram);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);

    return 0;
}
