#include <CL/cl.h>
#include <iostream>
#include <vector>
#include <fstream>
#include <sstream>
#include <chrono>
#include <iomanip>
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
        std::cerr << "Error: " << operation << " failed with error code " << err << std::endl;
        exit(1);
    }
}

cl_device_id getGPUDevice(cl_platform_id platform) {
    cl_device_id device = nullptr;
    cl_uint numDevices = 0;
    cl_int err;

    err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, nullptr, &numDevices);
    if (err != CL_SUCCESS || numDevices == 0) {
        std::cerr << "Warning: No GPU devices found, trying CPU..." << std::endl;
        err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_CPU, 1, &device, &numDevices);
        checkError(err, "clGetDeviceIDs");
    } else {
        err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, &numDevices);
        checkError(err, "clGetDeviceIDs");
    }

    char deviceName[256];
    clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(deviceName), deviceName, nullptr);
    std::cout << "GPU: " << deviceName << std::endl;

    return device;
}

void initMatrix(std::vector<cl_half>& matrix, int size) {
    for (int i = 0; i < size; i++) {
        float val = (static_cast<float>(rand()) / RAND_MAX) * 2.0f - 1.0f;
        matrix[i] = float_to_half(val);
    }
}

// Helper functions for matrix initialization

// Run matmul benchmark with OpenCL profiling
double benchmarkMatmul(cl_context context, cl_command_queue queue, cl_kernel kernel,
                       const std::vector<cl_half>& A, const std::vector<cl_half>& B,
                       std::vector<cl_half>& C, int M, int N, int K,
                       size_t localWorkSize0 = 32, size_t localWorkSize1 = 16,
                       int warmup = 3, int iterations = 10) {
    cl_int err;

    // Create buffers
    cl_mem bufferA = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                     sizeof(cl_half) * M * K, (void*)A.data(), &err);
    checkError(err, "clCreateBuffer A");

    cl_mem bufferB = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                     sizeof(cl_half) * K * N, (void*)B.data(), &err);
    checkError(err, "clCreateBuffer B");

    cl_mem bufferC = clCreateBuffer(context, CL_MEM_WRITE_ONLY,
                                     sizeof(cl_half) * M * N, nullptr, &err);
    checkError(err, "clCreateBuffer C");

    // Set kernel arguments
    err = clSetKernelArg(kernel, 0, sizeof(cl_mem), &bufferA);
    checkError(err, "clSetKernelArg A");
    err = clSetKernelArg(kernel, 1, sizeof(cl_mem), &bufferB);
    checkError(err, "clSetKernelArg B");
    err = clSetKernelArg(kernel, 2, sizeof(cl_mem), &bufferC);
    checkError(err, "clSetKernelArg C");
    err = clSetKernelArg(kernel, 3, sizeof(int), &M);
    checkError(err, "clSetKernelArg M");
    err = clSetKernelArg(kernel, 4, sizeof(int), &N);
    checkError(err, "clSetKernelArg N");
    err = clSetKernelArg(kernel, 5, sizeof(int), &K);
    checkError(err, "clSetKernelArg K");

    // Work group size is configurable
    size_t globalWorkSize[2] = {
        static_cast<size_t>(((M + localWorkSize0 - 1) / localWorkSize0) * localWorkSize0),
        static_cast<size_t>(((N + localWorkSize1 - 1) / localWorkSize1) * localWorkSize1)
    };
    size_t localWorkSize[2] = {localWorkSize0, localWorkSize1};

    // Warmup
    for (int i = 0; i < warmup; i++) {
        err = clEnqueueNDRangeKernel(queue, kernel, 2, nullptr, globalWorkSize, localWorkSize, 0, nullptr, nullptr);
        checkError(err, "clEnqueueNDRangeKernel warmup");
    }
    clFinish(queue);

    // Benchmark using OpenCL event profiling
    std::vector<cl_event> events(iterations);
    cl_ulong total_time = 0;

    for (int i = 0; i < iterations; i++) {
        err = clEnqueueNDRangeKernel(queue, kernel, 2, nullptr, globalWorkSize, localWorkSize,
                                      0, nullptr, &events[i]);
        checkError(err, "clEnqueueNDRangeKernel");
    }
    clFinish(queue);

    // Get profiling data from events
    for (int i = 0; i < iterations; i++) {
        cl_ulong start_time, end_time;
        err = clGetEventProfilingInfo(events[i], CL_PROFILING_COMMAND_START, sizeof(cl_ulong), &start_time, nullptr);
        checkError(err, "clGetEventProfilingInfo START");
        err = clGetEventProfilingInfo(events[i], CL_PROFILING_COMMAND_END, sizeof(cl_ulong), &end_time, nullptr);
        checkError(err, "clGetEventProfilingInfo END");
        total_time += (end_time - start_time);
        clReleaseEvent(events[i]);
    }

    // Read result
    err = clEnqueueReadBuffer(queue, bufferC, CL_TRUE, 0, sizeof(cl_half) * M * N,
                               C.data(), 0, nullptr, nullptr);
    checkError(err, "clEnqueueReadBuffer");

    // Cleanup
    clReleaseMemObject(bufferA);
    clReleaseMemObject(bufferB);
    clReleaseMemObject(bufferC);

    // Convert nanoseconds to milliseconds
    double avg_time_ms = (total_time / 1e6) / iterations;
    return avg_time_ms;
}

int main(int argc, char* argv[]) {
    std::cout << "=== Optimized MatMul Performance Test (FP16) ===" << std::endl;

    // Initialize OpenCL
    cl_platform_id platform = nullptr;
    cl_uint numPlatforms = 0;
    cl_int err = clGetPlatformIDs(0, nullptr, &numPlatforms);
    if (err != CL_SUCCESS || numPlatforms == 0) {
        std::cerr << "Error: No OpenCL platform found" << std::endl;
        return 1;
    }

    err = clGetPlatformIDs(1, &platform, nullptr);
    checkError(err, "clGetPlatformIDs");

    cl_device_id device = getGPUDevice(platform);
    cl_context context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
    checkError(err, "clCreateContext");

    cl_command_queue queue = clCreateCommandQueue(context, device, CL_QUEUE_PROFILING_ENABLE, &err);
    checkError(err, "clCreateCommandQueue");

    // Load and build optimized kernel
    std::string kernelSource = readKernelFile("matmul.cl");

    if (kernelSource.empty()) {
        std::cerr << "Error: Cannot load matmul.cl" << std::endl;
        return 1;
    }

    // Build kernel
    const char* source = kernelSource.c_str();
    cl_program program = clCreateProgramWithSource(context, 1, &source, nullptr, &err);
    checkError(err, "clCreateProgramWithSource");

    err = clBuildProgram(program, 1, &device, "", nullptr, nullptr);
    if (err != CL_SUCCESS) {
        char buildLog[4096];
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, sizeof(buildLog), buildLog, nullptr);
        std::cerr << "Build log:\n" << buildLog << std::endl;
        checkError(err, "clBuildProgram");
    }

    cl_kernel kernel = clCreateKernel(program, "matmul", &err);
    checkError(err, "clCreateKernel matmul");

    // Parse test parameters
    int M = 256, N = 4096, K = 14336;
    if (argc >= 4) {
        M = std::stoi(argv[1]);
        N = std::stoi(argv[2]);
        K = std::stoi(argv[3]);
    } else if (argc == 2) {
        // Single K value: [K, 14336] * [14336, 4096]
        M = std::stoi(argv[1]);
        N = 4096;
        K = 14336;
    }

    std::cout << "Matrix: [" << M << ", " << K << "] * [" << K << ", " << N << "] = [" << M << ", " << N << "]" << std::endl;
    std::cout << std::endl;

    // Initialize matrices
    std::vector<cl_half> A(M * K);
    std::vector<cl_half> B(K * N);
    std::vector<cl_half> C(M * N);

    initMatrix(A, M * K);
    initMatrix(B, K * N);

    // Benchmark optimized kernel
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "=== Optimized MatMul Kernel (Multi-Level Tiling) ===" << std::endl;

    double time_ms = benchmarkMatmul(context, queue, kernel, A, B, C, M, N, K, 32, 16);
    double gflops = (2.0 * M * N * K) / (time_ms * 1e6);
    double tflops = gflops / 1000.0;

    std::cout << "Time: " << time_ms << " ms" << std::endl;
    std::cout << "Performance: " << gflops << " GFLOPS (" << tflops << " TFLOPS)" << std::endl;
    std::cout << std::endl;

    // Cleanup
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);

    return 0;
}
