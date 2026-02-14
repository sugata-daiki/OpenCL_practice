#include <CL/cl.h>
#include <iostream>
#include <vector>
#include <chrono>
#include <cstring>

#define CHECK(err) if (err != CL_SUCCESS) { \
    std::cerr << "OpenCL error: " << err << " at line " << __LINE__ << std::endl; \
    exit(1); \
}

const char* kernelSource = R"(
__kernel void vector_add(__global const float* A,
                         __global const float* B,
                         __global float* C,
                         const int N)
{
    int i = get_global_id(0);
    if (i < N) {
        C[i] = A[i] + B[i];
    }
}
)";

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::cout << "Usage: ./vecadd cpu|gpu\n";
        return 0;
    }

    bool useGPU = (std::strcmp(argv[1], "gpu") == 0);

    const int N = 10'000'000;
    std::vector<float> A(N, 1.0f);
    std::vector<float> B(N, 2.0f);
    std::vector<float> C(N, 0.0f);

    cl_int err;

    // --- Platform取得 ---
    cl_uint numPlatforms;
    CHECK(clGetPlatformIDs(0, nullptr, &numPlatforms));
    std::vector<cl_platform_id> platforms(numPlatforms);
    CHECK(clGetPlatformIDs(numPlatforms, platforms.data(), nullptr));

    cl_device_id device = nullptr;
    cl_platform_id chosenPlatform = nullptr;

    for (auto p : platforms) {
        cl_uint numDevices = 0;
        cl_device_type dtype = useGPU ? CL_DEVICE_TYPE_GPU : CL_DEVICE_TYPE_CPU;
        if (clGetDeviceIDs(p, dtype, 1, &device, &numDevices) == CL_SUCCESS) {
            chosenPlatform = p;
            break;
        }
    }

    if (!device) {
        std::cerr << "Requested device not found.\n";
        return 1;
    }

    char deviceName[256];
    clGetDeviceInfo(device, CL_DEVICE_NAME, sizeof(deviceName), deviceName, nullptr);
    std::cout << "Using device: " << deviceName << std::endl;

    // --- Context & Queue ---
    cl_context context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
    CHECK(err);

    cl_command_queue queue =
        clCreateCommandQueue(context, device,
                             CL_QUEUE_PROFILING_ENABLE, &err);
    CHECK(err);

    // --- Buffer作成 ---
    cl_mem dA = clCreateBuffer(context,
                               CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                               sizeof(float)*N, A.data(), &err);
    CHECK(err);

    cl_mem dB = clCreateBuffer(context,
                               CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                               sizeof(float)*N, B.data(), &err);
    CHECK(err);

    cl_mem dC = clCreateBuffer(context,
                               CL_MEM_WRITE_ONLY,
                               sizeof(float)*N, nullptr, &err);
    CHECK(err);

    // --- Program build ---
    cl_program program =
        clCreateProgramWithSource(context, 1, &kernelSource, nullptr, &err);
    CHECK(err);

    err = clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr);

    if (err != CL_SUCCESS) {
        size_t logSize;
        clGetProgramBuildInfo(program, device,
                              CL_PROGRAM_BUILD_LOG, 0, nullptr, &logSize);
        std::vector<char> log(logSize);
        clGetProgramBuildInfo(program, device,
                              CL_PROGRAM_BUILD_LOG, logSize, log.data(), nullptr);
        std::cout << log.data() << std::endl;
        return 1;
    }

    cl_kernel kernel = clCreateKernel(program, "vector_add", &err);
    CHECK(err);

    CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &dA));
    CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &dB));
    CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &dC));
    CHECK(clSetKernelArg(kernel, 3, sizeof(int), &N));

    size_t globalSize = N;

    // --- 実行 ---
    cl_event event;
    CHECK(clEnqueueNDRangeKernel(queue, kernel, 1, nullptr,
                                 &globalSize, nullptr,
                                 0, nullptr, &event));

    clWaitForEvents(1, &event);

    cl_ulong start, end;
    clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_START,
                            sizeof(start), &start, nullptr);
    clGetEventProfilingInfo(event, CL_PROFILING_COMMAND_END,
                            sizeof(end), &end, nullptr);

    double kernelTimeMs = (end - start) * 1e-6;

    // --- 結果取得 ---
    CHECK(clEnqueueReadBuffer(queue, dC, CL_TRUE, 0,
                              sizeof(float)*N, C.data(),
                              0, nullptr, nullptr));

    std::cout << "C[0] = " << C[0] << std::endl;
    std::cout << "Kernel time: " << kernelTimeMs << " ms\n";

    // --- cleanup ---
    clReleaseMemObject(dA);
    clReleaseMemObject(dB);
    clReleaseMemObject(dC);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);

    return 0;
}

