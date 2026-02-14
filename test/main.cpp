#include <CL/cl.h>
#include <iostream>
#include <vector>
#include <fstream>
#include <sstream>

std::string loadKernel(const char* filename) {
    std::ifstream file(filename);
    std::stringstream buffer;
    buffer << file.rdbuf();
    return buffer.str();
}

int main() {
    const int N = 1024;
    std::vector<float> A(N, 1.0f);
    std::vector<float> B(N, 2.0f);
    std::vector<float> C(N);

    cl_uint numPlatforms;
    clGetPlatformIDs(0, nullptr, &numPlatforms);

    std::vector<cl_platform_id> platforms(numPlatforms);
    clGetPlatformIDs(numPlatforms, platforms.data(), nullptr);

    for (cl_uint i = 0; i < numPlatforms; i++) {
        char buffer[1024];
        clGetPlatformInfo(platforms[i], CL_PLATFORM_NAME,
                      sizeof(buffer), buffer, nullptr);
        std::cout << "Platform " << i << ": " << buffer << std::endl;
    }

    cl_platform_id platform;
    cl_device_id device;
    cl_context context;
    cl_command_queue queue;

    clGetPlatformIDs(1, &platform, nullptr);
    clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 1, &device, nullptr);

    context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, nullptr);
    queue = clCreateCommandQueue(context, device, 0, nullptr);

    cl_mem dA = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                               sizeof(float)*N, A.data(), nullptr);
    cl_mem dB = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                               sizeof(float)*N, B.data(), nullptr);
    cl_mem dC = clCreateBuffer(context, CL_MEM_WRITE_ONLY,
                               sizeof(float)*N, nullptr, nullptr);

    std::string source = loadKernel("vector_add.cl");
    const char* src = source.c_str();
    size_t length = source.size();

    cl_program program = clCreateProgramWithSource(context, 1, &src, &length, nullptr);
    clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr);

    cl_kernel kernel = clCreateKernel(program, "vector_add", nullptr);

    clSetKernelArg(kernel, 0, sizeof(cl_mem), &dA);
    clSetKernelArg(kernel, 1, sizeof(cl_mem), &dB);
    clSetKernelArg(kernel, 2, sizeof(cl_mem), &dC);
    clSetKernelArg(kernel, 3, sizeof(int), &N);

    size_t globalSize = N;
    clEnqueueNDRangeKernel(queue, kernel, 1, nullptr,
                           &globalSize, nullptr,
                           0, nullptr, nullptr);

    clEnqueueReadBuffer(queue, dC, CL_TRUE, 0,
                        sizeof(float)*N, C.data(),
                        0, nullptr, nullptr);

    std::cout << "C[0] = " << C[0] << std::endl;

    clReleaseMemObject(dA);
    clReleaseMemObject(dB);
    clReleaseMemObject(dC);
    clReleaseKernel(kernel);
    clReleaseProgram(program);
    clReleaseCommandQueue(queue);
    clReleaseContext(context);

    return 0;
}

