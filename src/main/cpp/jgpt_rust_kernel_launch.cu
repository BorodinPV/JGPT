#include "jgpt_rust_kernel_launch.cuh"

#include <cstdlib>
#include <vector>

namespace {
const char* rust_kernel_path() {
    static const char* path = std::getenv("JGPT_RUST_CUDA_CUBIN");
    return path;
}

struct RustLibrary {
    CUlibrary library = nullptr;
    CUresult status;

    RustLibrary() : status(cuInit(0)) {
        if (status == CUDA_SUCCESS) {
            status = cuLibraryLoadFromFile(&library, rust_kernel_path(), nullptr, nullptr, 0, nullptr, nullptr, 0);
        }
    }

    ~RustLibrary() {
        if (library != nullptr) {
            cuLibraryUnload(library);
        }
    }
};

const RustLibrary& rust_library() {
    static const RustLibrary library;
    return library;
}
}

bool jgpt_rust_kernels_enabled() {
    const char* path = rust_kernel_path();
    return path != nullptr && *path != '\0';
}

CUresult jgpt_rust_kernel_lookup(const char* name, CUkernel* kernel) {
    const auto& library = rust_library();
    if (library.status != CUDA_SUCCESS) {
        return library.status;
    }
    return cuLibraryGetKernel(kernel, library.library, name);
}

CUresult jgpt_rust_kernels_prewarm() {
    const auto& library = rust_library();
    if (library.status != CUDA_SUCCESS) {
        return library.status;
    }
    unsigned count = 0;
    auto status = cuLibraryGetKernelCount(&count, library.library);
    if (status != CUDA_SUCCESS) {
        return status;
    }
    std::vector<CUkernel> kernels(count);
    status = cuLibraryEnumerateKernels(kernels.data(), count, library.library);
    if (status != CUDA_SUCCESS) {
        return status;
    }
    for (auto kernel : kernels) {
        CUfunction function = nullptr;
        status = cuKernelGetFunction(&function, kernel);
        if (status != CUDA_SUCCESS) {
            return status;
        }
    }
    return CUDA_SUCCESS;
}
