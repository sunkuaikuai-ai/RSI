// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Test-only vendor API interposition; production never reads these variables.
#include <hipblaslt/hipblaslt.h>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <dlfcn.h>

namespace {
std::atomic<int> creates{0},destroys{0};
void* vendor_library() {
    // ctypes loads the helper and its DTK dependency with RTLD_LOCAL; they
    // need not appear in the preload object's RTLD_NEXT lookup scope.
    static void* library=dlopen("/opt/dtk/lib/libhipblaslt.so",RTLD_NOW|RTLD_LOCAL);
    return library;
}
}
extern "C" void int8_test_reset() {creates=0;destroys=0;}
extern "C" int int8_test_creates() {return creates.load();}
extern "C" int int8_test_destroys() {return destroys.load();}
extern "C" hipblasStatus_t hipblasLtCreate(hipblasLtHandle_t* handle) {
    const int call=++creates;
    const char* threshold=std::getenv("INT8_TEST_LT_FAIL_FROM");
    if(threshold && call>=std::atoi(threshold)) {
        *handle=nullptr;
        const char* kind=std::getenv("INT8_TEST_LT_FAILURE");
        return kind && std::strcmp(kind,"alloc")==0 ? HIPBLAS_STATUS_ALLOC_FAILED
                                                    : HIPBLAS_STATUS_INTERNAL_ERROR;
    }
    using Function=hipblasStatus_t(*)(hipblasLtHandle_t*);
    static auto real=reinterpret_cast<Function>(dlsym(vendor_library(),"hipblasLtCreate"));
    if(!real) {std::fprintf(stderr,"test shim cannot load DTK hipblasLtCreate\n");return HIPBLAS_STATUS_INTERNAL_ERROR;}
    return real(handle);
}
extern "C" hipblasStatus_t hipblasLtDestroy(hipblasLtHandle_t handle) {
    ++destroys;
    using Function=hipblasStatus_t(*)(hipblasLtHandle_t);
    static auto real=reinterpret_cast<Function>(dlsym(vendor_library(),"hipblasLtDestroy"));
    if(!real) {std::fprintf(stderr,"test shim cannot load DTK hipblasLtDestroy\n");return HIPBLAS_STATUS_INTERNAL_ERROR;}
    return real(handle);
}
