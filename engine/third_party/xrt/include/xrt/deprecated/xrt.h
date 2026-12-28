#pragma once
/* Minimal shim for XRT 2.21 C++ headers on Windows (NPU bring-up).
 * Provides handle typedefs normally from the full deprecated XRT C API. */
#include <stdint.h>
#include <stddef.h>

#ifndef XCL_DRIVER_DLLESPEC
# if defined(_WIN32)
#  ifdef XCL_DRIVER_DLL_EXPORT
#   define XCL_DRIVER_DLLESPEC __declspec(dllexport)
#  else
#   define XCL_DRIVER_DLLESPEC __declspec(dllimport)
#  endif
# else
#  define XCL_DRIVER_DLLESPEC __attribute__((visibility("default")))
# endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef void * xclDeviceHandle;
#ifndef _XCL_BUFFER_HANDLE_DEFINED
# if defined(_WIN32)
typedef unsigned int xclBufferHandle;
# else
typedef void * xclBufferHandle;
# endif
# define _XCL_BUFFER_HANDLE_DEFINED
#endif

#ifndef _XCL_BUFFER_EXPORT_HANDLE_DEFINED
# if defined(_WIN32)
typedef int32_t xclBufferExportHandle;
# else
typedef uint64_t xclBufferExportHandle;
# endif
# define _XCL_BUFFER_EXPORT_HANDLE_DEFINED
#endif

/* Sync direction (matches xrt_mem.h / XRT C API). */
#ifndef XCL_BO_SYNC_BO_TO_DEVICE
enum xclBOSyncDirection {
    XCL_BO_SYNC_BO_TO_DEVICE   = 0,
    XCL_BO_SYNC_BO_FROM_DEVICE = 1,
    XCL_BO_SYNC_BO_GMIO_TO_AIE = 2,
    XCL_BO_SYNC_BO_AIE_TO_GMIO = 3
};
#endif

#ifdef __cplusplus
}
#endif