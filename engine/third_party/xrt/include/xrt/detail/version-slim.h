#pragma once
#define XRT_MAJOR(major) ((unsigned int)(major) << 16)
#define XRT_MINOR(minor) ((unsigned int)(minor) << 8)
#define XRT_PATCH(patch) ((unsigned int)(patch))
#define XRT_VERSION(major, minor, patch) (XRT_MAJOR(major) | XRT_MINOR(minor) | XRT_PATCH(patch))
#define XRT_VERSION_CODE XRT_VERSION(2,21,0)
#define XRT_VERSION_MAJOR 2
#define XRT_VERSION_MINOR 21
#define XRT_VERSION_PATCH 0
#define XRT_DRIVER_VERSION XRT_VERSION(2,21,0)
#define XRT_SOVERSION "2.21.0"