// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2022 Xilinx, Inc. All rights reserved.

#ifndef XRT_DETAIL_ANY_H
#define XRT_DETAIL_ANY_H

#ifdef __cplusplus

// Prefer std::any when compiling as C++17 (also handle MSVC which reports
// __cplusplus as 199711L unless /Zc:__cplusplus is set).
#if (defined(_MSVC_LANG) && _MSVC_LANG >= 201703L) || (!defined(_MSVC_LANG) && __cplusplus >= 201703L)
# include <any>
// forward declare boost::any for backwards compatibility
// with binaries compiled with xrt <= 2.12.x
namespace boost { class any; }
#else
// binaries compiled with c++14 require boost::any definition
// in xrt_device.h
# include <boost/any.hpp>
#endif

namespace xrt { namespace detail {

#if (defined(_MSVC_LANG) && _MSVC_LANG >= 201703L) || (!defined(_MSVC_LANG) && __cplusplus >= 201703L)
using any = std::any;
#else
# define XRT_NO_STD_ANY
using any = boost::any;
#endif

}} // detail, xrt

#endif

#endif