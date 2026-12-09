#ifndef _HERD_MUSA_COMPAT_CXX_CONFIG_H
#define _HERD_MUSA_COMPAT_CXX_CONFIG_H

#include_next <bits/c++config.h>

#if defined(__MUSA_ARCH__)
#undef _GLIBCXX_USE_FLOAT128
#endif

#if defined(__MUSA__) && defined(__clang__) && __clang_major__ < 16
#ifndef __builtin_popcountg
#define __builtin_popcountg(x) __builtin_popcountll(static_cast<unsigned long long>(x))
#endif
#endif

#endif
