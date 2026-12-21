#pragma once
#include <sys/resource.h>
#define MAP_FAILED nullptr
#define mmap(a,n,c,d,e,f) VirtualAlloc(nullptr,n,MEM_COMMIT|MEM_RESERVE,PAGE_READWRITE)
#define munmap(a,n) VirtualFree(a,0,MEM_RELEASE)
#define madvise(a,n,t) ((void)0)
inline int posix_memalign(void** p,size_t a,size_t n){*p=_aligned_malloc(n,a);return !*p;}
