#pragma once
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
struct rusage { struct {long long tv_sec,tv_usec;} ru_utime,ru_stime; long long ru_maxrss; };
#define RUSAGE_SELF 0
inline int getrusage(int,rusage* r){
 FILETIME a,b,k,u; auto h=GetCurrentProcess(); GetProcessTimes(h,&a,&b,&k,&u);
 auto us=[](FILETIME x){return (((long long)x.dwHighDateTime<<32)+x.dwLowDateTime)/10;};
 r->ru_utime={us(u)/1000000,us(u)%1000000};r->ru_stime={us(k)/1000000,us(k)%1000000};
 PROCESS_MEMORY_COUNTERS m{};GetProcessMemoryInfo(h,&m,sizeof(m));r->ru_maxrss=m.PeakWorkingSetSize/1024;return 0;}
