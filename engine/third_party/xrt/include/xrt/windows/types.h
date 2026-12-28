#pragma once
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
typedef unsigned char xuid_t[16];
#ifndef uuid_t
typedef unsigned char uuid_t[16];
#endif
#ifndef _PID_T_DEFINED
typedef int pid_t;
#define _PID_T_DEFINED
#endif
#ifndef _SSIZE_T_DEFINED
#ifdef _WIN64
typedef __int64 ssize_t;
#else
typedef int ssize_t;
#endif
#define _SSIZE_T_DEFINED
#endif
static inline int uuid_compare(const unsigned char a[16], const unsigned char b[16]) { return memcmp(a,b,16); }
static inline void uuid_clear(unsigned char u[16]) { memset(u,0,16); }
static inline int uuid_is_null(const unsigned char u[16]) { unsigned char z[16]={0}; return memcmp(u,z,16)==0; }
static inline void uuid_copy(unsigned char d[16], const unsigned char s[16]) { memcpy(d,s,16); }
static inline void uuid_unparse_lower(const unsigned char u[16], char out[37]) {
    static const char *h="0123456789abcdef"; int j=0;
    for(int i=0;i<16;i++){ out[j++]=h[(u[i]>>4)&0xF]; out[j++]=h[u[i]&0xF]; if(i==3||i==5||i==7||i==9) out[j++]='-'; } out[36]=0;
}
static inline void uuid_unparse(const unsigned char u[16], char out[37]) { uuid_unparse_lower(u,out); }
static inline int uuid_parse(const char *in, unsigned char u[16]) {
    unsigned int b[16];
    if (sscanf(in, "%2x%2x%2x%2x-%2x%2x-%2x%2x-%2x%2x-%2x%2x%2x%2x%2x%2x",
        &b[0],&b[1],&b[2],&b[3],&b[4],&b[5],&b[6],&b[7],&b[8],&b[9],&b[10],&b[11],&b[12],&b[13],&b[14],&b[15]) != 16) return -1;
    for(int i=0;i<16;i++) u[i]=(unsigned char)b[i];
    return 0;
}