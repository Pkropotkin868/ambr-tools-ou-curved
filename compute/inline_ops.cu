// Inline vector operations for use in other CUDA kernels
//

// Avoid multiple inclusions
#pragma once

__device__ inline float3 normalize(float3 v)
{
    float rlen = rsqrtf(v.x*v.x + v.y*v.y + v.z*v.z);
    return make_float3(v.x * rlen, v.y * rlen, v.z * rlen);
}

// Basic operators
inline __host__ __device__ float3 operator + (float3 a, float3 b)
{
    return make_float3(a.x+b.x, a.y+b.y, a.z+b.z);
}

inline __host__ __device__ float3 operator + (float3 a, float b)
{
    return make_float3(a.x+b, a.y+b, a.z+b);
}

inline __host__ __device__ float3 operator + (float a, float3 b)
{
    return make_float3(a+b.x, a+b.y, a+b.z);
}

inline __host__ __device__ void operator += (float3 &a, float3 b)
{
    a.x += b.x; 
    a.y += b.y;
    a.z += b.z;
}

inline __host__ __device__ float3 operator - (float3 a, float3 b)
{
    return make_float3(a.x-b.x, a.y-b.y, a.z-b.z);
}

inline __host__ __device__ float3 operator - (float3 a, float b)
{
    return make_float3(a.x-b, a.y-b, a.z-b);
}

inline __host__ __device__ float3 operator - (float a, float3 b)
{
    return make_float3(a-b.x, a-b.y, a-b.z);
}

inline __host__ __device__ float3 operator - (float3 a)
{
    return make_float3(-a.x, -a.y, -a.z);
}

inline __host__ __device__ void operator -= (float3 &a, float3 b)
{
    a.x -= b.x; 
    a.y -= b.y;
    a.z -= b.z;
}

inline __host__ __device__ float3 operator * (float3 a, float3 b)
{
    return make_float3(a.x*b.x, a.y*b.y, a.z*b.z);
}

inline __host__ __device__ float3 operator * (float a, float3 b)
{
    return make_float3(a*b.x, a*b.y, a*b.z);
}

inline __host__ __device__ void operator *= (float3 &a, float3 b)
{
    a.x *= b.x; 
    a.y *= b.y;
    a.z *= b.z;
}

inline __host__ __device__ void operator *= (float3 &a, float b)
{
    a.x *= b; 
    a.y *= b;
    a.z *= b;
}

inline __host__ __device__ float3 operator / (float3 a, float3 b)
{
    return make_float3(a.x/b.x, a.y/b.y, a.z/b.z);
}

inline __host__ __device__ float3 operator / (float a, float3 b)
{
    return make_float3(a/b.x, a/b.y, a/b.z);
}

inline __host__ __device__ void operator /= (float3 &a, float3 b)
{
    a.x /= b.x; 
    a.y /= b.y;
    a.z /= b.z;
}

// Function operators
inline __host__ __device__ float3 fmaf313(float3 a, float b, float3 c)
{
    return make_float3(fmaf(a.x,b,c.x), fmaf(a.y,b,c.y), fmaf(a.z,b,c.z));
}

inline __host__ __device__ float3 floorf3(float3 a)
{
    return make_float3(floor(a.x), floor(a.y), floor(a.z));
}
