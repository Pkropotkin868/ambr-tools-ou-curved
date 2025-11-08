// CUDA bspline field interpolation
//

// === Inline operations ===
#include "inline_ops.cu"

// === Linear interpolation ===
// Find x = (1 - c) * a + c * b
// Only 3 coordinates processed, using tex3d<float4> reads as input
inline __host__ __device__ float4 interp(float4 a, float4 b, float c)
{
    return make_float4(fmaf(b.x-a.x, c, a.x), fmaf(b.y-a.y, c, a.y), fmaf(b.z-a.z, c, a.z), 1.0f);
}

// === B-Spline interpolation ===
// D. Ruijters, B.M. ter Haar Romeny, & P. Suetens,
// Efficient GPU-Based Texture Interpolation using Uniform B-Splines. 
// J Graph Tools 13, 61-69 (2008). https://doi.org/10.1080/2151237X.2008.10129269
inline __device__ float3 grid_interpolate(float3 location, cudaTextureObject_t mvf)
{
    // Calculate bspline weights
    float3 i, a, b, c, d;

    a  = location - 0.5f;
    i  = floorf3(a);
    a -= i;
    b  = 1.0f - a;
    c  = a * a;
    d  = b * b;

    // Calculating w0, w1, w2, w3
    a *= c;
    b *= d;
    c  = 0.666666666666f - c;
    d  = 0.666666666666f - d;
    //c  = fmaf313(a, 0.5f, c);
    //d  = fmaf313(b, 0.5f, d);
    c += 0.5f * a;
    d += 0.5f * b;
    a *= 0.166666666666f;
    b *= 0.166666666666f;

    // Calculating g0, g1
    b += c;
    d += a;

    // Calculating h0, h1
    c /= b;
    c += i - 0.5f;
    a /= d;
    a += i + 1.5f;

    // fetch the initial linear interpolations
    float4 tex000 = tex3D<float4>(mvf, c.z, c.y, c.x);
    float4 tex100 = tex3D<float4>(mvf, a.z, c.y, c.x);
    float4 tex010 = tex3D<float4>(mvf, c.z, a.y, c.x);
    float4 tex110 = tex3D<float4>(mvf, a.z, a.y, c.x);
    float4 tex001 = tex3D<float4>(mvf, c.z, c.y, a.x);
    float4 tex101 = tex3D<float4>(mvf, a.z, c.y, a.x);
    float4 tex011 = tex3D<float4>(mvf, c.z, a.y, a.x);
    float4 tex111 = tex3D<float4>(mvf, a.z, a.y, a.x);

    // Interpolate in z-direction
    tex000 = interp(tex001, tex000, b.z);
    tex100 = interp(tex101, tex100, b.z);
    tex010 = interp(tex011, tex010, b.z);
    tex110 = interp(tex111, tex110, b.z);

    // Interpolate in y-direction
    tex000 = interp(tex010, tex000, b.y);
    tex100 = interp(tex110, tex100, b.y);

    // Interpolate in x-direction
    tex000 = interp(tex100, tex000, b.x);

    return make_float3(tex000.x, tex000.y, tex000.z);
}
