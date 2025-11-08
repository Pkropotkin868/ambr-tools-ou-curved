// CUDA linear field interpolation
//

// === Linear interpolation ===
// To be used as drop-in replacement of the B-Spline interpolation.
inline __device__ float3 grid_interpolate(float3 location, cudaTextureObject_t mvf)
{
    // Sample texture to get linear interpolation of MVF at given location
    float4 sample = tex3D<float4>(mvf, location.z, location.y, location.x);
    // Return texture sample as float3
    return make_float3(sample.x, sample.y, sample.z);
}
