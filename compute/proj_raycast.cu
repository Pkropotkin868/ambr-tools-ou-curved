#include "inline_ops.cu"

#ifdef CURVED_DETECTOR

extern "C" __global__ void  proj_rt(
    float* sinogram,
    int expmin,
    cudaTextureObject_t volume,
    const float* camera,
#ifdef CURVED_DETECTOR
    cudaTextureObject_t u_lut_tex,
    cudaTextureObject_t v_lut_tex,
#endif
    const int  projsize_a, const int  projsize_u, const int  projsize_v,
    const int   volsize_x, const int   volsize_y, const int   volsize_z,
    const float voxsize_x, const float voxsize_y, const float voxsize_z)
{
    // 1. Find sinogram coordinate & memory position
    const unsigned int idv = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int idu = blockIdx.y * blockDim.y + threadIdx.y;
    const unsigned int ida = blockIdx.z * blockDim.z + threadIdx.z;

    // Load the 4x4 projection matrix for the current angle into shared memory
    __shared__ float pm[16];
    if (threadIdx.y == 0 && threadIdx.x < 16){
        pm[threadIdx.x] = camera[ida*16+threadIdx.x];
    }
    __syncthreads();

    if (ida < projsize_a && idu < projsize_u && idv < projsize_v)
    {
        // The last row of the matrix (pm[12], pm[13], pm[14]) contains the primary axis
        // of traversal, which is used to determine the number of steps.
        const unsigned int step_count = __float2int_rn(fabsf(pm[12]) * volsize_x + fabsf(pm[13]) * volsize_y + fabsf(pm[14]) * volsize_z);
        const unsigned int idx_output = ida * projsize_u * projsize_v + idu * projsize_v + idv;

        // 2. Calculate the detector coordinate (fdu, fdv)
        float fdu, fdv;
#ifdef CURVED_DETECTOR
        // For a curved detector, look up the reprojected coordinate from the LUT.
        unsigned int lut_idx = idu * projsize_v + idv;
        fdu = tex1D<float>(u_lut_tex, (float)lut_idx + 0.5f);
        fdv = tex1D<float>(v_lut_tex, (float)lut_idx + 0.5f);
#else
        // For a flat detector, the coordinate is the pixel index.
        fdu = idu + 0.5f;
        fdv = idv + 0.5f;
#endif

        // 3. Use the pre-calculated matrix to find the ray's start and step
        float x, y, z;
        x = fmaf(fdv, pm[1], pm[2]);   x = fmaf(fdu, pm[0], x);
        y = fmaf(fdv, pm[5], pm[6]);   y = fmaf(fdu, pm[4], y);
        z = fmaf(fdv, pm[9], pm[10]);  z = fmaf(fdu, pm[8], z);

        // This calculation is numerically unstable if the denominator is zero.
        // Add a small epsilon (1e-9f) to prevent division by zero and 'nan' results.
        float ray_sum_denom = pm[12] * x + pm[13] * y + pm[14] * z;
        float inv_w = fdividef(0.5f, ray_sum_denom + 1e-9f);

        const float x0 = x * inv_w;
        const float y0 = y * inv_w;
        const float z0 = z * inv_w;

        x = pm[3]  - x0;
        y = pm[7]  - y0;
        z = pm[11] - z0;

        ray_sum_denom = pm[12] * x + pm[13] * y + pm[14] * z;
        inv_w = fdividef(1.0f, ray_sum_denom + 1e-9f);

        const float dx = x * inv_w;
        const float dy = y * inv_w;
        const float dz = z * inv_w;

        // 4. March along the ray and accumulate attenuation values
        float ray_sum = 0.0f;
        if (step_count > 0) {
            for(unsigned int i = 0; i < step_count; i++){
                x = fmaf(i, dx, x0);
                y = fmaf(i, dy, y0);
                z = fmaf(i, dz, z0);
                // Sample the volume (using z,y,x as per the original convention)
                ray_sum += tex3D<float>(volume, z, y, x);
            }
        }

        // 5. Weigh the sum by the physical length of the ray segment
        ray_sum *= norm3df(dx*voxsize_x, dy*voxsize_y, dz*voxsize_z);

        // 6. Write the final value to the sinogram
        if(expmin != 0){ ray_sum = expf(-ray_sum); }
        sinogram[idx_output] = ray_sum;
    }
}


extern "C" __global__ void back_rt(
    float* volume,
    bool   overwrite,
    cudaTextureObject_t sinogram,
    const float* camera,        // P  (4x4 per angle, row-major, contiguous)
    const int    n_angles,
    const float  bp_weight,
#ifdef CURVED_DETECTOR
    cudaTextureObject_t i_u_lut_tex, // inverse LUT u: virtual -> pixel-u
    cudaTextureObject_t i_v_lut_tex, // inverse LUT v: virtual -> pixel-v
    cudaTextureObject_t jacobian_tex,
    const int   projsize_u,
    const int   projsize_v,
    const float i_lut_u_min,
    const float i_lut_v_min,
    const float i_lut_u_step,
    const float i_lut_v_step,
#endif
    const float* inverse,       // P^{-1} (4x4 per angle, row-major, contiguous)
    const int   volsize_x, const int   volsize_y, const int   volsize_z,
    const float voxsize_x, const float voxsize_y, const float voxsize_z,
    const float vox_off_x, const float vox_off_y, const float vox_off_z)
{
    /* Ray-driven backprojection with optional curved-detector adjoint.
       Accumulates sinogram samples into voxel grid using Siddon chord weights.
       Uses shared-memory tiling of 32 angles for cache locality.*/
    // --- thread voxel index (x-fastest) ---
    const unsigned int idz = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int idy = blockIdx.y * blockDim.y + threadIdx.y;
    const unsigned int idx = blockIdx.z * blockDim.z + threadIdx.z;

    if (idx >= (unsigned)volsize_x || idy >= (unsigned)volsize_y || idz >= (unsigned)volsize_z) return;
    const unsigned int idx_output = idx*volsize_y*volsize_z + idy*volsize_z + idz;

    // --- shared tiles of 32 angles (16 floats per matrix) ---
    __shared__ float pm[512];     // P
    __shared__ float invm[512];   // P^{-1}

    float acc = 0.0f;

    // voxel center in world centimeters
    const float vox_cx = fmaf((float)idx + 0.5f, voxsize_x, vox_off_x);
    const float vox_cy = fmaf((float)idy + 0.5f, voxsize_y, vox_off_y);
    const float vox_cz = fmaf((float)idz + 0.5f, voxsize_z, vox_off_z);

    // --- angle sweep with 32-angle tiles ---
    for (unsigned int ida = 0; ida < (unsigned)n_angles; ++ida)
    {
        // Thread-private index into the 32x16 slab.
        unsigned int shared_idx = threadIdx.x + 8 * threadIdx.y + 64 * threadIdx.z; // 0..511
        unsigned int offset_idx = 16 * (ida % 32);

        // Load new 32-angle tile when starting a tile.
        if (offset_idx == 0){
            __syncthreads();
            unsigned int camera_idx = shared_idx + 512 * (ida / 32);
            if (shared_idx < 512 && camera_idx < 16u*(unsigned)n_angles) {
                pm[shared_idx]   = camera[camera_idx];
                invm[shared_idx] = inverse[camera_idx];
            }
            __syncthreads();
        }

        // --- project voxel center with P to virtual coordinates (u,v,w) ---
        float u = fmaf(vox_cz, pm[offset_idx +  2], pm[offset_idx +  3]);
        u       = fmaf(vox_cy, pm[offset_idx +  1], u);
        u       = fmaf(vox_cx, pm[offset_idx +  0], u);

        float v = fmaf(vox_cz, pm[offset_idx +  6], pm[offset_idx +  7]);
        v       = fmaf(vox_cy, pm[offset_idx +  5], v);
        v       = fmaf(vox_cx, pm[offset_idx +  4], v);

        float w = fmaf(vox_cz, pm[offset_idx + 10], pm[offset_idx + 11]);
        w       = fmaf(vox_cy, pm[offset_idx +  9], w);
        w       = fmaf(vox_cx, pm[offset_idx +  8], w);

        if (fabsf(w) > 1e-9f) {
            const float inv_w = 1.0f / w;
            const float fdu   = u * inv_w;   // virtual u
            const float fdv   = v * inv_w;   // virtual v

            // rebuild ray with P^{-1} (index space), same as proj
            float x = fmaf(fdv, invm[offset_idx +  1], invm[offset_idx +  2]);
            x       = fmaf(fdu, invm[offset_idx +  0], x);
            float y = fmaf(fdv, invm[offset_idx +  5], invm[offset_idx +  6]);
            y       = fmaf(fdu, invm[offset_idx +  4], y);
            float z = fmaf(fdv, invm[offset_idx +  9], invm[offset_idx + 10]);
            z       = fmaf(fdu, invm[offset_idx +  8], z);

            float denom = fmaf(invm[offset_idx + 14], z,
                          fmaf(invm[offset_idx + 13], y,
                               invm[offset_idx + 12] * x));
            const float invw0 = 0.5f / (denom + 1e-9f);
            const float x0    = x * invw0;
            const float y0    = y * invw0;
            const float z0    = z * invw0;

            x = invm[offset_idx +  3] - x0;
            y = invm[offset_idx +  7] - y0;
            z = invm[offset_idx + 11] - z0;

            denom = fmaf(invm[offset_idx + 14], z,
                    fmaf(invm[offset_idx + 13], y,
                         invm[offset_idx + 12] * x));
            const float invw1 = 1.0f / (denom + 1e-9f);
            const float dx_i  = x * invw1;
            const float dy_i  = y * invw1;
            const float dz_i  = z * invw1;

            // dominant-axis physical step (inline; mirrors DDA marcher)
            // --- Compute voxel-wise chord length in *centimeters* (Siddon slab intersection) ---

            // Unit ray direction in WORLD centimeters (keep your code)
            float ux = dx_i * voxsize_x;
            float uy = dy_i * voxsize_y;
            float uz = dz_i * voxsize_z;
            const float inv_norm = rsqrtf(fmaxf(ux*ux + uy*uy + uz*uz, 1e-24f));
            ux *= inv_norm; uy *= inv_norm; uz *= inv_norm;

            // Current voxel bounds in WORLD centimeters (keep your code)
            const float x0b = vox_off_x + (float)idx * voxsize_x;
            const float y0b = vox_off_y + (float)idy * voxsize_y;
            const float z0b = vox_off_z + (float)idz * voxsize_z;
            const float x1b = x0b + voxsize_x;
            const float y1b = y0b + voxsize_y;
            const float z1b = z0b + voxsize_z;

            // *** FIX HERE ***
            // Use a point ON THE RAY (from your earlier x0,y0,z0 in index space), not the voxel center.
            const float px = x0 * voxsize_x + vox_off_x;
            const float py = y0 * voxsize_y + vox_off_y;
            const float pz = z0 * voxsize_z + vox_off_z;

            float tmin = -1e30f;
            float tmax =  1e30f;

            // X slabs
            if (fabsf(ux) < 1e-12f) {
                if (px < x0b || px > x1b) continue;
            } else {
                float tx0 = (x0b - px) / ux;
                float tx1 = (x1b - px) / ux;
                if (tx0 > tx1) { float tmp = tx0; tx0 = tx1; tx1 = tmp; }
                if (tx0 > tmin) tmin = tx0;
                if (tx1 < tmax) tmax = tx1;
                if (tmax <= tmin) continue;
            }

            // Y slabs
            if (fabsf(uy) < 1e-12f) {
                if (py < y0b || py > y1b) continue;
            } else {
                float ty0 = (y0b - py) / uy;
                float ty1 = (y1b - py) / uy;
                if (ty0 > ty1) { float tmp = ty0; ty0 = ty1; ty1 = tmp; }
                if (ty0 > tmin) tmin = ty0;
                if (ty1 < tmax) tmax = ty1;
                if (tmax <= tmin) continue;
            }

            // Z slabs
            if (fabsf(uz) < 1e-12f) {
                if (pz < z0b || pz > z1b) continue;
            } else {
                float tz0 = (z0b - pz) / uz;
                float tz1 = (z1b - pz) / uz;
                if (tz0 > tz1) { float tmp = tz0; tz0 = tz1; tz1 = tmp; }
                if (tz0 > tmin) tmin = tz0;
                if (tz1 < tmax) tmax = tz1;
                if (tmax <= tmin) continue;
            }

            // Chord length (cm)
            const float weight = fmaxf(0.0f, tmax - tmin);

#ifdef CURVED_DETECTOR
            const float lut_u = (fdu - i_lut_u_min) / i_lut_u_step;
            const float lut_v = (fdv - i_lut_v_min) / i_lut_v_step;

            const float idu = tex2D<float>(i_u_lut_tex, lut_u + 0.5f, lut_v + 0.5f);
            const float idv = tex2D<float>(i_v_lut_tex, lut_u + 0.5f, lut_v + 0.5f);

            // Texture layout for Jacobian is (u, v) same as sinogram
            const float jac = tex2D<float>(jacobian_tex, idu + 0.5f, idv + 0.5f); // <-- SAMPLE JACOBIAN

            if (idu >= 0.0f && idv >= 0.0f && idu < (float)projsize_u && idv < (float)projsize_v) {
                // Sinogram texture is (v, u, a), so sample with (idv, idu)
                const float samp = tex3D<float>(sinogram, idv + 0.5f, idu + 0.5f, (float)ida + 0.5f);
                acc = fmaf(samp*jac, weight, acc);
            }
#else
            // flat: sample at (v,u) (layout: x=v, y=u, z=a)
            const float samp = tex3D<float>(sinogram, fdv + 0.5f, fdu + 0.5f, (float)ida + 0.5f);
            acc = fmaf(samp, weight, acc);
#endif
            }
        }

        // Global scaling (e.g., FBP ramp normalization or subset compensation).
        acc *= bp_weight;

        // Overwrite vs accumulate into prior volume content.
        if (!overwrite) acc += volume[idx_output];
        volume[idx_output] = acc;
    }

#endif