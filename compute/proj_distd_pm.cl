// OpenCL (back)projection using distance driven interpolation
//
// kernels are called from distd_3d.py
//
// ALTERNATE: generates alternative output
//  - returns exp(-length) instead of length for projection
//  - adds output to volume instead of overwriting for backprojection 
//

// === Projection ===
__kernel void proj_distd(__global  float* volume,
                         __global  float* sinogram,
                         __global  float* camera,
                         __global  int*   ray_dir,
                         __private int4   projsize,
                         __private int4   volsize,
                         __private float4 voxsize)
{
    // Initialization of constants and variables
    const int ida   = get_global_id(0);
    const int idu   = get_global_id(1);
    const int idv   = get_global_id(2);

    // Check if the given coordinates are inside the sinogram, continue if this is the case
    if (ida < projsize.x && idu < projsize.y && idv < projsize.z)
    {
        float ray_sum, step_length;   // accumulator for attenuation values
        float p0, p1, q0, q1;
        float4 pmp, pmq, pmr;
        int volsize_p, volsize_q;
        int stride_p, stride_r, step_count;

        const int  index = ida*projsize.y*projsize.z + idu*projsize.z + idv;
        const int3 ray_mask = vload3(ida, ray_dir);

        // (ray_mask.x) r <- x, p0,p1 <- y, q0,q1 <- z
        // (ray_mask.y) r <- y, p0,p1 <- x, q0,q1 <- z
        step_count = ray_mask.x * volsize.x + ray_mask.y * volsize.y;
        volsize_p  = ray_mask.x * volsize.y + ray_mask.y * volsize.x;
        volsize_q  = volsize.z;

        stride_r = ray_mask.x * volsize.y * volsize.z + ray_mask.y * volsize.z;
        stride_p = ray_mask.y * volsize.y * volsize.z + ray_mask.x * volsize.z;

        pmp = vload4(ida*3+ray_mask.x, camera);
        pmr = vload4(ida*3+ray_mask.y, camera);
        pmq = vload4(ida*3+2, camera);

        // 2. Calculate volume entry point + step size
        float fdu = (float)idu + 0.5f;
        float fdv = (float)idv + 0.5f;

        float start_p0, start_p1, start_q0, start_q1;
        float step_p0, step_p1, step_q0, step_q1;

        // Calculate volume entry point
        p0 = mad(fdv, pmp.y, pmp.z);
        p0 = mad(fdu-0.5f, pmp.x, p0);

        ray_sum = mad(fdv, pmr.y, pmr.z);
        ray_sum = mad(fdu-0.5f, pmr.x, ray_sum);
        ray_sum = native_recip(2.f * ray_sum);
        start_p0 = p0 * ray_sum;

        p1 = mad(fdv, pmp.y, pmp.z);
        p1 = mad(fdu+0.5f, pmp.x, p1);

        ray_sum = mad(fdv, pmr.y, pmr.z);
        ray_sum = mad(fdu+0.5f, pmr.x, ray_sum);
        ray_sum = native_recip(2.f * ray_sum);
        start_p1 = p1 * ray_sum;

        if (start_p0 > start_p1){
            ray_sum  = start_p0;
            start_p0 = start_p1;
            start_p1 = ray_sum;
        }

        q0 = mad(fdv-0.5f, pmq.y, pmq.z);
        q0 = mad(fdu, pmq.x, q0);

        ray_sum = mad(fdv-0.5f, pmr.y, pmr.z);
        ray_sum = mad(fdu, pmr.x, ray_sum);
        ray_sum = native_recip(2.f * ray_sum);
        start_q0 = q0 * ray_sum;

        q1 = mad(fdv+0.5f, pmq.y, pmq.z);
        q1 = mad(fdu, pmq.x, q1);

        ray_sum = mad(fdv+0.5f, pmr.y, pmr.z);
        ray_sum = mad(fdu, pmr.x, ray_sum);
        ray_sum = native_recip(2.f * ray_sum);
        start_q1 = q1 * ray_sum;

        if (start_q0 > start_q1){
            ray_sum  = start_q0;
            start_q0 = start_q1;
            start_q1 = ray_sum;
        }

        // Calculate stepsize
        ray_sum = native_recip(pmr.w - 0.5f);
        step_p0 = (pmp.w - start_p0) * ray_sum;
        step_p1 = (pmp.w - start_p1) * ray_sum;
        step_q0 = (pmq.w - start_q0) * ray_sum;
        step_q1 = (pmq.w - start_q1) * ray_sum;

        step_length = fast_length((float3)(voxsize.x * (0.5f*(step_p0+step_p1) * ray_mask.x + ray_mask.y), 
                                           voxsize.y * (0.5f*(step_p0+step_p1) * ray_mask.y + ray_mask.x), 
                                           voxsize.z * (0.5f*(step_q0+step_q1))));

        float kernel_sum, kernel_area;
        float wp, wq;
        int ip0, ip1, iq0, iq1;

        // 3. Loop over planes
        ray_sum = 0.0f;
        for(int r = 0; r < step_count; r++){

            p0 = mad(r, step_p0, start_p0);
            p1 = mad(r, step_p1, start_p1);
            q0 = mad(r, step_q0, start_q0);
            q1 = mad(r, step_q1, start_q1);

            ip0 = (int)floor(p0);
            ip1 = (int)floor(p1);
            iq0 = (int)floor(q0);
            iq1 = (int)floor(q1);

            // calculate 4 weights
            kernel_area = native_recip((p1-p0)*(q1-q0));

            p1 -= (ip0==ip1)?p0:ip1;
            wp = 1.0f - p0 + ip0;
            p0 = (ip0==ip1)?1.0f:wp;

            q1 -= (iq0==iq1)?q0:iq1;
            wq = 1.0f - q0 + iq0;
            q0 = (iq0==iq1)?1.0f:wq;

            kernel_sum = 0.0f;
            // In-plane interpolation kernel
            for(int p = ip0; p <= ip1; p++){
                if(p<0 || p>=volsize_p){continue;}
                wp  = (p==ip0)?p0:1.0f;
                wp *= (p==ip1)?p1:1.0f;
                for(int q = iq0; q <= iq1; q++){
                    if(q<0 || q>=volsize_q){continue;}
                    wq  = (q==iq0)?q0:1.0f;
                    wq *= (q==iq1)?q1:1.0f;

                    // 4. Sample volume at given coordinates
                    kernel_sum = mad(wp * wq, volume[r*stride_r + p*stride_p + q], kernel_sum);                    
                }
            }
            ray_sum = mad(kernel_sum, kernel_area, ray_sum);
        }

        // 5. Weigh ray_sum by physical length of step_size
        ray_sum *= step_length;

        // 6. Write sum of sample to sinogram
#ifdef ALTERNATE
        ray_sum = native_exp(-ray_sum);
#endif /* ALTERNATE */
        sinogram[index] = ray_sum;
    }
}

// === Backprojection ===
__kernel void back_distd(__global  float* volume,
                         __global  float* sinogram,
                         __global  float* camera,
                         __global  int*   ray_dir,
                         __private int4   projsize,
                         __private int4   volsize,
                         __private float4 voxsize,
                         __private float4 vox_off)
{
    // 1. Find voxel coordinate & memory position
    const int idx   = get_global_id(0);
    const int idy   = get_global_id(1);
    const int idz   = get_global_id(2);

    if(idx < volsize.x && idy < volsize.y && idz < volsize.z){
        float ray_sum = 0.0f;
        float u0, u1, v0, v1, w, kernel_sum, wu, wv;
        float vox_u0_cx, vox_u0_cy, vox_u1_cx, vox_u1_cy, vox_v0_cz, vox_v1_cz;
        float4 pm1, pm2, pm3, src;
        int iu0, iu1, iv0, iv1;
        int3 ray_mask;

        const float half_dx = voxsize.x * 0.5f;
        const float half_dy = voxsize.y * 0.5f;
        const float half_dz = voxsize.z * 0.5f;
        const float vox_cx = mad(idx+0.5f, voxsize.x, vox_off.x);
        const float vox_cy = mad(idy+0.5f, voxsize.y, vox_off.y);
        const float vox_cz = mad(idz+0.5f, voxsize.z, vox_off.z);
        const int index = idx*volsize.y*volsize.z + idy*volsize.z + idz;

        // 2. Loop over angles
        for(int ida = 0; ida < projsize.x; ida++)
        {

            ray_mask = vload3(ida, ray_dir);

            // (ray_mask.x) vox_cy +/- 0.5
            // (ray_mask.y) vox_cx +/- 0.5
            vox_u0_cx = vox_cx - ray_mask.y * half_dx;
            vox_u0_cy = vox_cy - ray_mask.x * half_dy;
            vox_u1_cx = vox_cx + ray_mask.y * half_dx;
            vox_u1_cy = vox_cy + ray_mask.x * half_dy;
            vox_v0_cz = vox_cz - half_dz;
            vox_v1_cz = vox_cz + half_dz;

            // 3. Apply camera matrix
            pm1 = vload4(ida*4+0, camera);
            pm2 = vload4(ida*4+1, camera);
            pm3 = vload4(ida*4+2, camera);

            u0 = mad(vox_cz, pm1.z, pm1.w);
            u0 = mad(vox_u0_cy, pm1.y, u0);
            u0 = mad(vox_u0_cx, pm1.x, u0);
            w = mad(vox_cz, pm3.z, pm3.w);
            w = mad(vox_u0_cy, pm3.y, w);
            w = mad(vox_u0_cx, pm3.x, w);
            u0 *= native_recip(w);

            u1 = mad(vox_cz, pm1.z, pm1.w);
            u1 = mad(vox_u1_cy, pm1.y, u1);
            u1 = mad(vox_u1_cx, pm1.x, u1);
            w = mad(vox_cz, pm3.z, pm3.w);
            w = mad(vox_u1_cy, pm3.y, w);
            w = mad(vox_u1_cx, pm3.x, w);
            u1 *= native_recip(w);

            v0 = mad(vox_v0_cz, pm2.z, pm2.w);
            v0 = mad(vox_cy, pm2.y, v0);
            v0 = mad(vox_cx, pm2.x, v0);
            w = mad(vox_v0_cz, pm3.z, pm3.w);
            w = mad(vox_cy, pm3.y, w);
            w = mad(vox_cx, pm3.x, w);
            v0 *= native_recip(w);

            v1 = mad(vox_v1_cz, pm2.z, pm2.w);
            v1 = mad(vox_cy, pm2.y, v1);
            v1 = mad(vox_cx, pm2.x, v1);
            w = mad(vox_v1_cz, pm3.z, pm3.w);
            w = mad(vox_cy, pm3.y, w);
            w = mad(vox_cx, pm3.x, w);
            v1 *= native_recip(w);

            if (u0 > u1){
                w = u0;
                u0 = u1;
                u1 = w;
            }

            //scale_area = (u1-u0)*(v1-v0);
            if(u1<=0.0f){continue;}
            if(v1<=0.0f){continue;}
            if(u0<0.0f){u0=0.0f;}
            if(v0<0.0f){v0=0.0f;}

            if(u0>=projsize.y){continue;}
            if(v0>=projsize.z){continue;}
            if(u1>projsize.y){u1=(float)projsize.y;}
            if(v1>projsize.z){v1=(float)projsize.z;}

            iu0 = (int)floor(u0);
            iu1 = (int)floor(u1);
            iv0 = (int)floor(v0);
            iv1 = (int)floor(v1);

            // calculate 4 weights
            //kernel_area = native_recip((u1-u0)*(v1-v0));

            u1 -= (iu0==iu1)?u0:iu1;
            wu = 1.0f - u0 + iu0;
            u0 = (iu0==iu1)?1.0f:wu;

            v1 -= (iv0==iv1)?v0:iv1;
            wv = 1.0f - v0 + iv0;
            v0 = (iv0==iv1)?1.0f:wv;

            kernel_sum = 0.0f;
            // In-plane interpolation kernel
            for(int u = iu0; u <= iu1; u++){
                if(u<0 || u>=projsize.y){continue;}
                wu  = (u==iu0)?u0:1.0f;
                wu *= (u==iu1)?u1:1.0f;
                for(int v = iv0; v <= iv1; v++){
                    if(v<0 || v>=projsize.z){continue;}
                    wv  = (v==iv0)?v0:1.0f;
                    wv *= (v==iv1)?v1:1.0f;

                    // 4. Sample volume at given coordinates
                    kernel_sum = mad(wu * wv, sinogram[ida*projsize.y*projsize.z + u*projsize.z + v], kernel_sum);
                }
            }

            // 5. Calculate ray length through plane
            src = vload4(ida*4+3, camera);

            w = fast_length((float3)((vox_cx-src.x), (vox_cy-src.y), (vox_cz-src.z)));
            w /= fabs(ray_mask.x * (vox_cx-src.x) + ray_mask.y * (vox_cy-src.y));

            ray_sum += kernel_sum * w;
        }

        // 7. Write sum of samples to volume
#ifdef ALTERNATE
        volume[index] += ray_sum;
#else
        volume[index] = ray_sum;
#endif /* ALTERNATE */
    }
}
