// Projector parallel over the sinogram
//
// Following parameters are defined in the build options
//
// FAST_MATH        : allows optimizations which are not IEEE 754 compatible
// BACK_PROJECT     : use backprojection instead of projection
// RUN_ON_CPU       : use CPU specific code
// TOMOSYNTHESIS    : assume simplified tomo geometry
// CBCT             : CBCT described by nidef_pmocl
// CT               : assume curved detector
//

#ifdef BACK_PROJECT
    // Help function: atomic add for float
    // -- This gives a HUGE slowdown, but prevents race conditions
    inline void AtomicAdd(volatile __global float *source, const float operand)
    {
        union{unsigned int intVal; float floatVal;} next, expected, current;
        current.floatVal = *source;
        do {
            expected.floatVal = current.floatVal;
            next.floatVal = expected.floatVal + operand;
            current.intVal = atomic_cmpxchg((volatile __global unsigned int *)source, expected.intVal, next.intVal);
        }
        while ( current.intVal != expected.intVal);
    }
#endif /* BACK_PROJECT */

// Actual projector / backprojector
//
__kernel void main_kernel(__global float*  image,
                          __global float*  sinogram,
                          __global float*  detbins,
                          __global float*  srclocs,
                          __private uint4  size_img,
                          __private uint4  size_sino,
                          __private float4 img_offset,
                          __private float4 vox_size)

{
    // Initialization of constants and variables
    const uint idx   = get_global_id(0);
    const uint idy   = get_global_id(1);
    const uint idz   = get_global_id(2);
    const uint index = idz * size_sino.x * size_sino.y + idy * size_sino.x + idx;

    bool   temp_bool;
    bool   temp_boolx;
    float  temp_float;    
    float  temp_debug = 1024.0f;
    uint4  temp_uint4;
    float4 temp_float4;
    int    temp_int;
    
    int    this_vox_x;
    int    this_vox_y;
    int    this_vox_z;
            
    uint   memo1;
    uint   memo2;
    uint   memo3;
            
    uint4  mem_offset = {1, size_img.x, size_img.x * size_img.y, 0};
    uint4  sortx = (uint4)(0,1,2,3);
    uint4  sorty = (uint4)(0,1,2,3);
            
    float  weight1;
    float  weight2;
    float  weight3;
    float  sino_value;
    
    #ifdef CT
      float angle0;
      float angle1;
      float delta;
    #endif
            
    float4 weight0 = {0.0f, 0.0f, 0.0f, 0.0f};
    float4 plane_n = {0.0f, 0.0f, 1.0f, 0.0f}; // Vector coordinate of plane: normal vector
    float4 plane_p = {0.0f, 0.0f, 0.0f, 0.0f}; // Vector coordinate of plane: point in plane    
    float4 xy_index;
    float4 xy_projdet;
    float4 corner1;
    float4 corner2;
    float4 corner3;
    float4 corner4;
    float4 source;
    float4 c1_inplane;
    float4 c2_inplane;
    float4 c3_inplane;
    float4 c4_inplane;
    float4 c1_inplane0;
    float4 c2_inplane0;
    float4 c3_inplane0;
    float4 c4_inplane0;
    float4 inv_vox_size;

    // Check if the given coordinates are inside the sinogram, continue if this is the case
    temp_bool = (idx < size_sino.x && idy < size_sino.y && idz < size_sino.z);
    if (temp_bool)
    {
        // Get the coordinates of the bottom left and top right corners of the detector pixel and of the point source
        #ifdef TOMOSYNTHESIS
            temp_uint4 = (size_sino.x + (uint4)(1, 1, 1, 1)) * (idy + (uint4)(0, 1, 0, 1)) + (idx + (uint4)(0, 0, 1, 1));        
        #else /* CT & CBCT */
            temp_uint4 = (uint4)(0,1,2,3) + idz * (uint4)(8,8,8,8);
        #endif /* CT & CBCT */

        corner1 = vload4(temp_uint4.x, detbins);
        #ifndef TOMOSYNTHESIS
            corner2 = vload4(temp_uint4.y, detbins);
            corner3 = vload4(temp_uint4.z, detbins);
        #endif /* TOMOSYNTHESIS */
        corner4 = vload4(temp_uint4.w, detbins);
        source  = vload4(idz, srclocs);

        // Calculate detector corners individually for CBCT
        #ifdef CBCT
            temp_float  = (idx + 0.0f) / size_sino.x;
            c1_inplane0 = mad((float4)(temp_float), corner4 - corner1, corner1);
            c2_inplane0 = mad((float4)(temp_float), corner3 - corner2, corner2);
            temp_float  = (idx + 1.0f) / size_sino.x;
            c3_inplane0 = mad((float4)(temp_float), corner3 - corner2, corner2);
            c4_inplane0 = mad((float4)(temp_float), corner4 - corner1, corner1);
        
            temp_float = (idy + 0.0f) / size_sino.y;
            corner1    = mad((float4)(temp_float), c2_inplane0 - c1_inplane0, c1_inplane0);
            corner4    = mad((float4)(temp_float), c3_inplane0 - c4_inplane0, c4_inplane0);
            temp_float = (idy + 1.0f) / size_sino.y;
            corner2    = mad((float4)(temp_float), c2_inplane0 - c1_inplane0, c1_inplane0);
            corner3    = mad((float4)(temp_float), c3_inplane0 - c4_inplane0, c4_inplane0);
        #endif /* CBCT */

        // Calculate detector corners individually for CT
        #ifdef CT
            corner1 -= source;
            corner2 -= source;
            corner3 -= source;
            corner4 -= source;
            
            angle0 = atan2(corner1.y,corner1.x);
            angle1 = atan2(corner4.y,corner4.x); 
            delta  = fabs(angle1-angle0);

            if(delta > M_PI){
                delta -= 2*M_PI;
            } else {
                delta -= 2*0.0f;
            }
            delta  = fabs(delta);

            temp_float = (idx + 0.0f) / size_sino.x;        
            angle0    -= temp_float * delta;
            temp_float = (idx + 1.0f) / size_sino.x;
            angle1    += (1.0f - temp_float) * delta;            

            delta = sqrt(corner1.x*corner1.x + corner1.y*corner1.y);

            c1_inplane0 = corner1;
            c2_inplane0 = corner2;
            c3_inplane0 = corner3;
            c4_inplane0 = corner4;

            c1_inplane0.x = delta * cos(angle0);
            c2_inplane0.x = delta * cos(angle0);
            c3_inplane0.x = delta * cos(angle1);
            c4_inplane0.x = delta * cos(angle1);
            
            c1_inplane0.y = delta * sin(angle0);
            c2_inplane0.y = delta * sin(angle0);
            c3_inplane0.y = delta * sin(angle1);
            c4_inplane0.y = delta * sin(angle1);
            
            c1_inplane0 += source;
            c2_inplane0 += source;
            c3_inplane0 += source;
            c4_inplane0 += source;

            temp_float = (idy + 0.0f) / size_sino.y;
            corner1    = mad((float4)(temp_float), c2_inplane0 - c1_inplane0, c1_inplane0);
            corner4    = mad((float4)(temp_float), c3_inplane0 - c4_inplane0, c4_inplane0);
            temp_float = (idy + 1.0f) / size_sino.y;
            corner2    = mad((float4)(temp_float), c2_inplane0 - c1_inplane0, c1_inplane0);
            corner3    = mad((float4)(temp_float), c3_inplane0 - c4_inplane0, c4_inplane0);
        #endif /* CT */

        // Read sinogram value for future use
        #ifdef BACK_PROJECT
            sino_value = sinogram[index];
        #else
            sino_value = 0.0f;
        #endif /* BACK_PROJECT */

        // Check the intersection angle of the current ray with the volume
        // Do a coordinate transform if the projection lines don't intersect the voxel through the top
        #ifndef TOMOSYNTHESIS
            #ifdef FAST_MATH
                temp_float4 = fabs(fast_normalize(((corner1 + corner2 + corner3 + corner4) * 0.25f) - source));
            #else
                temp_float4 = fabs(normalize(((corner1 + corner2 + corner3 + corner4) * 0.25f) - source));
            #endif

            temp_float  = fmax(fmax(temp_float4.x, temp_float4.y), temp_float4.z);

            if (temp_float4.z != temp_float)
            {
                temp_uint4 = (temp_float4.y == temp_float)?(uint4)(2,0,1,3):(uint4)(1,2,0,3);
                // Rearrange all vectors
                size_img   = shuffle(size_img,   temp_uint4);
                img_offset = shuffle(img_offset, temp_uint4);
                mem_offset = shuffle(mem_offset, temp_uint4);
                source     = shuffle(source,     temp_uint4);
                corner1    = shuffle(corner1,    temp_uint4);
                corner2    = shuffle(corner2,    temp_uint4);
                corner3    = shuffle(corner3,    temp_uint4);
                corner4    = shuffle(corner4,    temp_uint4);
                vox_size   = shuffle(vox_size,   temp_uint4);
            }
            // else: default situation, mask = (0,1,2,3), no shuffling
    
            // Check the ordering of the corners -- X
            temp_float4 = (float4)(corner1.x, corner2.x, corner3.x, corner4.x);
            temp_bool   = (temp_float4.x > temp_float4.y);
            sortx       = temp_bool?sortx.s1203:sortx.s0213;
            temp_float4 = temp_bool?temp_float4.s1203:temp_float4.s0213;
            temp_bool   = (temp_float4.y > temp_float4.w);
            sortx       = temp_bool?sortx.s0321:sortx.s0123;
            temp_float4 = temp_bool?temp_float4.s0321:temp_float4.s0123;
            temp_bool   = (temp_float4.x > temp_float4.y);
            sortx       = temp_bool?sortx.s1023:sortx.s0132;
            temp_float4 = temp_bool?temp_float4.s1023:temp_float4.s0132;
            sortx       = (temp_float4.y > temp_float4.w)?sortx.s0312:sortx.s0123;

            // Check the ordering of the corners -- Y
            temp_float4 = (float4)(corner1.y, corner2.y, corner3.y, corner4.y);
            temp_bool   = (temp_float4.x > temp_float4.y);
            sorty       = temp_bool?sorty.s1203:sorty.s0213;
            temp_float4 = temp_bool?temp_float4.s1203:temp_float4.s0213;            
            temp_bool   = (temp_float4.y > temp_float4.w);
            sorty       = temp_bool?sorty.s0321:sorty.s0123;
            temp_float4 = temp_bool?temp_float4.s0321:temp_float4.s0123;
            temp_bool   = (temp_float4.x > temp_float4.y);
            sorty       = temp_bool?sorty.s1023:sorty.s0132;
            temp_float4 = temp_bool?temp_float4.s1023:temp_float4.s0132;
            sorty       = (temp_float4.y > temp_float4.w)?sorty.s0312:sorty.s0123;
        #endif /* TOMOSYNTHESIS */

        // Calculate the path lenght through the plane: (1/cos(alpha)*cos(gamma)) in paper
        #ifdef TOMOSYNTHESIS
            temp_float4  = ((corner1 + corner4) * 0.5f) - source;
        #else
            temp_float4  = ((corner1 + corner2 + corner3 + corner4) * 0.25f) - source;
        #endif /* TOMOSYNTHESIS */
        temp_float4 /= temp_float4.z;
        
        #ifdef FAST_MATH
            weight1 = vox_size.z * fast_length(temp_float4);
        #else
            weight1 = vox_size.z * length(temp_float4);
        #endif

        // Transform corner vectors for later use
        corner1 -= source;
        #ifndef TOMOSYNTHESIS
            corner2 -= source;
            corner3 -= source;
        #endif /* TOMOSYNTHESIS */
        corner4 -= source;
        
        // Calculate intersection with first plane, 
        // and vector shift to next planes
        
        // Change the vector z-coordinate of the plane to the plane in the first loop
        #ifdef FAST_MATH
            plane_p.z = mad(0.5f, vox_size.z, img_offset.z);
        #else
            plane_p.z = 0.5f * vox_size.z + img_offset.z;
        #endif

        // Get the intersections of lines connecting source to detector pixel corners with current plane
        temp_float = dot(plane_n, (plane_p - source));

        #ifdef FAST_MATH
            c1_inplane0 = mad((float4)(native_divide(temp_float, dot(plane_n, corner1))), corner1, source);
            #ifndef TOMOSYNTHESIS
                c2_inplane0 = mad((float4)(native_divide(temp_float, dot(plane_n, corner2))), corner2, source);
                c3_inplane0 = mad((float4)(native_divide(temp_float, dot(plane_n, corner3))), corner3, source);
            #endif /* TOMOSYNTHESIS */
            c4_inplane0 = mad((float4)(native_divide(temp_float, dot(plane_n, corner4))), corner4, source);
        #else
            c1_inplane0 = (temp_float / dot(plane_n, corner1)) * corner1 + source;
            #ifndef TOMOSYNTHESIS
                c2_inplane0 = (temp_float / dot(plane_n, corner2)) * corner2 + source;
                c3_inplane0 = (temp_float / dot(plane_n, corner3)) * corner3 + source;
            #endif /* TOMOSYNTHESIS */
            c4_inplane0 = (temp_float / dot(plane_n, corner4)) * corner4 + source;
        #endif
        
        // Calculate vector shifts for the intersections
        // use the cornerN variables for this
        #ifdef FAST_MATH
            corner1 *= vox_size.z * native_recip(corner1.z);
            #ifndef TOMOSYNTHESIS
                corner2 *= vox_size.z * native_recip(corner2.z);
                corner3 *= vox_size.z * native_recip(corner3.z);
            #endif /* TOMOSYNTHESIS */
            corner4 *= vox_size.z * native_recip(corner4.z);
        #else
            corner1 *= (vox_size.z / corner1.z);
            #ifndef TOMOSYNTHESIS
                corner2 *= (vox_size.z / corner2.z);
                corner3 *= (vox_size.z / corner3.z);
            #endif /* TOMOSYNTHESIS */
            corner4 *= (vox_size.z / corner4.z);
        #endif
        
        // Normalization factors for the projection weights
        #ifdef FAST_MATH
            inv_vox_size = native_recip(vox_size.xxyy);
        #else
            inv_vox_size = 1.0f / vox_size.xxyy;
        #endif /* FAST_MATH */

        // Loop over all planes of the image volume
        for (this_vox_z = 0; this_vox_z < size_img.z; this_vox_z++)
        {
            // Memory offset for this plane
            memo1 = mem_offset.z * this_vox_z;
            
            // Change the vector z-coordinate of the plane to the plane in this loop
            #ifdef FAST_MATH
                c1_inplane = mad((float4)(this_vox_z), corner1, c1_inplane0);
                #ifndef TOMOSYNTHESIS
                    c2_inplane = mad((float4)(this_vox_z), corner2, c2_inplane0);
                    c3_inplane = mad((float4)(this_vox_z), corner3, c3_inplane0);
                #endif /* TOMOSYNTHESIS */
                c4_inplane = mad((float4)(this_vox_z), corner4, c4_inplane0);
            #else
                c1_inplane = this_vox_z * corner1 + c1_inplane0;
                #ifndef TOMOSYNTHESIS
                    c2_inplane = this_vox_z * corner2 + c2_inplane0;
                    c3_inplane = this_vox_z * corner3 + c3_inplane0;
                #endif /* TOMOSYNTHESIS */
                c4_inplane = this_vox_z * corner4 + c4_inplane0;
            #endif /* FAST_MATH */

            #ifdef TOMOSYNTHESIS
                // xy_projdet = (float4)(x-start, x-stop, y-start, y-stop)
                xy_projdet = (float4)(c1_inplane.x, c4_inplane.x, c1_inplane.y, c4_inplane.y); 
            #else
                // Sorting variables and finding start and stop coordinates
                temp_float4 = (float4)(c1_inplane.x, c2_inplane.x, c3_inplane.x, c4_inplane.x);
                temp_float4 = shuffle(temp_float4, sortx);

                xy_projdet.xy = (temp_float4.xz + temp_float4.yw) * 0.5f;//x-start, x=stop
                
                temp_float4 = (float4)(c1_inplane.y, c2_inplane.y, c3_inplane.y, c4_inplane.y);
                temp_float4 = shuffle(temp_float4, sorty);

                xy_projdet.zw = (temp_float4.xz + temp_float4.yw) * 0.5f;//y-start, y-stop
            #endif /* TOMOSYNTHESIS */

            // Check in which image voxel (index) the projection line arrived
            // xy_index = (float4)(x_index_start, x_index_stop, y_index_start, y_index_stop)
            xy_index = floor((xy_projdet - img_offset.xxyy) * inv_vox_size);
            
            // There are only 4 weights to be calculated, all others are equal to 1 / projeted detector pitch
            // This means it can be removed from the double for loop
            #ifdef FAST_MATH
                temp_float4 = mad(xy_index, vox_size.xxyy, img_offset.xxyy);
            #else
                temp_float4 = xy_index * vox_size.xxyy + img_offset.xxyy;
            #endif /* FAST_MATH */
            weight0 = (min(temp_float4 + vox_size.xxyy, xy_projdet.yyww) - max(temp_float4, xy_projdet.xxzz)) * inv_vox_size;
            // => This one equation replaces the 4 below, left there for clarity
            //weight0.x = ( min(temp_float4.x + vox_size.x, xy_projdet.y) -                    xy_projdet.x ) * inv_vox_size.x;
            //weight0.y = (                                 xy_projdet.y  - max(temp_float4.y, xy_projdet.x)) * inv_vox_size.y;
            //weight0.z = ( min(temp_float4.z + vox_size.y, xy_projdet.w) -                    xy_projdet.z ) * inv_vox_size.z;
            //weight0.w = (                                 xy_projdet.w  - max(temp_float4.w, xy_projdet.z)) * inv_vox_size.w;            

            // Normalization factors in X-Y (#of voxels)
            temp_float4  = (xy_index.x==xy_index.y)?(float4)(0.0f,0.0f,1.0f,1.0f):(float4)(1.0f,1.0f,1.0f,1.0f);
            temp_float4 *= (xy_index.z==xy_index.w)?(float4)(1.0f,1.0f,0.0f,0.0f):(float4)(1.0f,1.0f,1.0f,1.0f);

            #ifdef FAST_MATH
                temp_float4 = mad(weight0, temp_float4, weight0.yxwz);
            #else
                temp_float4 = weight0 * temp_float4 + weight0.yxwz;
            #endif /* FAST_MATH */

            // delta(xy_index) more than 2
            temp_float   = (xy_index.y - xy_index.x - 1.0f);
            temp_float4 += (temp_float >= 1.0f)?(float4)(temp_float,temp_float,0.0f,0.0f):(float4)(0.0f,0.0f,0.0f,0.0f);
            temp_float   = (xy_index.w - xy_index.z - 1.0f);
            temp_float4 += (temp_float >= 1.0f)?(float4)(0.0f,0.0f,temp_float,temp_float):(float4)(0.0f,0.0f,0.0f,0.0f);    
            // temp_float4 should now contain the overlap between the voxel and projected detector pixel in #voxels
            // now make it into the normalization factor
            #ifdef FAST_MATH
                temp_float4 = native_recip(temp_float4);
            #else
                temp_float4 = 1.0f / temp_float4;
            #endif /* FAST_MATH */

            temp_float  = weight1;
            temp_float *= (xy_index.x==xy_index.y)?temp_float4.x * temp_float4.x:temp_float4.x;
            temp_float *= (xy_index.z==xy_index.w)?temp_float4.z * temp_float4.z:temp_float4.z;    
            
            // Loop over the projected voxels in the y-direction
            for (this_vox_y = xy_index.z; this_vox_y <= xy_index.w; this_vox_y++)
            {
                // Check if vox_y is within a valid range
                temp_bool = (this_vox_y >= 0 && this_vox_y < size_img.y);
                if(!temp_bool){continue;}
                memo2 = memo1 + this_vox_y * mem_offset.y;    
                
                //temp_int = clamp(this_vox_y, (int)0, (int)(size_img.y-1));
                //memo2 = memo1 + temp_int * mem_offset.y;

                // Assign the correct weight for y
                weight2  = (this_vox_y == xy_index.z)?weight0.z:1.0f;
                weight2 *= (this_vox_y == xy_index.w)?weight0.w:1.0f;
                weight2 *= temp_float;
                
                // Loop over the projected voxels in the x-direction
                for (this_vox_x = xy_index.x; this_vox_x <= xy_index.y; this_vox_x++)
                {
                    // Check if vox_x is within a valid range
                    temp_boolx = (temp_bool && this_vox_x >= 0 && this_vox_x < size_img.x);            
                    if(!temp_boolx){continue;}

                    // Assign the correct weight for x
                    weight3  = (this_vox_x == xy_index.x)?weight0.x:1.0f;
                    weight3 *= (this_vox_x == xy_index.y)?weight0.y:1.0f;                
                    weight3 *= weight2;

                    #ifdef BACK_PROJECT
                        AtomicAdd(&image[memo2 + this_vox_x * mem_offset.x], weight3 * sino_value);
                    #else
                        // Add value of current voxel to ray sum
                        sino_value += weight3 * image[memo2 + this_vox_x * mem_offset.x];
                        //if((memo2 + this_vox_x * mem_offset.x)>sino_value){sino_value = memo2 + this_vox_x * mem_offset.x;}
                        //sino_value += weight3 * image[memo2 + clamp(this_vox_x, (int)0, (int)(size_img.x-1)) * mem_offset.x];
                    #endif /* BACK_PROJECT */
                    
                }// endfor over x
            }// endfor over y
        }// enfor over z
        #ifndef BACK_PROJECT
            //sinogram[index] = temp_debug;
            #ifdef EXPMIN
                #ifdef FAST_MATH
                    sino_value = native_exp(-sino_value);
                #else
                    sino_value = exp(-sino_value);
                #endif /* FAST_MATH */
            #endif /* EXPMIN */
            //if (index == 1024){sino_value = 0.0f;}
            sinogram[index] = sino_value;
        #endif /* BACK_PROJECT */
    }// endif to check valid range of idx, idy and idz
}
