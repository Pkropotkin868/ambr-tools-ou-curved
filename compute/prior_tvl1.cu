// CUDA implementation of the FGP algorithm by Beck & Teboulle https://ieeexplore.ieee.org/document/5173518
//
// kernels are called from total_variation.py 
//

// === Inline Operations ===
#include "inline_ops.cu"

inline __host__ __device__ int make_global_index0(int shared_index, int nx, int ny, int nz, int stride_x, int stride_y)
{
    int global_idz = blockIdx.x * blockDim.x +  shared_index % stride_y;           // fast -> volume Z // -> % 9
    int global_idy = blockIdx.y * blockDim.y + (shared_index % stride_x)/stride_y; // mid  -> volume Y // -> % 81, / 9
    int global_idx = blockIdx.z * blockDim.z +  shared_index / stride_x;           // slow -> volume X // -> / 81

    if(global_idx>nx){return nx*ny*nz;}
    if(global_idy>ny){return nx*ny*nz;}
    if(global_idz>nz){return nx*ny*nz;}

    if(global_idx==nx){global_idx-=1;}
    if(global_idy==ny){global_idy-=1;}
    if(global_idz==nz){global_idz-=1;}

    return global_idx*ny*nz + global_idy*nz + global_idz;
}

inline __host__ __device__ int make_global_index1(int shared_index, int nx, int ny, int nz, int dx, int dy, int dz, int stride_x, int stride_y)
{
    int global_idz = blockIdx.x * blockDim.x + dz +  shared_index % stride_y;           // fast -> volume Z // -> % 9
    int global_idy = blockIdx.y * blockDim.y + dy + (shared_index % stride_x)/stride_y; // mid  -> volume Y // -> % 81, / 9
    int global_idx = blockIdx.z * blockDim.z + dx +  shared_index / stride_x;           // slow -> volume X // -> / 81

    if(global_idx>nx){return nx*ny*nz;}
    if(global_idy>ny){return nx*ny*nz;}
    if(global_idz>nz){return nx*ny*nz;}

    if(global_idx==-1){global_idx+=1;}
    if(global_idy==-1){global_idy+=1;}
    if(global_idz==-1){global_idz+=1;}

    if(global_idx==nx){global_idx-=1;}
    if(global_idy==ny){global_idy-=1;}
    if(global_idz==nz){global_idz-=1;}

    return global_idx*ny*nz + global_idy*nz + global_idz;
}

// === FGP initialization ===
extern "C" __global__ void fgp_initialize(float* image,    float* step,
                                          float* p_out,    float* q_out,    float* r_out,
                                          float* a_out,    float* b_out,    float* c_out,
                                          unsigned int nx, unsigned int ny, unsigned int nz)
{
    // 1. Prepare local cache in shared memory
    // (X <-> Z swap between cuda grid and image axis)    
    __shared__ float i[729]; // shared memory for image input
    unsigned int shared_index, global_index;

    shared_index = threadIdx.z*blockDim.y*blockDim.x + threadIdx.y*blockDim.x + threadIdx.x;
    global_index = make_global_index0(shared_index, nx, ny, nz, 81, 9);
    if(shared_index < 729 && global_index < nx*ny*nz){i[shared_index] = image[global_index];}

    shared_index += blockDim.x * blockDim.y * blockDim.z;
    global_index = make_global_index0(shared_index, nx, ny, nz, 81, 9);
    if(shared_index < 729 && global_index < nx*ny*nz){i[shared_index] = image[global_index];}
    __syncthreads();

    // 2. Find voxel coordinate & memory position + check for valid range
    // (X <-> Z swap between cuda grid and image axis)   
    unsigned int idz = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idy = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int idx = blockIdx.z * blockDim.z + threadIdx.z;

    if(idx < nx && idy < ny && idz < nz){
        global_index = idx*ny*nz + idy*nz + idz;
        shared_index = threadIdx.z*81 + threadIdx.y*9 + threadIdx.x;

        float image111 = i[shared_index];
        float temp_a = image111 - i[shared_index+81];
        float temp_b = image111 - i[shared_index+9];
        float temp_c = image111 - i[shared_index+1];

        float stepsize = step[global_index];
        temp_a *= stepsize;
        temp_b *= stepsize;
        temp_c *= stepsize;

        temp_a /= fmax(fabs(temp_a), 1.0f);
        temp_b /= fmax(fabs(temp_b), 1.0f);
        temp_c /= fmax(fabs(temp_c), 1.0f);

        a_out[global_index] = temp_a;
        b_out[global_index] = temp_b;
        c_out[global_index] = temp_c;

        p_out[global_index] = temp_a;
        q_out[global_index] = temp_b;
        r_out[global_index] = temp_c;
    }
}

// === FGP iteration ===
extern "C" __global__ void fgp_iterate(float  momentum, float* image,    float* bound, float* step,
                                       float* p_in,     float* q_in,     float* r_in,
                                       float* p_out,    float* q_out,    float* r_out,
                                       float* a_in,     float* b_in,     float* c_in,
                                       float* a_out,    float* b_out,    float* c_out,
                                       unsigned int nx, unsigned int ny, unsigned int nz)
{
    // 1. Prepare local cache in shared memory
    // (X <-> Z swap between cuda grid and image axis)    
    __shared__ float i[729]; //  9x9x9
    __shared__ float b[729]; //  9x9x9
    __shared__ float p[810]; // 10x9x9
    __shared__ float q[810]; // 9x10x9
    __shared__ float r[810]; // 9x9x10
    unsigned int shared_index, global_index, index, limit;

    limit = nx*ny*nz;

    for(unsigned int n=0; n<8; n++){
        index = threadIdx.z*blockDim.y*blockDim.x + threadIdx.y*blockDim.x + threadIdx.x + n * blockDim.x * blockDim.y * blockDim.z;

        if(index < 729){         // +++++ Read from image
            shared_index = index;
            global_index = make_global_index0(shared_index, nx, ny, nz, 81, 9);
            if(global_index < limit){i[shared_index] = image[global_index];}
        } else if(index < 1458){ // +++++ Read from bound
            shared_index = index - 729;
            global_index = make_global_index0(shared_index, nx, ny, nz, 81, 9);
            if(global_index < limit){b[shared_index] = bound[global_index];}
        } else if(index < 2268){ // +++++ Read from p_in
            shared_index = index - 1458;
            global_index = make_global_index1(shared_index, nx, ny, nz, -1, 0, 0, 81, 9);
            if(global_index < limit){p[shared_index] = p_in[global_index];}
        } else if(index < 3078){ // +++++ Read from q_in
            shared_index = index - 2268;
            global_index = make_global_index1(shared_index, nx, ny, nz, 0, -1, 0, 90, 9);
            if(global_index < limit){q[shared_index] = q_in[global_index];}
        } else if(index < 3888){ // +++++ Read from r_in
            shared_index = index - 3078;
            global_index = make_global_index1(shared_index, nx, ny, nz, 0, 0, -1, 90, 10);
            if(global_index < limit){r[shared_index] = r_in[global_index];}
        }
    }
    __syncthreads();

    // 2. Find voxel coordinate & memory position + check for valid range
    // (X <-> Z swap between cuda grid and image axis)
    unsigned int idz = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idy = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int idx = blockIdx.z * blockDim.z + threadIdx.z;

    if(idx < nx && idy < ny && idz < nz){
        // 3. Calculate negative of forward step [x = -L(p,q,r)]
        float x111 = 0.0f;
        float x211 = 0.0f;
        float x121 = 0.0f;
        float x112 = 0.0f;

        index = threadIdx.z*81 + threadIdx.y*9 + threadIdx.x + 81;
        x111 -= p[index];       // p111
        x111 += p[index-81];    // p011
        x211 -= p[index+81];    // p211
        x211 += p[index+81-81]; // p111
        x121 -= p[index+9];     // p121
        x121 += p[index+9-81];  // p021
        x112 -= p[index+1];     // p112
        x112 += p[index+1-81];  // p012

        index = threadIdx.z*90 + threadIdx.y*9 + threadIdx.x + 9;
        x111 -= q[index];      // q111
        x111 += q[index-9];    // q101
        x211 -= q[index+90];   // q211
        x211 += q[index+90-9]; // q201
        x121 -= q[index+9];    // q121
        x121 += q[index+9-9];  // q111
        x112 -= q[index+1];    // q112
        x112 += q[index+1-9];  // q102

        index = threadIdx.z*90 + threadIdx.y*10 + threadIdx.x + 1;
        x111 -= r[index];      // r111
        x111 += r[index-1];    // r110
        x211 -= r[index+90];   // r211
        x211 += r[index+90-1]; // r210
        x121 -= r[index+10];   // r121
        x121 += r[index+10-1]; // r120
        x112 -= r[index+1];    // r112
        x112 += r[index+1-1];  // r111

        // 4. Apply forward step [output = image + bound * x]
        index = threadIdx.z*81 + threadIdx.y*9 + threadIdx.x;
        x111 = fmaf(x111, b[index],    i[index]);
        x211 = fmaf(x211, b[index+81], i[index+81]);
        x121 = fmaf(x121, b[index+9],  i[index+9]);
        x112 = fmaf(x112, b[index+1],  i[index+1]);

        // 5. Calculate update step
        float temp_a = (idx==nx-1)?0.0f:x111 - x211;
        float temp_b = (idy==ny-1)?0.0f:x111 - x121;
        float temp_c = (idz==nz-1)?0.0f:x111 - x112;

        global_index = idx*ny*nz + idy*nz + idz;

        float stepsize = step[global_index];
        temp_a = fmaf(temp_a, stepsize, p[threadIdx.z*81 + threadIdx.y*9  + threadIdx.x + 81]);
        temp_b = fmaf(temp_b, stepsize, q[threadIdx.z*90 + threadIdx.y*9  + threadIdx.x +  9]);
        temp_c = fmaf(temp_c, stepsize, r[threadIdx.z*90 + threadIdx.y*10 + threadIdx.x +  1]);

        temp_a /= fmax(fabs(temp_a), 1.0f);
        temp_b /= fmax(fabs(temp_b), 1.0f);
        temp_c /= fmax(fabs(temp_c), 1.0f);

        a_out[global_index] = temp_a;
        b_out[global_index] = temp_b;
        c_out[global_index] = temp_c;

        // 6. Add momentum to update
        float temp_p = temp_a - a_in[global_index];
        float temp_q = temp_b - b_in[global_index];
        float temp_r = temp_c - c_in[global_index];

        p_out[global_index] = fmaf(temp_p, momentum, temp_a);
        q_out[global_index] = fmaf(temp_q, momentum, temp_b);
        r_out[global_index] = fmaf(temp_r, momentum, temp_c);
    }
}
