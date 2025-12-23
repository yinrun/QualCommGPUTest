// MatMul Kernel - llama.cpp style implementation
// Based on llama.cpp's kernel_mul_mm_f32_f32_l4_lm design
// Adapted for FP16 (half precision) on Adreno GPU
//
// Key features from llama.cpp:
// - BM=64, BN=64, BK=16 (balanced block size)
// - TM=4, TN=8 (each work item processes 4x8=32 outputs)
// - Work group: 16x8 = 128 work items
// - Register-level caching: cache_a[TM], cache_b[TN]
// - 32 accumulators: sums[TM*TN]
// - Cooperative loading pattern

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define LOAD_VEC_A 4  // Use half4 for loading A matrix
#define LOAD_VEC_B 4  // Use half4 for loading B matrix

#define BM 64   // M dimension block size
#define BN 64   // N dimension block size
#define BK 16   // K dimension block size (processed per iteration)
#define TM 4    // Each work item processes M dimension 4 elements
#define TN 8    // Each work item processes N dimension 8 elements

__kernel void matmul_llama_style(
    __global const half* A,
    __global const half* B,
    __global half* C,
    const int M,
    const int N,
    const int K
) {
    // Local memory tiles
    __local half buf_a[BM * BK];  // 64 * 16 = 1024 elements
    __local half buf_b[BN * BK];  // 64 * 16 = 1024 elements

    // Work item indices
    const int ir = get_group_id(0);   // Block row index
    const int ic = get_group_id(1);   // Block column index
    const int tid = get_local_id(0);  // Work item ID within work group (0-127)

    // Work item mapping to output elements
    // Each work item handles TM x TN = 4 x 8 = 32 output elements
    const int th_r = tid % (BM / TM);  // Row index within block (0-15)
    const int th_c = tid / (BM / TM);  // Column index within block (0-7)

    // Loading indices for cooperative loading
    const int loadr_a = tid % (BK / LOAD_VEC_A);  // K dimension position (0-3)
    const int loadc_a = tid / (BK / LOAD_VEC_A);  // M dimension position (0-31)
    const int loadr_b = tid % (BK / LOAD_VEC_B);  // K dimension position (0-3)
    const int loadc_b = tid / (BK / LOAD_VEC_B);  // N dimension position (0-31)

    const int loadstride_a = get_local_size(0) * LOAD_VEC_A / BK;  // 128 * 4 / 16 = 32
    const int loadstride_b = get_local_size(0) * LOAD_VEC_B / BK;  // 128 * 4 / 16 = 32

    // Output position for this work item
    const int dr = ir * BM + th_r * TM;  // Starting row in output matrix
    const int dc = ic * BN + th_c * TN;  // Starting column in output matrix

    // Register-level cache (llama.cpp style)
    half cache_a[TM];  // Cache for A matrix (4 elements)
    half cache_b[TN];  // Cache for B matrix (8 elements)

    // Accumulators (32 accumulators for 32 outputs)
    half sums[TM * TN];  // 4 * 8 = 32 accumulators

    // Initialize accumulators
    for (int i = 0; i < TM * TN; i++) {
        sums[i] = 0.0h;
    }

    // Main computation loop: process K dimension in blocks of BK
    for (int block = 0; block < K; block += BK) {
        // Cooperative loading: Load A matrix to local memory (llama.cpp style)
        // Memory layout: buf_a[k * BM + m] where k is K index (0-15), m is M index (0-63)
        for (int l = 0; l < BM; l += loadstride_a) {
            int row_idx = loadc_a + l;
            if (row_idx < BM) {
                int global_row = ir * BM + row_idx;
                int k_start = block + loadr_a * LOAD_VEC_A;
                if (global_row < M && k_start < block + BK && k_start + LOAD_VEC_A <= K) {
                    // Load using half4 (vectorized) - coalesced access
                    half4 a_vec = vload4(0, (__global const half*)(A + global_row * K + k_start));
                    // Store in buf_a[k * BM + m] layout
                    int k_local = loadr_a * LOAD_VEC_A;
                    if (k_local < BK) buf_a[k_local * BM + row_idx] = a_vec.s0;
                    if (k_local + 1 < BK) buf_a[(k_local + 1) * BM + row_idx] = a_vec.s1;
                    if (k_local + 2 < BK) buf_a[(k_local + 2) * BM + row_idx] = a_vec.s2;
                    if (k_local + 3 < BK) buf_a[(k_local + 3) * BM + row_idx] = a_vec.s3;
                } else {
                    // Handle boundary conditions
                    for (int v = 0; v < LOAD_VEC_A; v++) {
                        int k_local = loadr_a * LOAD_VEC_A + v;
                        int k_global = k_start + v;
                        if (k_local < BK) {
                            buf_a[k_local * BM + row_idx] =
                                (global_row < M && k_global < K) ? A[global_row * K + k_global] : 0.0h;
                        }
                    }
                }
            }
        }

        // Cooperative loading: Load B matrix to local memory (llama.cpp style)
        // Memory layout: buf_b[k * BN + n] where k is K index (0-15), n is N index (0-63)
        for (int l = 0; l < BN; l += loadstride_b) {
            int col_idx = loadc_b + l;
            if (col_idx < BN) {
                int global_col = ic * BN + col_idx;
                int k_start = block + loadr_b * LOAD_VEC_B;
                if (global_col < N && k_start < block + BK && k_start + LOAD_VEC_B <= K) {
                    // Load using half4 (vectorized)
                    // B is stored as B[k * N + col] (row-major in K, column-major in N)
                    half4 b_vec = vload4(0, (__global const half*)(B + k_start * N + global_col));
                    // Store in buf_b[k * BN + n] layout
                    int k_local = loadr_b * LOAD_VEC_B;
                    if (k_local < BK) buf_b[k_local * BN + col_idx] = b_vec.s0;
                    if (k_local + 1 < BK) buf_b[(k_local + 1) * BN + col_idx] = b_vec.s1;
                    if (k_local + 2 < BK) buf_b[(k_local + 2) * BN + col_idx] = b_vec.s2;
                    if (k_local + 3 < BK) buf_b[(k_local + 3) * BN + col_idx] = b_vec.s3;
                } else {
                    // Handle boundary conditions
                    for (int v = 0; v < LOAD_VEC_B; v++) {
                        int k_local = loadr_b * LOAD_VEC_B + v;
                        int k_global = k_start + v;
                        if (k_local < BK) {
                            buf_b[k_local * BN + col_idx] =
                                (k_global < K && global_col < N) ? B[k_global * N + global_col] : 0.0h;
                        }
                    }
                }
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        // Compute: llama.cpp style - load to registers inside K loop
        // Process each K element: load to cache, then compute
        for (int i = 0; i < BK; i++) {
            // Load A to register cache (TM elements)
            for (int j = 0; j < TM; j++) {
                int row_in_block = th_r * TM + j;
                cache_a[j] = buf_a[i * BM + row_in_block];
            }

            // Load B to register cache (TN elements)
            for (int j = 0; j < TN; j++) {
                int col_in_block = th_c * TN + j;
                cache_b[j] = buf_b[i * BN + col_in_block];
            }

            // Compute: 32 multiply-add operations (TM * TN = 4 * 8)
            for (int cc = 0; cc < TN; cc++) {
                for (int cr = 0; cr < TM; cr++) {
                    const int sums_idx = cc * TM + cr;
                    sums[sums_idx] = mad(cache_a[cr], cache_b[cc], sums[sums_idx]);
                }
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Write results: 32 outputs per work item
    for (int cc = 0; cc < TN; cc++) {
        for (int cr = 0; cr < TM; cr++) {
            const int sums_idx = cc * TM + cr;
            int output_row = dr + cr;
            int output_col = dc + cc;
            if (output_row < M && output_col < N) {
                C[output_row * N + output_col] = sums[sums_idx];
            }
        }
    }
}
