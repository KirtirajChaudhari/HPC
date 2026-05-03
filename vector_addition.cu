/*
 * CUDA Addition of Two Large Vectors
 *
 * Compile: nvcc vector_addition.cu -o vector_addition
 * Run:     ./vector_addition
 *
 * No input required.
 *
 * Expected Output:
 *   Sample Output:
 *   0 + 0 = 0
 *   1 + 2 = 3
 *   2 + 4 = 6
 *   3 + 6 = 9
 *   4 + 8 = 12
 */

#include <stdio.h>
#include <cuda.h>

#define N 1000000

__global__ void vectorAdd(int *A, int *B, int *C, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) C[i] = A[i] + B[i];
}

int main() {
    int *h_A, *h_B, *h_C, *d_A, *d_B, *d_C;
    int size = N * sizeof(int);

    h_A = (int*)malloc(size);
    h_B = (int*)malloc(size);
    h_C = (int*)malloc(size);

    for (int i = 0; i < N; i++) { h_A[i] = i; h_B[i] = i * 2; }

    cudaMalloc((void**)&d_A, size);
    cudaMalloc((void**)&d_B, size);
    cudaMalloc((void**)&d_C, size);

    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    vectorAdd<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);

    cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);

    printf("Sample Output:\n");
    for (int i = 0; i < 5; i++)
        printf("%d + %d = %d\n", h_A[i], h_B[i], h_C[i]);

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    free(h_A); free(h_B); free(h_C);

    return 0;
}
