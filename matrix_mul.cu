/*
 * CUDA Matrix Multiplication (A x B = C)
 *
 * Compile: nvcc matrix_mul.cu -o matrix_mul
 * Run:     ./matrix_mul
 *
 * No input required. A = 3x3, B = Identity matrix.
 *
 * Expected Output:
 *   Result Matrix:
 *   1 2 3
 *   4 5 6
 *   7 8 9
 */

#include <stdio.h>
#include <cuda.h>

#define N 3

__global__ void matrixMul(int *A, int *B, int *C, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n && col < n) {
        int sum = 0;
        for (int k = 0; k < n; k++)
            sum += A[row * n + k] * B[k * n + col];
        C[row * n + col] = sum;
    }
}

int main() {
    int h_A[N][N] = {{1,2,3},{4,5,6},{7,8,9}};
    int h_B[N][N] = {{1,0,0},{0,1,0},{0,0,1}};  // Identity matrix
    int h_C[N][N];
    int *d_A, *d_B, *d_C;
    int size = N * N * sizeof(int);

    cudaMalloc((void**)&d_A, size);
    cudaMalloc((void**)&d_B, size);
    cudaMalloc((void**)&d_C, size);

    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((N + 15) / 16, (N + 15) / 16);

    matrixMul<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);

    cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);

    printf("Result Matrix:\n");
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++)
            printf("%d ", h_C[i][j]);
        printf("\n");
    }

    cudaFree(d_A); cudaFree(d_B); cudaFree(d_C);
    return 0;
}
