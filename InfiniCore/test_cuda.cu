#include <stdio.h>
__global__ void hello_cuda() {
    printf("Hello CUDA! Device ID: %d\\n", blockIdx.x);
}
int main() {
    hello_cuda<<<1,1>>>();
    cudaDeviceSynchronize();
    return 0;
}
