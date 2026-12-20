#include "convert.cuh"
#include "dequantize.cuh"
#include "vecdotq.cuh"
#include <vector>
#include <random>
#include <cstring>
#include <cstdio>
#include "wide.inc"
#define OK(a) do { auto e=(a); if(e!=cudaSuccess) {fprintf(stderr,"%d %s\n",__LINE__,cudaGetErrorString(e)); exit(2);} } while (0)
template<class T> void test(int n) {
    std::vector<uint16_t> data(n*sizeof(block_iq4_xs)/2);
    std::mt19937 rng(62);
    for(size_t i=0;i<data.size();++i) data[i]=i%68?rng():rng()%0x4800;
    block_iq4_xs *p;
    T *a,*b;
    size_t size=size_t(n)*256*sizeof(T);
    OK(cudaMalloc(&p,data.size()*2)); OK(cudaMemcpy(p,data.data(),data.size()*2,cudaMemcpyHostToDevice));
    OK(cudaMalloc(&a,size)); OK(cudaMalloc(&b,size));
    auto run=[&](bool wide){
        if(wide) dequantize_iq4_xs_wide<<<(n+3)/4,128>>>(p,b,n);
        else dequantize_block_iq4_xs<<<n,32>>>(p,a);
    };
    run(0);run(1);
    std::vector<unsigned char> u(size),v(size);
    OK(cudaMemcpy(u.data(),a,size,cudaMemcpyDeviceToHost));OK(cudaMemcpy(v.data(),b,size,cudaMemcpyDeviceToHost));
    if(u!=v){fprintf(stderr,"mismatch\n");exit(3);}
    printf("exact bytes=%zu blocks=%d element=%zu us:",size,n,sizeof(T));
    cudaEvent_t st,en;
    OK(cudaEventCreate(&st)); OK(cudaEventCreate(&en));
    const int reps=n>100000?25:100;
    for(int arm:{0,1,1,0,1,0,0,1}){
        OK(cudaEventRecord(st));
        for(int i=0;i<reps;i++)run(arm);
        OK(cudaEventRecord(en)); OK(cudaEventSynchronize(en));
        float ms;OK(cudaEventElapsedTime(&ms,st,en)); printf(" %.2f",ms*1000/reps);
    }
    puts("");OK(cudaEventDestroy(st));OK(cudaEventDestroy(en));
    OK(cudaFree(p)); OK(cudaFree(a)); OK(cudaFree(b));
}
int main(int argc,char**argv){
    for(int n:{1,31,513,4096,32768,131073,262144}){
        if(argc>1 && n>atoi(argv[1]))break;
        test<float>(n);test<half>(n);test<nv_bfloat16>(n);
    }
}
