#include "pascal/common-all.cuh"
#include "vecdotq.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <random>
#include "pair.inc"
#define CHECK(call) do { auto err = (call); if(err != cudaSuccess) {fprintf(stderr,"%d %s\n", __LINE__, cudaGetErrorString(err)); exit(2);} } while(false)
int main(int argc, char **argv) {
    cudaDeviceProp dev;
    CHECK(cudaGetDeviceProperties(&dev,0));
    printf("%s %d SMs\n",dev.name,dev.multiProcessorCount);
    for(int n: {1025, 4096, 32768, 131072, 262144, 262145, 524288, 1048576}) {
        if(argc > 1 && n > atoi(argv[1])) break;
        const int nh=n<10000?2:1, ns=n<10000?2:1;
        const int t=(n+31)/32;
        const int k1=144,v1=162,k2=k1*n+18,v2=v1*n+36,k3=nh*k2,v3=nh*v2;
        const size_t count=size_t(t)*2304*nh*ns;
        std::vector<uint16_t> buf(size_t(ns)*v3/2);
        std::mt19937 rng(62);
        for(size_t i=0;i<buf.size();i++) buf[i]=i%9 ? rng() : (0x2800+(rng()%2048));
        char *k,*v; int *ref,*out;
        CHECK(cudaMalloc(&k,ns*k3)); CHECK(cudaMalloc(&v,ns*v3));
        CHECK(cudaMalloc(&ref,8*count)); CHECK(cudaMalloc(&out,8*count));
        CHECK(cudaMemcpy(k,buf.data(),ns*k3,cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(v,buf.data(),ns*v3,cudaMemcpyHostToDevice));
        auto launch=[&](bool fused){
            if(fused) {
                lp111_pack_iq4_pair<<<dim3(std::min(t,32*dev.multiProcessorCount),nh*ns),256>>>(k,v,n,t,nh,k1,k2,k3,v1,v2,v3,out,out+count);
            } else {
                lp111_v8t<GGML_TYPE_IQ4_NL><<<dim3(std::min(t,1024),nh*ns),256>>>(v,n,t,nh,v1,v2,v3,ref+count);
                lp111_k8t<GGML_TYPE_IQ4_NL><<<dim3(std::min(t*9,1024),nh*ns),256>>>(k,n,t,nh,k1,k2,k3,ref);
            }
            CHECK(cudaGetLastError());
        };
        launch(false); launch(true);
        std::vector<int> a(65536),b(65536);
        for(size_t i=0;i<count*2;i+=a.size()) {
            size_t len=std::min(count*2-i,a.size())*4;
            CHECK(cudaMemcpy(a.data(),ref+i,len,cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(b.data(),out+i,len,cudaMemcpyDeviceToHost));
            if(memcmp(a.data(),b.data(),len)) { printf("FAIL %d %zu\n",n,i); return 1; }
        }
        printf("rows=%d words=%zu exact ABBA-us",n,2*count);
        cudaEvent_t begin,end;
        CHECK(cudaEventCreate(&begin)); CHECK(cudaEventCreate(&end));
        int reps=std::max(3,std::min(100,2000000/n));
        for(bool arm:{false,true,true,false,true,false,false,true}) {
            launch(arm);
            CHECK(cudaEventRecord(begin));
            for(int i=0;i<reps;i++) launch(arm);
            CHECK(cudaEventRecord(end)); CHECK(cudaEventSynchronize(end));
            float ms; CHECK(cudaEventElapsedTime(&ms,begin,end));
            printf(" %.2f",1000*ms/reps);
        }
        puts(""); fflush(stdout);
        CHECK(cudaEventDestroy(begin)); CHECK(cudaEventDestroy(end));
        CHECK(cudaFree(k)); CHECK(cudaFree(v)); CHECK(cudaFree(ref)); CHECK(cudaFree(out));
    }
}
