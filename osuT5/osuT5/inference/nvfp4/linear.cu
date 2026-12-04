// Row-major X[M,K] and packed W[N,K]; cuBLASLt computes column-major W^T X.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cublasLt.h>
#include <map>
#include <tuple>
#include <memory>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

// Input-dependent scales per group of 16. Write the native 128x4 tile order
// directly; padding bytes are initialized by the same kernel.
template<typename T>
__global__ void quantize(const T* x, unsigned char* q, unsigned char* scales,
                         int rows, int groups) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int row = index / groups, group = index % groups;
    if (row >= ((rows+127)/128)*128) return;
    int tile = (row/128)*(groups/4) + group/4;
    int where = tile*512 + (row%32)*16 + ((row%128)/32)*4 + group%4;
    if (row >= rows) { scales[where] = 0; return; }
    float values[16], maximum = 0;
    union Block { uint4 vectors[sizeof(T)]; T elements[16]; __device__ Block() {} };
    Block input;
    #pragma unroll
    for(int j=0;j<sizeof(T);++j)
        input.vectors[j]=reinterpret_cast<const uint4*>(x+index*16)[j];
    #pragma unroll
    for(int j=0;j<16;++j){
        values[j]=float(input.elements[j]);
        maximum=fmaxf(maximum,fabsf(values[j]));
    }
    __nv_fp8_e4m3 scale(fmaxf(maximum*(1.f/6),1.f/512));
    scales[where] = scale.__x;
    float inverse = 1.f / float(scale);
    unsigned long long packed = 0;
    #pragma unroll
    for(int j=0;j<8;++j) {
        float2 pair = make_float2(values[2*j]*inverse,values[2*j+1]*inverse);
        unsigned char byte = __nv_cvt_float2_to_fp4x2(pair,__NV_E2M1,cudaRoundNearest);
        packed |= (unsigned long long)byte << (8*j);
    }
    reinterpret_cast<unsigned long long*>(q)[index] = packed;
}

constexpr size_t workspace_bytes = 4*1024*1024;
struct Plan {
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t w{}, x{}, y{};
    cublasLtMatmulPreference_t pref{};
    cublasLtMatmulAlgo_t algo{};
    ~Plan() {
        if(op) cublasLtMatmulDescDestroy(op);
        if(w) cublasLtMatrixLayoutDestroy(w);
        if(x) cublasLtMatrixLayoutDestroy(x);
        if(y) cublasLtMatrixLayoutDestroy(y);
        if(pref) cublasLtMatmulPreferenceDestroy(pref);
    }
};
struct Cache {
    cublasLtHandle_t handle{};
    std::map<std::tuple<int,int,int,bool>,std::unique_ptr<Plan>> plans;
    ~Cache(){plans.clear(); if(handle)cublasLtDestroy(handle);}
};
#define CHECK(call) do {auto status=(call);if(status!=CUBLAS_STATUS_SUCCESS)return int(status);}while(0)

API int fp4_linear(const void* input,const void* weight,const void* wscale,
                   const void* bias,void* output,unsigned char* scratch,
                   int m,int n,int k,int fp32,float alpha,int device,cudaStream_t stream) {
    thread_local std::map<int,Cache> devices;
    Cache& cache=devices[device];
    if(!cache.handle) CHECK(cublasLtCreate(&cache.handle));
    size_t scale_bytes=size_t((m+127)/128)*128*(k/16);
    void* workspace=scratch;
    unsigned char* xs=scratch+workspace_bytes;
    unsigned char* q=xs+scale_bytes;
    auto key=std::make_tuple(m,n,k,bias!=nullptr);
    auto found=cache.plans.find(key);
    if(found==cache.plans.end()){
        auto p=std::make_unique<Plan>();
        CHECK(cublasLtMatmulDescCreate(&p->op,CUBLAS_COMPUTE_32F,CUDA_R_32F));
        cublasOperation_t trans=CUBLAS_OP_T;
        CHECK(cublasLtMatmulDescSetAttribute(p->op,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
        auto mode=CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        CHECK(cublasLtMatmulDescSetAttribute(p->op,CUBLASLT_MATMUL_DESC_A_SCALE_MODE,&mode,sizeof(mode)));
        CHECK(cublasLtMatmulDescSetAttribute(p->op,CUBLASLT_MATMUL_DESC_B_SCALE_MODE,&mode,sizeof(mode)));
        CHECK(cublasLtMatmulDescSetAttribute(p->op,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&wscale,sizeof(wscale)));
        CHECK(cublasLtMatmulDescSetAttribute(p->op,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,&xs,sizeof(xs)));
        if(bias){
            auto epi=CUBLASLT_EPILOGUE_BIAS;
            CHECK(cublasLtMatmulDescSetAttribute(p->op,CUBLASLT_MATMUL_DESC_EPILOGUE,&epi,sizeof(epi)));
            CHECK(cublasLtMatmulDescSetAttribute(p->op,CUBLASLT_MATMUL_DESC_BIAS_POINTER,&bias,sizeof(bias)));
        }
        CHECK(cublasLtMatrixLayoutCreate(&p->w,CUDA_R_4F_E2M1,k,n,k));
        CHECK(cublasLtMatrixLayoutCreate(&p->x,CUDA_R_4F_E2M1,k,m,k));
        CHECK(cublasLtMatrixLayoutCreate(&p->y,CUDA_R_16BF,n,m,n));
        CHECK(cublasLtMatmulPreferenceCreate(&p->pref));
        CHECK(cublasLtMatmulPreferenceSetAttribute(p->pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&workspace_bytes,sizeof(workspace_bytes)));
        cublasLtMatmulHeuristicResult_t heur{}; int count=0;
        CHECK(cublasLtMatmulAlgoGetHeuristic(cache.handle,p->op,p->w,p->x,p->y,p->y,p->pref,1,&heur,&count));
        if(!count)return CUBLAS_STATUS_NOT_SUPPORTED;
        p->algo=heur.algo;
        if(cache.plans.size()>=256)cache.plans.clear();
        found=cache.plans.emplace(key,std::move(p)).first;
    }
    Plan& p=*found->second;
    CHECK(cublasLtMatmulDescSetAttribute(p.op,CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,&wscale,sizeof(wscale)));
    CHECK(cublasLtMatmulDescSetAttribute(p.op,CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,&xs,sizeof(xs)));
    if(bias)CHECK(cublasLtMatmulDescSetAttribute(p.op,CUBLASLT_MATMUL_DESC_BIAS_POINTER,&bias,sizeof(bias)));
    int blocks=int((scale_bytes+255)/256);
    if(fp32)quantize<<<blocks,256,0,stream>>>((const float*)input,q,xs,m,k/16);
    else quantize<<<blocks,256,0,stream>>>((const __nv_bfloat16*)input,q,xs,m,k/16);
    auto err=cudaGetLastError();if(err!=cudaSuccess)return 1000+int(err);
    float beta=0;
    CHECK(cublasLtMatmul(cache.handle,p.op,&alpha,weight,p.w,q,p.x,&beta,output,p.y,
                         output,p.y,&p.algo,workspace,workspace_bytes,stream));
    return 0;
}
