#include <ATen/ATen.h>
#include <torch/library.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

extern "C" int fp4_linear(const void*,const void*,const void*,const void*,void*,unsigned char*,
                          int,int,int,int,float,int,cudaStream_t);

static std::optional<at::Tensor> linear(const at::Tensor& input,const at::Tensor& w,const at::Tensor& scale,
                       const std::optional<at::Tensor>& bias,double alpha,int64_t n) {
    TORCH_CHECK(input.is_cuda() && input.dim()==2 && input.is_contiguous() &&
        (input.scalar_type()==at::kBFloat16 || input.scalar_type()==at::kFloat));
    const int64_t m=input.size(0), k=input.size(1);
    TORCH_CHECK(m>0 && n>0 && k>0 && n%32==0 && k%64==0 && m*k<=INT_MAX && n*k<=INT_MAX);
    TORCH_CHECK(w.device()==input.device() && w.scalar_type()==at::kFloat4_e2m1fn_x2 &&
        w.dim()==2 && w.size(0)==k/2 && w.size(1)==n && w.stride(0)==1 && w.stride(1)==k/2);
    TORCH_CHECK(scale.device()==input.device() && scale.scalar_type()==at::kFloat8_e4m3fn &&
        scale.is_contiguous() && scale.numel()==((n+127)/128)*128*(k/16));
    TORCH_CHECK(!bias || (bias->device()==input.device() && bias->scalar_type()==at::kBFloat16 &&
        bias->is_contiguous() && bias->numel()==n));
    TORCH_CHECK(reinterpret_cast<uintptr_t>(input.data_ptr())%16==0);
    c10::cuda::CUDAGuard guard(input.device());
    auto scratch=at::empty({(4<<20)+((m+127)/128)*128*(k/16)+m*(k/2)},input.options().dtype(at::kByte));
    auto y=at::empty({m,n},input.options().dtype(at::kBFloat16));
    auto stream=c10::cuda::getCurrentCUDAStream(input.get_device());
    int status=fp4_linear(input.data_ptr(),w.data_ptr(),scale.data_ptr(),bias?bias->data_ptr():nullptr,
                          y.data_ptr(),scratch.data_ptr<unsigned char>(),int(m),int(n),int(k),
                          input.scalar_type()==at::kFloat,float(alpha),input.get_device(),stream.stream());
    if(status==15)return std::nullopt;
    TORCH_CHECK(status==0,"NVFP4 kernel failed: ",status);
    return y;
}

TORCH_LIBRARY(p6_nvfp4,m){
    m.def("linear(Tensor input, Tensor weight, Tensor scales, Tensor? bias, float alpha, int n) -> Tensor?");
}
TORCH_LIBRARY_IMPL(p6_nvfp4,CUDA,m){m.impl("linear",linear);}
