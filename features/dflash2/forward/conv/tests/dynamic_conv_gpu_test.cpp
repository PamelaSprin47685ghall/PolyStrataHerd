#include <dflash2/dynamic_conv.hpp>
#include <dflash2/dynamic_conv_gpu.hpp>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>
using namespace herd::dflash2;
void ck(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
int main(){
 for (int rows : {1,7,16}) for(int width : {32,128}) for(int k : {1,4,20}) {
  int gs=16; std::vector<float>x(rows*width),d(rows*k*(width/gs)),b(2*k*width),ref(x.size()),got(x.size());
  for(size_t i=0;i<x.size();++i)x[i]=float(int(i%17)-8)/9;
  for(size_t i=0;i<d.size();++i)d[i]=float(int(i%13)-6)/7;
  for(size_t i=0;i<b.size();++i)b[i]=float(int(i%19)-9)/11;
  float *dx,*dd,*db,*dy; ck(hipMalloc(&dx,x.size()*4));ck(hipMalloc(&dd,d.size()*4));ck(hipMalloc(&db,b.size()*4));ck(hipMalloc(&dy,got.size()*4));
  ck(hipMemcpy(dx,x.data(),x.size()*4,hipMemcpyHostToDevice));ck(hipMemcpy(dd,d.data(),d.size()*4,hipMemcpyHostToDevice));ck(hipMemcpy(db,b.data(),b.size()*4,hipMemcpyHostToDevice));
  for(int part=0;part<2;++part){grouped_dynamic_conv(x.data(),d.data(),b.data()+part*k*width,ref.data(),rows,width,gs,k);grouped_dynamic_conv_gpu(dx,dd,db+part*k*width,dy,rows,width,gs,k,nullptr);ck(hipMemcpy(got.data(),dy,got.size()*4,hipMemcpyDeviceToHost));for(size_t i=0;i<got.size();++i)if(std::abs(got[i]-ref[i])>1e-5f)throw std::runtime_error("convolution mismatch");}
  hipFree(dx);hipFree(dd);hipFree(db);hipFree(dy);
 }
 // Multiplication must round before addition: fused FMA produces a different
 // result here, which can change subsequent Q8_1 quantization codes.
 {
  float x=0x1.000002p0f, d=0x1.fffffcp-1f, b=-1.0f, got=0;
  float *dx,*dd,*db,*dy;
  ck(hipMalloc(&dx,4)); ck(hipMalloc(&dd,4)); ck(hipMalloc(&db,4)); ck(hipMalloc(&dy,4));
  ck(hipMemcpy(dx,&x,4,hipMemcpyHostToDevice)); ck(hipMemcpy(dd,&d,4,hipMemcpyHostToDevice)); ck(hipMemcpy(db,&b,4,hipMemcpyHostToDevice));
  grouped_dynamic_conv_gpu(dx,dd,db,dy,1,1,1,1,nullptr);
  ck(hipMemcpy(&got,dy,4,hipMemcpyDeviceToHost));
  if (got != -0x1p-23f) throw std::runtime_error("convolution fused multiply-add changed rounding");
  ck(hipFree(dx)); ck(hipFree(dd)); ck(hipFree(db)); ck(hipFree(dy));
 }
 puts("GPU dynamic convolution matches CPU");
}
