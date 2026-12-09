#pragma once
#include_next <library_types.h>

#ifndef cudaDataType_t
#define cudaDataType musaDataType
#define cudaDataType_t musaDataType_t
#define CUDA_R_16F MUSA_R_16F
#define CUDA_C_16F MUSA_C_16F
#define CUDA_R_16BF MUSA_R_16BF
#define CUDA_C_16BF MUSA_C_16BF
#define CUDA_R_32F MUSA_R_32F
#define CUDA_C_32F MUSA_C_32F
#define CUDA_R_64F MUSA_R_64F
#define CUDA_C_64F MUSA_C_64F
#define CUDA_R_4I MUSA_R_4I
#define CUDA_C_4I MUSA_C_4I
#define CUDA_R_4U MUSA_R_4U
#define CUDA_C_4U MUSA_C_4U
#define CUDA_R_8I MUSA_R_8I
#define CUDA_C_8I MUSA_C_8I
#define CUDA_R_8U MUSA_R_8U
#define CUDA_C_8U MUSA_C_8U
#define CUDA_R_16I MUSA_R_16I
#define CUDA_C_16I MUSA_C_16I
#define CUDA_R_16U MUSA_R_16U
#define CUDA_C_16U MUSA_C_16U
#define CUDA_R_32I MUSA_R_32I
#define CUDA_C_32I MUSA_C_32I
#define CUDA_R_32U MUSA_R_32U
#define CUDA_C_32U MUSA_C_32U
#define CUDA_R_64I MUSA_R_64I
#define CUDA_C_64I MUSA_C_64I
#define CUDA_R_64U MUSA_R_64U
#define CUDA_C_64U MUSA_C_64U
#define CUDA_R_8F_E4M3 MUSA_R_8F_E4M3
#define CUDA_R_8F_E5M2 MUSA_R_8F_E5M2
#endif
