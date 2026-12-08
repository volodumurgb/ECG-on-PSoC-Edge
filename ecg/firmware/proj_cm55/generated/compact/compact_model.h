/*
* DEEPCRAFT Studio 5.14.5788.0+51541183f4b9ca433a12c0d5c3809d9a54d31f3c
* Copyright © 2023- Imagimob AB, All Rights Reserved.
* 
* Generated at 10.11.2026 23:48:19 UTC. Any changes will be lost.
* 
* Memory    Size                      Efficiency
* Buffers   16384 bytes (RAM)         100%
* Readonly  31936 bytes (Flash)       100%
* 
* Layer                          Shape           Type       Function
* Input Layer                    [1,256,3]       float      compute
*    shape = [1,256,3]
* Convolution 1D                 [256,8]         float      compute
*    filters = 8
*    kernel_size = 7
*    dilation_rate = 1
*    strides = 1
*    padding = same
*    activation = linear
*    use_bias = True
*    trainable = True
*    weight = float[7,3,8]
*    bias = float[8]
* Batch Normalization            [256,8]         float      compute
*    epsilon = 1E-05
*    trainable = True
*    scale = True
*    center = True
*    axis = 2
*    gamma = float[8]
*    beta = float[8]
*    mean = float[8]
*    variance = float[8]
* Activation                     [256,8]         float      compute
*    activation = relu
*    trainable = True
* Max pooling 1D                 [128,8]         float      compute
*    pool_size = 2
*    strides = 2
*    padding = valid
*    trainable = True
* Convolution 1D                 [128,12]        float      compute
*    filters = 12
*    kernel_size = 5
*    dilation_rate = 1
*    strides = 1
*    padding = same
*    activation = linear
*    use_bias = True
*    trainable = True
*    weight = float[5,8,12]
*    bias = float[12]
* Batch Normalization            [128,12]        float      compute
*    epsilon = 1E-05
*    trainable = True
*    scale = True
*    center = True
*    axis = 2
*    gamma = float[12]
*    beta = float[12]
*    mean = float[12]
*    variance = float[12]
* Activation                     [128,12]        float      compute
*    activation = relu
*    trainable = True
* Max pooling 1D                 [64,12]         float      compute
*    pool_size = 2
*    strides = 2
*    padding = valid
*    trainable = True
* Convolution 1D                 [64,16]         float      compute
*    filters = 16
*    kernel_size = 5
*    dilation_rate = 1
*    strides = 1
*    padding = same
*    activation = linear
*    use_bias = True
*    trainable = True
*    weight = float[5,12,16]
*    bias = float[16]
* Batch Normalization            [64,16]         float      compute
*    epsilon = 1E-05
*    trainable = True
*    scale = True
*    center = True
*    axis = 2
*    gamma = float[16]
*    beta = float[16]
*    mean = float[16]
*    variance = float[16]
* Activation                     [64,16]         float      compute
*    activation = relu
*    trainable = True
* Max pooling 1D                 [16,16]         float      compute
*    pool_size = 4
*    strides = 4
*    padding = valid
*    trainable = True
* Flatten                        [256]           float      compute
* Dense                          [24]            float      compute
*    units = 24
*    use_bias = True
*    activation = relu
*    trainable = True
*    weight = float[256,24]
*    bias = float[24]
* Dense                          [4]             float      compute
*    units = 4
*    use_bias = True
*    activation = linear
*    trainable = True
*    weight = float[24,4]
*    bias = float[4]
* 
* Exported functions:
* 
* void ECGC_compute(const float *restrict data_in, float *restrict data_out)
*    Description: Compute a forward pass
*    Parameter data_in is Input of size float[1,256,3].
*    Parameter data_out is Output of size float[4].
* 
* void ECGC_init(void)
*    Description: Initializes buffers to initial state. This function also works as a reset function.
* 
* 
* Disclaimer:
*   The generated code relies on the optimizations done by the C compiler.
*   For example many for-loops of length 1 must be removed by the optimizer.
*   This can only be done if the functions are inlined and simplified.
*   Check disassembly if unsure.
*   tl;dr Compile using gcc with -O3 or -Ofast
*/

#ifndef _ECGC_COMPACT_MODEL_H_
#define _ECGC_COMPACT_MODEL_H_
#ifdef _MSC_VER
#pragma once
#endif

#include <stdint.h>
#define ECGC_API_FUNCTION

// First nibble is bit encoding, second nibble is number of bytes
#define IMAGINET_TYPES_NONE	(0x0)
#define IMAGINET_TYPES_FLOAT32	(0x14)
#define IMAGINET_TYPES_FLOAT64	(0x18)
#define IMAGINET_TYPES_INT8	(0x21)
#define IMAGINET_TYPES_INT16	(0x22)
#define IMAGINET_TYPES_INT32	(0x24)
#define IMAGINET_TYPES_INT64	(0x28)
#define IMAGINET_TYPES_QDYN8	(0x31)
#define IMAGINET_TYPES_QDYN16	(0x32)
#define IMAGINET_TYPES_QDYN32	(0x34)

// data_in [1,256,3] (3072 bytes)
#define ECGC_DATA_IN_COUNT (768)
#define ECGC_DATA_IN_TYPE float
#define ECGC_DATA_IN_TYPE_ID IMAGINET_TYPES_FLOAT32
#define ECGC_DATA_IN_SCALE (1)
#define ECGC_DATA_IN_OFFSET (0)
#define ECGC_DATA_IN_IS_QUANTIZED (0)

// data_out [4] (16 bytes)
#define ECGC_DATA_OUT_COUNT (4)
#define ECGC_DATA_OUT_TYPE float
#define ECGC_DATA_OUT_TYPE_ID IMAGINET_TYPES_FLOAT32
#define ECGC_DATA_OUT_SCALE (1)
#define ECGC_DATA_OUT_OFFSET (0)
#define ECGC_DATA_OUT_IS_QUANTIZED (0)

#define ECGC_KEY_MAX (44)



// Return codes
#define ECGC_RET_SUCCESS 0
#define ECGC_RET_NODATA -1
#define ECGC_RET_NOMEM -2

// Exported methods
void ECGC_compute(const float *restrict data_in, float *restrict data_out);
void ECGC_init(void);

#endif /* _ECGC_COMPACT_MODEL_H_ */
