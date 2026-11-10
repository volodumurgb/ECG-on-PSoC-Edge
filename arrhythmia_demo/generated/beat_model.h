/*
* DEEPCRAFT Studio 5.14.5788.0+51541183f4b9ca433a12c0d5c3809d9a54d31f3c
* Copyright © 2023- Imagimob AB, All Rights Reserved.
* 
* Generated at 22.10.2026 15:07:32 UTC. Any changes will be lost.
* 
* Memory    Size                      Efficiency
* Buffers   40960 bytes (RAM)         80%
* Readonly  315532 bytes (Flash)      100%
* 
* Layer                          Shape           Type       Function
* Input Layer                    [1,256,1]       float      compute
*    shape = [1,256,1]
* Convolution 1D                 [256,16]        float      compute
*    filters = 16
*    kernel_size = 5
*    dilation_rate = 1
*    strides = 1
*    padding = same
*    activation = linear
*    use_bias = True
*    trainable = True
*    weight = float[5,1,16]
*    bias = float[16]
* Batch Normalization            [256,16]        float      compute
*    epsilon = 1E-05
*    trainable = True
*    scale = True
*    center = True
*    axis = 2
*    gamma = float[16]
*    beta = float[16]
*    mean = float[16]
*    variance = float[16]
* Activation                     [256,16]        float      compute
*    activation = relu
*    trainable = True
* Max pooling 1D                 [128,16]        float      compute
*    pool_size = 2
*    strides = 2
*    padding = valid
*    trainable = True
* Convolution 1D                 [128,32]        float      compute
*    filters = 32
*    kernel_size = 5
*    dilation_rate = 1
*    strides = 1
*    padding = same
*    activation = linear
*    use_bias = True
*    trainable = True
*    weight = float[5,16,32]
*    bias = float[32]
* Batch Normalization            [128,32]        float      compute
*    epsilon = 1E-05
*    trainable = True
*    scale = True
*    center = True
*    axis = 2
*    gamma = float[32]
*    beta = float[32]
*    mean = float[32]
*    variance = float[32]
* Activation                     [128,32]        float      compute
*    activation = relu
*    trainable = True
* Max pooling 1D                 [64,32]         float      compute
*    pool_size = 2
*    strides = 2
*    padding = valid
*    trainable = True
* Convolution 1D                 [64,64]         float      compute
*    filters = 64
*    kernel_size = 5
*    dilation_rate = 1
*    strides = 1
*    padding = same
*    activation = linear
*    use_bias = True
*    trainable = True
*    weight = float[5,32,64]
*    bias = float[64]
* Batch Normalization            [64,64]         float      compute
*    epsilon = 1E-05
*    trainable = True
*    scale = True
*    center = True
*    axis = 2
*    gamma = float[64]
*    beta = float[64]
*    mean = float[64]
*    variance = float[64]
* Activation                     [64,64]         float      compute
*    activation = relu
*    trainable = True
* Max pooling 1D                 [32,64]         float      compute
*    pool_size = 2
*    strides = 2
*    padding = valid
*    trainable = True
* Flatten                        [2048]          float      compute
* Dense                          [32]            float      compute
*    units = 32
*    use_bias = True
*    activation = relu
*    trainable = True
*    weight = float[2048,32]
*    bias = float[32]
* Dense                          [3]             float      compute
*    units = 3
*    use_bias = True
*    activation = linear
*    trainable = True
*    weight = float[32,3]
*    bias = float[3]
* 
* Exported functions:
* 
* void ECGAB_compute(const float *restrict data_in, float *restrict data_out)
*    Description: Compute a forward pass
*    Parameter data_in is Input of size float[1,256,1].
*    Parameter data_out is Output of size float[3].
* 
* void ECGAB_init(void)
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

#ifndef _ECGAB_BEAT_MODEL_H_
#define _ECGAB_BEAT_MODEL_H_
#ifdef _MSC_VER
#pragma once
#endif

#include <stdint.h>
#define ECGAB_API_FUNCTION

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

// data_in [1,256,1] (1024 bytes)
#define ECGAB_DATA_IN_COUNT (256)
#define ECGAB_DATA_IN_TYPE float
#define ECGAB_DATA_IN_TYPE_ID IMAGINET_TYPES_FLOAT32
#define ECGAB_DATA_IN_SCALE (1)
#define ECGAB_DATA_IN_OFFSET (0)
#define ECGAB_DATA_IN_IS_QUANTIZED (0)

// data_out [3] (12 bytes)
#define ECGAB_DATA_OUT_COUNT (3)
#define ECGAB_DATA_OUT_TYPE float
#define ECGAB_DATA_OUT_TYPE_ID IMAGINET_TYPES_FLOAT32
#define ECGAB_DATA_OUT_SCALE (1)
#define ECGAB_DATA_OUT_OFFSET (0)
#define ECGAB_DATA_OUT_IS_QUANTIZED (0)

#define ECGAB_KEY_MAX (44)



// Return codes
#define ECGAB_RET_SUCCESS 0
#define ECGAB_RET_NODATA -1
#define ECGAB_RET_NOMEM -2

// Exported methods
void ECGAB_compute(const float *restrict data_in, float *restrict data_out);
void ECGAB_init(void);

#endif /* _ECGAB_BEAT_MODEL_H_ */
