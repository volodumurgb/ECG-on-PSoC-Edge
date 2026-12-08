# Float32 TFLM on CM55. Enable only after export_model.py parity/generation gates.
ifneq ($(findstring ECG_ENABLE_CNN 1,$(file <../shared/ecg_model_enabled.h)),)
NN_RUNTIME?=deepcraft
ECG_MODEL_FOLDER?=$(NN_RUNTIME)
PREBUILD+=python ../optimization/check_artifact.py --runtime $(NN_RUNTIME) --model-folder $(ECG_MODEL_FOLDER) --rr-mode $(if $(filter 1,$(ECG_RR_MEDIAN)),median8,ema)
CY_IGNORE+=runtime generated
INCLUDES+=runtime
SOURCES+=runtime/nn_profile.c
ifeq ($(ECG_BENCHMARK),1)
LDFLAGS+=-Wl,--wrap=_sbrk
endif
ifeq ($(NN_RUNTIME),baseline)
DEFINES+=ECG_NN_RUNTIME=1
SOURCES+=runtime/backend_baseline.c
# Infineon's CM55 prebuilt TFLM distribution is selected by COMPONENT_U55.
# Float32 operators execute on CM55; this does not quantize the model for NPU.
NPU=U55
COMPONENTS+=U55 ML_TFLM ML_FLOAT32
DEFINES+=TF_LITE_STATIC_MEMORY TF_LITE_STRIP_ERROR_STRINGS
CY_IGNORE+=mtb_ml_gen
INCLUDES+=mtb_ml_gen/mtb_ml_models
SOURCES+=$(wildcard mtb_ml_gen/mtb_ml_models/ECG_CNN_tflm_model_float.c*)
else ifeq ($(NN_RUNTIME),deepgate)
DEFINES+=ECG_NN_RUNTIME=2
CY_IGNORE+=mtb_ml_gen ../../mtb_shared/ml-middleware/latest-v3.X ../../mtb_shared/ml-tflite-micro/latest-v3.X
ifeq ($(wildcard generated/deepgate/deepgate_project_binding.c),)
$(error DeepGate compiler artifact missing: install generated/deepgate/deepgate_project_binding.c implementing optimization/deepgate_project_binding.h)
endif
INCLUDES+=../optimization generated/deepgate
SOURCES+=runtime/backend_deepgate.c $(wildcard generated/deepgate/*.c) $(wildcard generated/deepgate/*.cpp)
else ifeq ($(NN_RUNTIME),deepcraft)
DEFINES+=ECG_NN_RUNTIME=3
CY_IGNORE+=mtb_ml_gen ../../mtb_shared/ml-middleware/latest-v3.X ../../mtb_shared/ml-tflite-micro/latest-v3.X
ifeq ($(wildcard generated/deepcraft/ecg_model.h),)
$(error DEEPCRAFT generated model missing: run optimization/export_deepcraft.py)
endif
INCLUDES+=generated/deepcraft
SOURCES+=runtime/backend_deepcraft.c $(wildcard generated/deepcraft/*.c)
else ifeq ($(NN_RUNTIME),compact)
DEFINES+=ECG_NN_RUNTIME=4
CY_IGNORE+=mtb_ml_gen ../../mtb_shared/ml-middleware/latest-v3.X ../../mtb_shared/ml-tflite-micro/latest-v3.X
ifeq ($(wildcard generated/compact/compact_model.h),)
$(error Compact DEEPCRAFT model missing: run research/beat_classifier/export.py)
endif
INCLUDES+=generated/compact
SOURCES+=generated/compact/compact_model.c
else ifneq ($(filter $(NN_RUNTIME),compact_u55 compact_int8),)
ifeq ($(NN_RUNTIME),compact_u55)
DEFINES+=ECG_NN_RUNTIME=5
else
DEFINES+=ECG_NN_RUNTIME=6
endif
NPU=U55
COMPONENTS+=U55 ML_TFLM ML_INT8x8
DEFINES+=TF_LITE_STATIC_MEMORY TF_LITE_STRIP_ERROR_STRINGS NN_TYPE=int8x8
# Keep default per-operator cache maintenance until target parity is verified.
DEFINES+=CY_ML_MODEL_MEM=.cy_socmem_data
CY_IGNORE+=mtb_ml_gen
INCLUDES+=generated/$(ECG_MODEL_FOLDER)
SOURCES+=runtime/compact/int8_backend.c generated/$(ECG_MODEL_FOLDER)/ECGU_tflm_model_int8x8.c
else
$(error NN_RUNTIME must be baseline, deepgate, deepcraft, compact, compact_u55, or compact_int8)
endif
else
CY_IGNORE+=runtime generated
CY_IGNORE+=mtb_ml_gen ../../mtb_shared/ml-middleware/latest-v3.X ../../mtb_shared/ml-tflite-micro/latest-v3.X
endif
