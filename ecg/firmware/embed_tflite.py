"""Package a parity-checked float32 TFLite for the documented MTB ML API.

Fallback when ML Configurator is unavailable. Does not optimize/quantize the
model. The runtime validates a conservative arena allocation on the CM55.
"""
from pathlib import Path

def embed_tflite(tflite: Path, generated: Path):
    data = tflite.read_bytes()
    if len(data) < 8 or data[4:8] != b"TFL3":
        raise ValueError("Expected a TFLite FlatBuffer")
    models = generated/"mtb_ml_models"
    models.mkdir(parents=True, exist_ok=True)
    header = models/"ECG_CNN_tflm_model_float.h"
    header.write_text(
        "#ifndef ECG_CNN_TFLM_MODEL_FLOAT_H\n#define ECG_CNN_TFLM_MODEL_FLOAT_H\n"
        "#include <stdint.h>\n#ifdef __cplusplus\nextern \"C\" {\n#endif\n"
        f"#define ECG_CNN_MODEL_BIN_LEN {len(data)}u\n"
        "#define ECG_CNN_ARENA_SIZE (512u * 1024u)\n"
        "extern const uint8_t ECG_CNN_model_bin[ECG_CNN_MODEL_BIN_LEN];\n"
        "#ifdef __cplusplus\n}\n#endif\n#endif\n", encoding="utf-8")
    with (models/"ECG_CNN_tflm_model_float.c").open("w", encoding="utf-8") as file:
        file.write('#include "ECG_CNN_tflm_model_float.h"\n')
        file.write("/* Exact float32 TFLite bytes; no re-training or quantization. */\n")
        file.write("__attribute__((aligned(16))) const uint8_t ECG_CNN_model_bin[ECG_CNN_MODEL_BIN_LEN] = {\n")
        for offset in range(0, len(data), 16):
            file.write("    " + ",".join(f"0x{byte:02x}" for byte in data[offset:offset+16]) + ",\n")
        file.write("};\n")
