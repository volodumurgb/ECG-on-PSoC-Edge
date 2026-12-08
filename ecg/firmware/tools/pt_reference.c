#include <stdint.h>
#include <stdio.h>
#include "../proj_cm33_ns/PanTompkins.h"
#include "../shared/ecg_config.h"
int main(int argc, char **argv)
{
    if (argc != 2) return 2;
    FILE *input = fopen(argv[1], "rb");
    if (!input) return 2;
    PT_init();
    uint64_t index = 0;
    int low, high;
    while ((low = fgetc(input)) != EOF && (high = fgetc(input)) != EOF) {
        uint16_t bits = (uint16_t)((unsigned)low | ((unsigned)high << 8));
        int16_t raw = (int16_t)(bits < 0x8000u ? (int32_t)bits : (int32_t)bits - 65536);
        int16_t delay = PT_StateMachine(ecg_scale_for_pt(raw));
        if (delay > 0) {
            char buffer[96];
            snprintf(buffer, sizeof(buffer), "%llu,%d,%d\n",
                     (unsigned long long)index, delay, PT_get_HRV_RMSSD_output());
            fputs(buffer, stdout);
        }
        ++index;
    }
    fclose(input);
    return 0;
}
