/* PC runner for the firmware detector: int16 LE samples on stdin ->
 * one line per peak: index, then heart rate and regularity after the call that reported it.
 * With --windows: one line per analysed window instead (end time in s, heart rate, regularity),
 * matching what the firmware sends. */
#include <stdio.h>
#include <string.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#include "ppg_beat.h"

static void report(const ppg_t *ppg, const uint32_t *peaks, uint32_t n)
{
    for (uint32_t i = 0; i < n; ++i)
        printf("%u %.2f %.3f\n", peaks[i], ppg_heart_rate_bpm(ppg), ppg_regularity(ppg));
}

int main(int argc, char **argv)
{
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    static ppg_t ppg;
    uint32_t peaks[PPG_MAX_PEAKS];
    int windows = argc > 1 && strcmp(argv[1], "--windows") == 0;
    int flush = !windows && !(argc > 1 && strcmp(argv[1], "--no-flush") == 0);
    unsigned char b[2];
    ppg_init(&ppg);
    while (fread(b, 1, 2, stdin) == 2) {
        int v = b[0] | (b[1] << 8);
        int due = ppg.count + 1u == ppg.next;
        uint32_t n = ppg_push(&ppg, (float)(v < 32768 ? v : v - 65536), peaks);
        if (!windows)
            report(&ppg, peaks, n);
        else if (due)
            printf("%.2f %.2f %.3f\n", (double)ppg.count / PPG_FS, ppg_heart_rate_bpm(&ppg),
                   ppg_regularity(&ppg));
    }
    if (flush) {
        uint32_t n = ppg_flush(&ppg, peaks);
        report(&ppg, peaks, n);
    }
    return 0;
}
