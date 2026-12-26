#include <stddef.h>

char *phone_bench_run(const char *model, const char *audio, const char *text, const char *output, float window,
                      float context, size_t threads);
void phone_bench_free(char *report);
