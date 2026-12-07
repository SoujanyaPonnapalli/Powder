// pausecheck: detect host pauses (hypervisor, interrupts, OS preemption) independent of the network.
//
//   pausecheck OUT_DIR DURATION_S [CPU]
//
// Busy-loops on one pinned CPU reading CLOCK_MONOTONIC. Any gap between consecutive reads >= 50 us is a moment
// this thread did not run. Per-minute log-binned histograms (same bins as pingpair, from 1 us) go to
// OUT_DIR/pause-summary.jsonl and every gap >= 1 ms to OUT_DIR/pause-events.jsonl. (Bins: 200 per decade.)
#define _GNU_SOURCE
#include <errno.h>
#include <math.h>
#include <sched.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#define BINS_PER_DECADE 200
#define NUM_BINS (BINS_PER_DECADE * 9 + 2)
#define MIN_GAP_NS 50000LL
#define EVENT_NS 1000000LL
#define EVENT_CAP 2000000ULL

static volatile sig_atomic_t stop_flag = 0;
static void on_signal(int s) { (void)s; stop_flag = 1; }

static int64_t now_ns(clockid_t c) {
    struct timespec t;
    clock_gettime(c, &t);
    return (int64_t)t.tv_sec * 1000000000LL + t.tv_nsec;
}

static int bin_of(int64_t ns) {
    if (ns < 1000) return 0;
    int b = (int)floor(log10((double)ns / 1000.0) * BINS_PER_DECADE) + 1;
    return b >= NUM_BINS - 1 ? NUM_BINS - 1 : b;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: pausecheck OUT_DIR DURATION_S [CPU]\n");
        return 2;
    }
    const char *dir = argv[1];
    double duration = atof(argv[2]);
    int cpu = argc > 3 ? atoi(argv[3]) : -1;
    if (duration <= 0) return 2;
    mkdir(dir, 0755);
    char path[4096];
    snprintf(path, sizeof path, "%s/pause-summary.jsonl", dir);
    FILE *sum = fopen(path, "a");
    snprintf(path, sizeof path, "%s/pause-events.jsonl", dir);
    FILE *ev = fopen(path, "a");
    if (!sum || !ev) { perror("open"); return 1; }
    if (cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu, &set);
        if (sched_setaffinity(0, sizeof set, &set) != 0) perror("sched_setaffinity");
    }
    signal(SIGTERM, on_signal);
    signal(SIGINT, on_signal);

    static uint64_t counts[NUM_BINS];
    uint64_t n = 0, events = 0, dropped = 0, loops = 0;
    int64_t max_gap = 0;
    double sum_ns = 0;
    int64_t start = now_ns(CLOCK_MONOTONIC), end = start + (int64_t)(duration * 1e9);
    int64_t minute = now_ns(CLOCK_REALTIME) / 60000000000LL;
    int64_t prev = start;
    for (;;) {
        int64_t t = now_ns(CLOCK_MONOTONIC);
        int64_t gap = t - prev;
        prev = t;
        loops++;
        if (gap >= MIN_GAP_NS) {
            counts[bin_of(gap)]++;
            n++;
            sum_ns += (double)gap;
            if (gap > max_gap) max_gap = gap;
            if (gap >= EVENT_NS) {
                if (events < EVENT_CAP) {
                    fprintf(ev, "{\"stream\":\"pause\",\"gap_ns\":%lld,\"wall_ns\":%lld}\n", (long long)gap,
                            (long long)now_ns(CLOCK_REALTIME));
                    events++;
                } else {
                    dropped++;
                }
            }
        }
        if ((loops & 0xFFFF) == 0 || stop_flag || t >= end) {
            int64_t m = now_ns(CLOCK_REALTIME) / 60000000000LL;
            int last = stop_flag || t >= end;
            if (m != minute || last) {
                fprintf(sum, "{\"stream\":\"pause\",\"minute\":%lld,\"n\":%llu,\"max_ns\":%lld,\"sum_ns\":%.0f,"
                        "\"loops\":%llu,\"events_dropped\":%llu,\"min_gap_ns\":%lld,\"bins\":{",
                        (long long)minute, (unsigned long long)n, (long long)max_gap, sum_ns,
                        (unsigned long long)loops, (unsigned long long)dropped, (long long)MIN_GAP_NS);
                int first = 1;
                for (int i = 0; i < NUM_BINS; i++) {
                    if (counts[i]) {
                        fprintf(sum, "%s\"%d\":%llu", first ? "" : ",", i, (unsigned long long)counts[i]);
                        first = 0;
                    }
                }
                fprintf(sum, "}}\n");
                fflush(sum);
                fflush(ev);
                memset(counts, 0, sizeof counts);
                n = 0; max_gap = 0; sum_ns = 0; loops = 0; dropped = 0;
                minute = m;
                // The bookkeeping itself must not count as a pause.
                prev = now_ns(CLOCK_MONOTONIC);
            }
            if (last) break;
        }
    }
    fclose(sum);
    fclose(ev);
    return 0;
}
