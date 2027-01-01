#include "AudioTapRing.h"
#include <stdatomic.h>
#include <stdlib.h>
#include <mach/mach_time.h>
#define SLOTS 128
#define FRAMES 8192
struct MBTapRing {
    _Atomic uint32_t write, read;
    _Atomic int failed;
    mach_timebase_info_data_t timebase;
    struct { uint32_t frames; uint64_t ns; float pcm[FRAMES * 2]; } slots[SLOTS];
};
MBTapRing *mb_ring_create(void) {
    MBTapRing *r = calloc(1, sizeof(*r));
    if (r) {
        atomic_init(&r->write, 0);
        atomic_init(&r->read, 0);
        atomic_init(&r->failed, 0);
        if (mach_timebase_info(&r->timebase) != KERN_SUCCESS || !r->timebase.denom) {
            free(r); return NULL;
        }
    }
    return r;
}
void mb_ring_destroy(MBTapRing *r) { free(r); }
int mb_ring_failed(MBTapRing *r) { return atomic_load_explicit(&r->failed, memory_order_relaxed); }
/* Hardware buffers are borrowed for this callback only. Copy into preallocated
   SPSC storage; no allocator, Swift/ARC, lock, log or dispatch on this thread. */
OSStatus mb_tap_io(AudioObjectID device, const AudioTimeStamp *now, const AudioBufferList *input,
                  const AudioTimeStamp *stamp, AudioBufferList *output, const AudioTimeStamp *outstamp, void *context) {
    (void)device; (void)now; (void)output; (void)outstamp;
    MBTapRing *r = context;
    if (!input->mNumberBuffers) return noErr;
    uint32_t w = atomic_load_explicit(&r->write, memory_order_relaxed);
    uint32_t next = (w + 1) % SLOTS;
    if (next == atomic_load_explicit(&r->read, memory_order_acquire)) {
        atomic_store(&r->failed, 1); return noErr;
    }
    const AudioBuffer *a = &input->mBuffers[0];
    uint32_t channels = a->mNumberChannels;
    if (!channels || !a->mData || !(stamp->mFlags & kAudioTimeStampHostTimeValid)) {
        atomic_store(&r->failed, 1); return noErr;
    }
    uint32_t n = a->mDataByteSize / sizeof(float) / channels;
    if (n > FRAMES || channels > 2) { atomic_store(&r->failed, 1); return noErr; }
    const float *left = a->mData, *right = left;
    if (channels == 1 && input->mNumberBuffers > 1) right = input->mBuffers[1].mData;
    if (!right || (channels == 1 && input->mNumberBuffers > 1 && input->mBuffers[1].mDataByteSize < n*sizeof(float))) { atomic_store(&r->failed, 1); return noErr; }
    for (uint32_t i = 0; i < n; i++) {
        r->slots[w].pcm[2*i] = left[i*channels];
        r->slots[w].pcm[2*i+1] = channels == 2 ? left[2*i+1] : right[i];
    }
    r->slots[w].frames = n;
    r->slots[w].ns = (uint64_t)(((__uint128_t)stamp->mHostTime * r->timebase.numer) / r->timebase.denom);
    atomic_store_explicit(&r->write, next, memory_order_release);
    return noErr;
}
uint32_t mb_ring_read(MBTapRing *r, float *pcm, uint32_t capacity, uint64_t *ns) {
    uint32_t i = atomic_load_explicit(&r->read, memory_order_relaxed);
    if (i == atomic_load_explicit(&r->write, memory_order_acquire)) return 0;
    uint32_t n = r->slots[i].frames;
    if (capacity < n) { atomic_store(&r->failed, 1); return 0; }
    for (uint32_t j = 0; j < n*2; j++) pcm[j] = r->slots[i].pcm[j];
    *ns = r->slots[i].ns;
    atomic_store_explicit(&r->read, (i+1)%SLOTS, memory_order_release);
    return n;
}
#include <libproc.h>
int mb_pid_descends_from(int pid, int root) {
    for (int depth = 0; depth < 64 && pid > 1; depth++) {
        if (pid == root) return 1;
        struct proc_bsdinfo info;
        if (proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, sizeof(info)) != sizeof(info)) return 0;
        pid = (int)info.pbi_ppid;
    }
    return 0;
}
