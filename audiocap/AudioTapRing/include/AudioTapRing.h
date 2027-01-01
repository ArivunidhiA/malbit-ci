#ifndef MALBIT_AUDIO_TAP_RING_H
#define MALBIT_AUDIO_TAP_RING_H
#include <CoreAudio/CoreAudio.h>
#include <stdint.h>
typedef struct MBTapRing MBTapRing;
MBTapRing * _Nullable mb_ring_create(void);
void mb_ring_destroy(MBTapRing * _Nonnull ring);
OSStatus mb_tap_io(AudioObjectID, const AudioTimeStamp * _Nonnull, const AudioBufferList * _Nonnull, const AudioTimeStamp * _Nonnull, AudioBufferList * _Nonnull, const AudioTimeStamp * _Nonnull, void * _Nullable);
uint32_t mb_ring_read(MBTapRing * _Nonnull, float * _Nonnull stereo, uint32_t capacity, uint64_t * _Nonnull host_ns);
int mb_ring_failed(MBTapRing * _Nonnull);
int mb_pid_descends_from(int pid, int root);
#endif
