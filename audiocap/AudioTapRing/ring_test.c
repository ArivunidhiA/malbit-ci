#include "AudioTapRing.h"
#include <assert.h>
#include <stdlib.h>
int main(void) {
    MBTapRing *ring = mb_ring_create(); assert(ring);
    float pcm[] = {0.25f,-0.5f,1.0f,-1.0f}, output[4];
    AudioBufferList input = { .mNumberBuffers = 1, .mBuffers = {{ .mNumberChannels = 2, .mDataByteSize = sizeof(pcm), .mData = pcm }} };
    AudioTimeStamp stamp = { .mHostTime = 1234, .mFlags = kAudioTimeStampHostTimeValid };
    uint64_t ns = 0;
    assert(mb_ring_read(ring,output,2,&ns)==0);
    for(int i=0;i<10000;i++) {
        assert(mb_tap_io(0,&stamp,&input,&stamp,&input,&stamp,ring)==0);
        assert(mb_ring_read(ring,output,2,&ns)==2);
        for(int j=0;j<4;j++) assert(output[j]==pcm[j]);
        assert(ns>0); assert(!mb_ring_failed(ring));
    }
    for(int i=0;i<128;i++) mb_tap_io(0,&stamp,&input,&stamp,&input,&stamp,ring);
    assert(mb_ring_failed(ring));
    mb_ring_destroy(ring);
    return 0;
}
