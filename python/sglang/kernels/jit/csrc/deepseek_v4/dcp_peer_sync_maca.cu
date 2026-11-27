#include <mcr/mc_runtime.h>
#include <stdint.h>
__global__ void peer_ready(uint64_t *table, int rank, int *error) {
 if(threadIdx.x != 0) return;
 volatile int *local=(volatile int*)table[rank];
 int epoch=local[0]+1;
 __threadfence_system();
 for(int i=0;i<4;i++) { volatile int *p=(volatile int*)table[i];p[16+rank*32]=epoch; }
 local[0]=epoch;
 __threadfence_system();
 int count=0;
 for(;count<10000000;count++) {
  bool done=true;
  for(int i=0;i<4;i++) if(local[16+i*32]<epoch) done=false;
  if(done) break;
  __threadfence_system();
 }
 __threadfence_system();
 if(count==10000000) error[0]=epoch;
}
extern "C" int launch_peer_ready(uint64_t *table,int rank,int *error,void *stream) {
 peer_ready<<<1,64,0,(mcStream_t)stream>>>(table,rank,error);
 return (int)mcGetLastError();
}
