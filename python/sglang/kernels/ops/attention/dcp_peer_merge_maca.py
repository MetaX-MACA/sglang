"""Experimental MACA C600 peer merge; disabled unless explicitly requested."""
import os,ctypes,json
import logging
logger = logging.getLogger(__name__)

# Bound raw IPC allocations, which are outside the torch caching allocator.
_MAX_ROWS = 64
_MAX_WORKSPACES_PER_GROUP = 8
_MAX_BYTES_PER_GROUP = 64 * 1024 * 1024

class _PeerWorkspaceUnavailable(RuntimeError):
 pass

import torch,torch.distributed as dist
import triton,triton.language as tl
from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
class MacaHandle(ctypes.Structure):
 _fields_=[('data',ctypes.c_uint64*10)]
class MacaRT(CudaRTLibrary):
 def cudaIpcGetMemHandle(self,ptr):
  handle=MacaHandle();self.CUDART_CHECK(self.funcs['cudaIpcGetMemHandle'](ctypes.byref(handle),ptr));return handle
 def __init__(self):
  self.lib=ctypes.CDLL('/opt/maca/lib/libmcruntime.so');self.funcs={}
  for spec in self.exported_functions:
   f=getattr(self.lib,spec.name.replace('cuda','mc',1));f.restype=spec.restype;f.argtypes=spec.argtypes
   if spec.name=='cudaIpcGetMemHandle':f.argtypes=[ctypes.POINTER(MacaHandle),ctypes.c_void_p]
   if spec.name=='cudaIpcOpenMemHandle':f.argtypes=[ctypes.POINTER(ctypes.c_void_p),MacaHandle,ctypes.c_uint]
   self.funcs[spec.name]=f


@triton.jit
def _pack(P,O,L,R:tl.constexpr,S:tl.constexpr,T:tl.constexpr,N:tl.constexpr,K:tl.constexpr):
 base=tl.load(P+R); ep=tl.load(base.to(tl.pointer_type(tl.int32)),volatile=True)
 addr=base+1024+((ep+1)%2)*S
 i=tl.program_id(0)*K+tl.arange(0,K)
 tl.store(addr.to(tl.pointer_type(tl.bfloat16))+i,tl.load(O+i,i<T,0),i<T)
 tl.store((addr+T*2).to(tl.pointer_type(tl.float32))+i,tl.load(L+i,i<N,0),i<N)
@triton.jit
def _merge(P,SINK,OUT,R:tl.constexpr,S:tl.constexpr,T:tl.constexpr,B:tl.constexpr,H:tl.constexpr,D:tl.constexpr):
 b=tl.program_id(0);h=tl.program_id(1);d=tl.arange(0,D)
 local=tl.load(P+R);ep=tl.load(local.to(tl.pointer_type(tl.int32)),volatile=True);slot=ep%2
 sink=tl.load(SINK+h).to(tl.float32);bad=(sink!=sink)|(sink==float('inf'))
 m=tl.where(bad,-float('inf'),sink)
 for i in tl.static_range(4):
  base=tl.load(P+i)+1024+slot*S
  l=tl.load((base+T*2).to(tl.pointer_type(tl.float32))+b*H+R*(H//4)+h)
  l=tl.where((l==l)&(tl.abs(l)!=float('inf')),l,-float('inf'));m=tl.maximum(m,l)
 m=tl.where(m==-float('inf'),0.,m);denom=tl.where(bad,0.,tl.exp(sink-m));acc=tl.zeros((D,),tl.float32)
 for i in tl.static_range(4):
  base=tl.load(P+i)+1024+slot*S
  l=tl.load((base+T*2).to(tl.pointer_type(tl.float32))+b*H+R*(H//4)+h)
  l=tl.where((l==l)&(tl.abs(l)!=float('inf')),l,-float('inf'));w=tl.exp(l-m);denom+=w
  v=tl.load(base.to(tl.pointer_type(tl.bfloat16))+(b*H+R*(H//4)+h)*D+d).to(tl.float32)
  v=tl.where((v==v)&(tl.abs(v)!=float('inf')),v,0.);acc+=v*w
 result=tl.where(bad,0.,acc/tl.where(denom>0.,denom,1.));tl.store(OUT+(b*(H//4)+h)*D+d,result)
class PeerMerge:
 def __init__(self,out,lse,sink,group):
  native_path=_native_library_path()
  self.group=group;self.rank=group.rank_in_group;self.lib=MacaRT();self.b,self.h,self.d=out.shape
  assert self.h==64 and self.d==512 and out.is_contiguous() and lse.is_contiguous()
  assert out.dtype==torch.bfloat16 and lse.dtype==torch.float32 and group.world_size==4
  self.t=out.numel();self.n=lse.numel();self.stride=((self.t*2+self.n*4+255)//256)*256
  self.allocation_bytes=1024+2*self.stride
  self.ptr=None;self.table=None;self.error=None;self.result=None
  failure=None
  try:
   # Allocate everything before exchanging handles. All ranks must agree to
   # proceed, including when only one rank runs out of memory.
   self.table=torch.empty(4,device=out.device,dtype=torch.int64)
   self.error=torch.zeros(1,device=out.device,dtype=torch.int32)
   self.result=torch.empty((self.b,16,512),device=out.device,dtype=out.dtype)
   self.ptr=self.lib.cudaMalloc(self.allocation_bytes)
   self.lib.cudaMemset(self.ptr,0,self.allocation_bytes)
  except RuntimeError as exc:
   failure=str(exc)
  failures=[None]*group.world_size
  dist.all_gather_object(failures,failure,group=group.cpu_group)
  if any(item is not None for item in failures):
   if self.ptr is not None:
    self.lib.cudaFree(self.ptr);self.ptr=None
   self.table=None;self.error=None;self.result=None
   raise _PeerWorkspaceUnavailable(str(failures))
  torch.cuda.synchronize();dist.barrier(group=group.cpu_group)
  handle=self.lib.cudaIpcGetMemHandle(self.ptr);handles=[None]*4;dist.all_gather_object(handles,handle,group=group.cpu_group)
  self.ptrs=[self.ptr.value if i==self.rank else self.lib.cudaIpcOpenMemHandle(v).value for i,v in enumerate(handles)]
  self.table.copy_(torch.tensor(self.ptrs,dtype=torch.int64))
  self.args=(self.rank,self.stride,self.t,self.n,1024)
  _pack.warmup(self.table,out,lse,*self.args,grid=(triton.cdiv(self.t,1024),))
  from pathlib import Path
  self.native=ctypes.CDLL(str(native_path))
  self.notify=self.native.launch_peer_ready;self.notify.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p];self.notify.restype=ctypes.c_int
  _merge.warmup(self.table,sink,self.result,self.rank,self.stride,self.t,self.b,self.h,self.d,grid=(self.b,16))
  torch.cuda.synchronize();dist.barrier(group=group.cpu_group)
 def __call__(self,out,lse,sink):
  _pack[(triton.cdiv(self.t,1024),)](self.table,out,lse,*self.args)
  self.lib.CUDART_CHECK(self.notify(self.table.data_ptr(),self.rank,self.error.data_ptr(),torch.cuda.current_stream().cuda_stream))
  _merge[(self.b,16)](self.table,sink,self.result,self.rank,self.stride,self.t,self.b,self.h,self.d)
  return self.result
 def close(self):
  torch.cuda.synchronize();dist.barrier(group=self.group.cpu_group)
  self.lib.lib.mcIpcCloseMemHandle.argtypes=[ctypes.c_void_p]
  for i,p in enumerate(self.ptrs):
   if i!=self.rank:self.lib.CUDART_CHECK(self.lib.lib.mcIpcCloseMemHandle(ctypes.c_void_p(p)))
  self.lib.cudaFree(self.ptr)

def _native_library_path():
 """Compile the validated C600 barrier once, before any graph capture."""
 from pathlib import Path
 import hashlib, subprocess, tempfile, fcntl
 source = Path(__file__).resolve().parents[2] / 'jit/csrc/deepseek_v4/dcp_peer_sync_maca.cu'
 compiler = Path('/opt/maca/mxgpu_llvm/bin/mxcc')
 if not compiler.is_file():
  raise RuntimeError('DCP peer merge requires the MACA mxcc compiler')
 digest = hashlib.sha256(source.read_bytes() + str(compiler.resolve()).encode()).hexdigest()[:20]
 cache = Path(os.getenv('XDG_CACHE_HOME', str(Path.home()/'.cache'))) / 'sglang/dcp_peer_merge' / digest
 cache.mkdir(parents=True, exist_ok=True)
 target = cache/'peer_sync.so'
 with (cache/'build.lock').open('w') as lock:
  fcntl.flock(lock, fcntl.LOCK_EX)
  if not target.exists():
   tmp = cache/f'peer_sync.{os.getpid()}.so'
   try:
    subprocess.run([str(compiler),'-x','maca','--offload-arch=xcore1610','-O3','-fPIC','-shared',str(source),'-I/opt/maca/include','-L/opt/maca/lib','-lmcruntime','-o',str(tmp)],check=True,capture_output=True)
    os.replace(tmp,target)
   finally:
    if tmp.exists():tmp.unlink()
 return target

_WORKSPACES = {}
_DISABLED_GROUPS = set()
def try_peer_merge(out, lse, group, sink, output_dtype):
 """Opt-in C600 four-rank BF16 decode path; return None for unsupported shapes."""
 if (group.world_size != 4 or out.dtype != torch.bfloat16 or output_dtype != torch.bfloat16
     or out.ndim != 3 or not 0 < out.shape[0] <= _MAX_ROWS or tuple(out.shape[1:]) != (64,512)
     or lse.dtype != torch.float32 or tuple(lse.shape) != tuple(out.shape[:2])
     or sink is None or sink.numel() != 16 or 'C600' not in torch.cuda.get_device_name(out.device)):
  return None
 if not out.is_contiguous() or not lse.is_contiguous():
  return None
 group_key=(id(group),out.device.index)
 if group_key in _DISABLED_GROUPS:
  return None
 key=(id(group),tuple(out.shape),out.device.index)
 capturing=torch.cuda.is_current_stream_capturing()
 if key not in _WORKSPACES:
  # Never allocate or run CPU collectives inside graph capture. Existing
  # workspaces remain alive so previously captured pointers stay valid.
  if capturing:
   return None
  owned=[v for k,v in _WORKSPACES.items() if (k[0],k[2])==group_key]
  needed=1024+2*((out.numel()*2+lse.numel()*4+255)//256)*256
  eligible=(len(owned)<_MAX_WORKSPACES_PER_GROUP and
            sum(v.allocation_bytes for v in owned)+needed<=_MAX_BYTES_PER_GROUP)
  decisions=[None]*group.world_size
  dist.all_gather_object(decisions,eligible,group=group.cpu_group)
  if not all(decisions):
   _DISABLED_GROUPS.add(group_key)
   return None
  try:
   _WORKSPACES[key]=PeerMerge(out,lse,sink,group)
  except _PeerWorkspaceUnavailable as exc:
   _DISABLED_GROUPS.add(group_key)
   logger.warning('DCP peer workspace unavailable; using standard merge: %s',exc)
   return None
 out=out.contiguous();lse=lse.contiguous()
 workspace=_WORKSPACES[key]
 result=workspace(out,lse,sink)
 if not capturing and workspace.error.item():raise RuntimeError('DCP peer synchronization timed out')
 return result
