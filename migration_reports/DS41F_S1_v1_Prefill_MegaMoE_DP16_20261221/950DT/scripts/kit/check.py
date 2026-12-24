import sys,os,json,re,time,hashlib
from pathlib import Path
out=Path(sys.argv[1]);sv=out/'service'
load=lambda p:json.loads(p.read_bytes())
launch=load(sv/'decode/launch.json')
info=load(sv/'decode.server_info.json')
cfg=info.get('server_args',info)
env=launch['env']
dp=int(os.environ['NATIVE_DP'])
cap=int(os.environ['RANK_CAP'])
rev=launch['runtime']['version']
assert os.environ['VARIANT']=='base'
assert rev=='0215776cc0ae03e258f342a5e5b6e17706de0bc9'
assert launch['mxmesh']['version']=='1.0.0+git6fc8e09torch2.10'
assert env['SGLANG_SIMULATE_ACC_LEN']=='3.25' and env['SGLANG_SIMULATE_ACC_METHOD']=='match-expected'
assert env['MX_ENABLE_DEEP_GEMM_OPS']==env['MACA_EXT_DIRECT_DISPATCH']==env['SGLANG_FP8_32_TO_128_BLOCK']=='1'
assert env['SGLANG_FP8_32_TO_128_SKIP']==','.join('mtp.%d.attn.wkv'%i for i in range(3))
assert env['SGLANG_DSV4_INDEX_CACHE_TYPE']=='int8'
assert not set(('SGLANG_KV_CACHE_NON_EXPANDABLE','PYTORCH_ALLOC_CONF','PYTORCH_CUDA_ALLOC_CONF')).intersection(env)
assert int(env['SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK'])==cap*4
expected=dict(model_path='/data/data_shared/DeepSeek-V4.1-Flash-1017',tp_size=dp,ep_size=dp,attn_dp_size=dp,context_length=131072,kv_cache_dtype='fp8_e4m3',disaggregation_mode='decode',speculative_algorithm='DSPARK',speculative_num_draft_tokens=4,speculative_dspark_block_size=3,disable_overlap_schedule=False,enable_hierarchical_cache=False,disable_radix_cache=True,mem_fraction_static=float(os.environ['D_MEM']),max_running_requests=dp*cap,cuda_graph_max_bs_decode=cap,tokenizer_worker_num=8,detokenizer_worker_num=1)
for k,v in expected.items():assert cfg.get(k)==v,(k,cfg.get(k),v)
text=(sv/'decode.log').read_text(errors='ignore')
rows={}
for rank,pid in set(re.findall(r' DP(\d+) TP\d+ EP\d+ PID(\d+)\]',text)):
    path=Path('/proc',pid,'maps')
    if not path.is_file():continue
    libs={ln.split(maxsplit=5)[-1] for ln in path.read_text().splitlines() if any(k in ln for k in ['mxmesh_cpp.','deep_ep_cpp.','c600u_megamoe_persistent.so'])}
    if not libs:continue
    assert launch['mxmesh']['extension'] in libs and not any('deep_ep_cpp.' in x for x in libs)
    ep16=sorted(Path(x).parent.name for x in libs if x.endswith('c600u_megamoe_persistent.so'))
    assert not ep16,(rank,pid,ep16)
    rows[int(rank)]=dict(pid=int(pid),ep16=ep16,mxmesh=True)
assert sorted(rows)==list(range(dp)),rows
states=info.get('internal_states',[])
def simple(x):return {k:v for k,v in x.items() if 'token' in k or 'running' in k if isinstance(v,(int,float,str))}
mx=Path(launch['mxmesh']['extension'])
proof=dict(variant=os.environ['VARIANT'],rev=rev,ranks=rows,server={k:cfg.get(k) for k in list(expected)+['moe_runner_backend','moe_a2a_backend','enable_decoder_swa_bounded_replay']},env={k:env.get(k) for k in ['SGLANG_SIMULATE_ACC_LEN','SGLANG_SIMULATE_ACC_METHOD','MX_ENABLE_DEEP_GEMM_OPS','MACA_EXT_DIRECT_DISPATCH','SGLANG_FP8_32_TO_128_BLOCK','SGLANG_FP8_32_TO_128_SKIP','SGLANG_RAGGED_VERIFY_MODE','SGLANG_DSV4_INDEX_CACHE_TYPE','SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK','MACA_VISIBLE_DEVICES']},mxmesh=launch['mxmesh'],extension_sha256=hashlib.sha256(mx.read_bytes()).hexdigest(),capacity=[simple(x) for x in states],max_tokens=sorted(set(map(int,re.findall(r'max_total_num_tokens=(\d+),',text)))),timestamp=time.strftime('%F %T'))
(out/'checked.json').write_text(json.dumps(proof,indent=2)+'\n')
(sv/'decode.environment.json').write_text(json.dumps(env,indent=2))
print('verified',rev[:10],len(rows),'MXMesh ranks','EP16',False,'capacity',proof['max_tokens'],flush=True)
