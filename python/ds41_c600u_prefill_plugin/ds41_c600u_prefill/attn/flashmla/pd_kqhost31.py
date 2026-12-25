"""P11. Deterministic per-forward row scheduling for short CP8 chunks.
Every checked row is in one list. Its query and index offsets, visibility
and its output slot stay fixed. No pointer or row state is retained by C++.
"""

from functools import lru_cache
from pathlib import Path
import ctypes as ct, tempfile, subprocess

CPP = r"""
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cstdlib>
extern "C" int32_t schedule(const char *data, int32_t n, int32_t bias, int32_t levels,
                            int32_t strategy, char *out) noexcept {
    constexpr int K=160,G=28;
    if(!data||!out||n<G||n>K||bias<0||bias>1024||(levels!=6&&levels!=9)||
       strategy<0||strategy>3) return -1;
    struct Row {int j[K], size=0, time=0;} groups[G];
    int32_t widths[K],src[K],sorted[K],natural[G]={},sums[G],index[G],v[K+4]={};
    std::memcpy(src,data,n*4);
    int total=0;
    for(int j=0;j<n;j++){
        const auto a=src[j];
        if(a<1||a>640)return -2;
        const int rounded=levels==9?std::max(128,((a+63)/64)*64):
          (a<=128?128:a<=256?256:a<=320?320:a<=448?448:a<=512?512:640);
        total+=rounded;
        widths[j]=rounded+bias;
        natural[j%G]+=widths[j];
        sorted[j]=j;
        if(j<G){
            auto& r=groups[j];
            r.j[r.size++]=j;
            r.time=widths[j];
        }
    }
    std::sort(sorted+G,sorted+n,[&](int a,int b){return widths[a]==widths[b]?a<b:widths[a]>widths[b];});
    for(int j=G;j<n;j++){
        int target=0;
        for(int i=1;i<G;i++)if(groups[i].time<groups[target].time)target=i;
        auto& to=groups[target];int item=sorted[j];
        to.j[to.size++]=item;
        to.time+=widths[item];
    }
    for(int it=0;it<(strategy>=1?64:0);it++){
        for(int j=0;j<G;j++){index[j]=j;sums[j]=groups[j].time;}
        std::sort(index,index+G,[&](int a,int b){return sums[a]==sums[b]?a<b:sums[a]<sums[b];});
        bool found=false;
        for(int start=G-1;start>0&&!found;){
            int i=start--;
            const auto value=sums[index[i]];
            while(start>=0&&sums[index[start]]==value)--start;
            for(int k=start+1;k<=i&&!found;k++){
                auto& a=groups[index[k]];
                for(int z=0;z<=start&&!found;z++){
                    auto& b=groups[index[z]];
                    int delta=a.time-b.time;
                    if(delta<=32)break;
                    int best=delta,ix=0,iy=0,move=0;
                    for(int l=1;l<a.size;l++)for(int r=1;r<=b.size;r++){
                        int shift=widths[a.j[l]]-((r<b.size)?widths[b.j[r]]:0);
                        if(shift<=0||shift>=delta)continue;
                        int residual=std::abs(2*shift-delta);
                        if(residual<best){best=residual;ix=l;iy=r;move=shift;}
                    }
                    if(!ix)continue;
                    int take=a.j[ix];
                    for(int l=ix+1;l<a.size;l++)a.j[l-1]=a.j[l];
                    --a.size;
                    if(iy<b.size){
                        a.j[a.size++]=b.j[iy];
                        for(int r=iy+1;r<b.size;r++)b.j[r-1]=b.j[r];
                        --b.size;
                    }
                    b.j[b.size++]=take;
                    a.time-=move;b.time+=move;
                    found=true;
                }
            }
        }
        if(!found)break;
    }
    int maxw=0,seen=0;
    for(int g=0;g<G;g++){
        auto& r=groups[g];
        if(r.size<1||r.j[0]!=g)return -3;
        if(strategy==2)std::sort(r.j+1,r.j+r.size);
        if(strategy==3)std::reverse(r.j+1,r.j+r.size);
        maxw=std::max(maxw,r.time);
        for(int t=0;t<r.size;t++){
            const int j=r.j[t],next=(t==r.size-1?n:r.j[t+1]);
            if(j<0||j>=n||next==j||next<0||next>n||v[j])return -4;
            v[j]=src[j]|(next<<10);
            ++seen;
        }
    }
    if(seen!=n)return -5;
    v[n]=*std::max_element(natural,natural+G);
    v[n+1]=maxw;
    v[n+2]=total;
    std::memcpy(out,v,4*(n+3));
    return 0;
}
"""


@lru_cache(None)
def compiled():
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "pick.cpp"
        out = src.with_suffix(".so")
        src.write_text(CPP)
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                "-Werror",
                "-Wall",
                str(src),
                "-o",
                str(out),
            ],
            check=True,
        )
        op = ct.CDLL(str(out)).schedule
        op.argtypes = [ct.c_char_p, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_char_p]
        op.restype = ct.c_int
        return op


def pack(signature, bias=96, levels=6, mode=1):
    if (
        type(signature) is not bytes
        or len(signature) % 4
        or not 28 <= len(signature) // 4 <= 160
    ):
        raise ValueError("unexpected signature")
    n = len(signature) // 4
    dest = bytearray(4 * (n + 3))
    rc = compiled()(
        signature, n, bias, levels, mode, (ct.c_char * len(dest)).from_buffer(dest)
    )
    if rc:
        raise ValueError("invalid work chain " + str(rc))
    a = memoryview(dest).cast("i")
    return a[:n], a[n], a[n + 1], a[n + 2]


if __name__ == "__main__":
    import random, struct, statistics, time
    from .pd_kqueue31 import order, width

    rng = random.Random(72551)
    ticks = []
    seen = 0
    for n in range(28, 161):
        for lengths in [
            [rng.randint(1, 640) for i in range(n)],
            [min(640, 4 * i + min(8 * i + 1, 128)) for i in range(n)],
            [max(1, 640 - (i * 17) % 641) for i in range(n)],
        ]:
            signature = struct.pack("<%di" % n, *lengths)
            for lev in [6, 9]:
                for bias, tag in (
                    (48, "opt"),
                    (120, "lpt"),
                    (160, "opts"),
                    (256, "opt"),
                ):
                    seq, old, new = order(lengths, bias, lev, tag)
                    t0 = time.perf_counter_ns()
                    ch, b, a, total = pack(
                        signature, bias, lev, {"lpt": 0, "opt": 1, "opts": 2}[tag]
                    )
                    t1 = time.perf_counter_ns()
                    if n >= 112:
                        ticks.append((t1 - t0) / 1000)
                    assert (b, a) == (old, new) and total == sum(
                        width(i, lev) for i in lengths
                    )
                    assert list(ch) == seq, (n, bias, lev, tag, ch.tolist(), seq)
                    seen += 1
    print("CPU compared", seen, "median us n>=112", round(statistics.median(ticks), 2))
