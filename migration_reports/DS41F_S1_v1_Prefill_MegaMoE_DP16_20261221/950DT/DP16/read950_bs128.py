"""Digitize the labelled red BS 128 square from the unmodified reference plot."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
def extract(source):
    a=np.array(Image.open(source),dtype=float)
    assert a.shape==(619,1020,3)
    def center(profile,i):
        weights=np.maximum(0,profile-np.median(profile[[0,1,-2,-1]]))
        return float(np.average(np.arange(i-4,i+5),weights=weights))
    x=[center(255-a[206:224,i-4:i+5,0].mean(axis=0),i) for i in (111,228,344,461,577,694,811,928)]
    y=[center(255-a[i-4:i+5,114:131,0].mean(axis=1),i) for i in (539,471,403,336,268,201,133)]
    def calibrated(centers,step,coord):
        ticks=np.arange(len(centers))*step
        slope,bias=np.polyfit(ticks,centers,1)
        residual=max(abs(slope*ticks+bias-centers))
        assert residual<0.6
        return dict(ticks=ticks.tolist(),centers_px=centers,slope_px_per_unit=slope,intercept_px=bias,
                    max_residual_px=residual,one_pixel_in_units=abs(1/slope),value=(coord-bias)/slope)
    red=a[:,:,0]-a[:,:,1]
    def marker(x,y):
        xx=np.average(np.arange(x-5,x+5),weights=np.maximum(0,red[y-2:y+2,x-5:x+5].mean(axis=0)))
        yy=np.average(np.arange(y-5,y+5),weights=np.maximum(0,red[y-5:y+5,x-2:x+2].mean(axis=1)))
        return xx,yy
    xx,yy=marker(278,415)
    sx=calibrated(x,50,xx)
    ty=calibrated(y,5000,yy)
    x8,y8=marker(886,502)
    assert abs(calibrated(x,50,x8)['value']-332)<0.6 and abs(calibrated(y,5000,y8)['value']-2654)<75
    return dict(sha256=hashlib.sha256(source.read_bytes()).hexdigest(),image_size=[1020,619],
        origin='Top left, zero-based pixel centres. Independent least-squares fits to labelled grid lines.',
        series='Huawei Ascend 950DT EP64/DP64',bs=128,marker_x_px=xx,marker_y_px=yy,
        speed_axis=sx,throughput_axis=ty,estimated_speed_tok_s_user=round(sx['value'],1),
        estimated_throughput_tok_s_device=round(ty['value'],-1))
if __name__=='__main__':
    p=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('source-950DT.png')
    print(json.dumps(extract(p),indent=2))
