import sys, time
import numpy as np
from pathlib import Path
from chronorag import warehouse as w, days as D, retrieve as R, models as M, vectors as V
c=w.connect(); w.load_raw(c,Path('data/germany.csv.gz')); d=D.from_table(w.query(c,"select * from mart.hours"))
a,e=d.index('2025-05-01'),len(d.dates); fit=d.index('2025-07-01'); act=d.price[a:e]
v=R.make_vectors(d,fit); ix=V.open_index(v.shape[1]); R.fill_index(ix,d,v)
s=a-90; an=np.full_like(d.price,np.nan); an[s:e]=R.analog_forecast(ix,d,v,s,e,12).forecast; an[:s]=d.price[:s]
rg=np.array(d.price); rg[s:e]=M.regression(d,s,e)
known={'residual':d.residual,'load':d.load,'solar':d.solar,'wind':d.wind}
off=np.repeat((d.kind>0).astype(float)[:,None],24,1)
runs={
 'toto22':lambda:M.toto(d,a,e,'Datadog/Toto-2.0-22m'),
 'toto313':lambda:M.toto(d,a,e),
 'chronos':lambda:M.chronos(d,a,e),
 'chronos_known':lambda:M.chronos(d,a,e,{**known,'day_off':off}),
 'chronos_rag':lambda:M.chronos(d,a,e,{**known,'day_off':off,'analogs':an}),
 'chronos_rag_reg':lambda:M.chronos(d,a,e,{'residual':d.residual,'day_off':off,'analogs':an,'regression':rg}),
}
out={'analogs':an[a:e],'regression':rg[a:e]}
for n,f in runs.items():
    t=time.time()
    try: out[n]=f(); print(n,out[n].shape,'dev',np.abs(out[n][61:245,:,1]-act[61:245]).mean().round(2),round(time.time()-t),'s',flush=True)
    except Exception as x: print('FAILED',n,repr(x)[:500],flush=True)
Path('experiments').mkdir(exist_ok=True); np.savez_compressed('experiments/raw.npz',**{k:x.astype('float32') for k,x in out.items()})
