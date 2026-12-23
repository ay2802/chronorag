import sys, time
import numpy as np
from pathlib import Path
from chronorag import warehouse as w, days as D, retrieve as R, models as M, vectors as V
c=w.connect(); w.load_raw(c,Path('data/germany.csv.gz')); d=D.from_table(w.query(c,"select * from mart.hours"))
a,e=d.index('2025-05-01'),len(d.dates); fit=d.index('2025-07-01'); act=d.price[a:e]
v=R.make_vectors(d,fit); ix=V.open_index(v.shape[1]); R.fill_index(ix,d,v)
s=a-90
def full(f): o=np.array(d.price); o[s:e]=f; return o
sim=full(R.similar_day_regression(ix,d,v,s,e)); rec=full(R.similar_day_regression(ix,d,v,s,e,recent_only=True)); rg=full(M.regression(d,s,e))
off=np.repeat((d.kind>0).astype(float)[:,None],24,1)
known={'residual':d.residual,'load':d.load,'solar':d.solar,'wind':d.wind,'day_off':off}
which=sys.argv[1]
covs={'known_sim':{**known,'similar':sim},'short_sim':{'residual':d.residual,'day_off':off,'similar':sim},'known_rec':{**known,'recent':rec},'known_reg':{**known,'regression':rg}}
o=M.chronos(d,a,e,covs[which]); f=lambda q:np.abs(q[61:245]-act[61:245]).mean().round(3)
print('dev',which,f(o[...,1]),'sim alone',f(sim[a:e]),'recent alone',f(rec[a:e]))
Path('experiments').mkdir(exist_ok=True); np.savez_compressed(f'experiments/{which}.npz',f=o.astype('float32'),sim=sim[a:e],rec=rec[a:e])
