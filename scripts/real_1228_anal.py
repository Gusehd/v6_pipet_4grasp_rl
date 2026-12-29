"""12-28 실기 재파지: 녹화 모션 재생 5 회·정책 회의 발열을 관절마다 sim 과 비교 (같은 식: 관절 합 mean I^2, 정책 5 s)."""
import glob, json, numpy as np, pandas as pd
B=json.load(open('deploy/bundles/RGSd/bundle.json')); D=np.array(B['deg_per_rad']); J=B['joints']; print(J[:4])
z=np.load('deploy/replay/rg_sim_1228.npz',allow_pickle=True); print({k:(z[k].shape if z[k].shape else z[k].item()) for k in z.files})
def L(f):
    x=pd.read_csv(f); x=x[x.phase=='재파지'].head(100); g=lambda c:x[[f'{c}_{i}' for i in range(20)]].to_numpy(float); return g('q_deg'),g('goal_deg'),g('cur_ma')/1e3,x
nm=[f+j for f in ('엄','검','중','약','새') for j in '1234']
def show(t,fs):
    R=[]
    for f in fs:
        q,g,c,x=L(f); i2=(c**2).mean(0); R.append(i2); fl=(np.sign(np.diff(g,axis=0))!=0)
        print(t,f[-30:],'heat %.3f 전류합 %.0f mA |목표-관절| %.1f 도'%(i2.sum(),abs(c).sum(1).mean()*1e3,abs(g-q).mean()),'손가락',np.round(i2.reshape(5,4).sum(1),3),'포화 J',[nm[j] for j in np.where((abs(c)>.28).mean(0)>.3)[0]])
    return np.array(R)
P='deploy/logs/push_tip_2026122'
rep=show('재생',sorted(glob.glob(P+'8_162224/regrasp_*.csv')))
pol=show('정책',sorted(glob.glob(P+'8_162520/regrasp_*.csv')))
rest=show('이어서',[f for f in sorted(glob.glob(P+'8_*/regrasp_0*.csv')) if '162224' not in f and '162520' not in f])
old=show('12-23',sorted(glob.glob(P+'3_155236/regrasp_*.csv')))
s=np.load('logs/rg/rb_RGSd_base_traj.npz'); m=(s['fail']<.5); ti=s['tau'][1:101][:,m]/1.125; print('sim tau per joint heat', (ti**2).mean((0,1)).sum())
sj=(ti**2).mean((0,1))
print('관절별: 이름 sim / 재생 / 정책')
for j in np.argsort(-rep.mean(0))[:12]: print(nm[j],'%.4f %.4f %.4f'%(sj[j],rep.mean(0)[j],np.r_[pol,rest].mean(0)[j]))
print('전류·위치오차 기울기 (mA/도):',end=' ')
q,g,c,x=L(P+'8_162224/regrasp_01.csv'); kp=np.array(B['kp_ma_per_rad'])/D
for j in range(20): print(nm[j],round(float(np.polyfit((g-q)[:,j],c[:,j]*1e3,1)[0]),1),round(float(kp[j]),1),end=' | ')
print()
