"""
Numbers behind the four figures in the "Vector Clouds" article (figures/).

1. Angles and cosine scores between word pairs (doctor/nurse/tuba/kumquat,
   man/woman, king/queen) and how parallel the "gender" and "royalty" steps are.
2. How close to 90 degrees random pairs of arrows land in 3, 100, 1,000 and
   12,288 dimensions (simulated, 1,000 pairs each, fixed seed).
3. Each coupon word's position on the flat plane set by the transaction and
   community reference directions, plus each coupon cloud's center
   (plain average and rarity-weighted average).

Run:  pip install gensim numpy && python3 scripts/figure_numbers.py
"""
import gensim.downloader as api, numpy as np, re, math
m=api.load('glove-wiki-gigaword-100')
u=lambda w:m[w]/np.linalg.norm(m[w])
ang=lambda a,b:math.degrees(math.acos(float(u(a)@u(b))))
for a,b in [("doctor","nurse"),("doctor","kumquat"),("doctor","tuba"),("man","woman"),("king","queen")]:
    print(a,b,round(float(u(a)@u(b)),3),round(ang(a,b),1),"deg")
# gender direction consistency
g1=u("woman")-u("man"); g2=u("queen")-u("king"); print("gender dirs cos",round(float(g1@g2/np.linalg.norm(g1)/np.linalg.norm(g2)),3))
r1=u("king")-u("man"); r2=u("queen")-u("woman"); print("royal dirs cos",round(float(r1@r2/np.linalg.norm(r1)/np.linalg.norm(r2)),3))
# random angles in 100 and 1000 dims
rng=np.random.default_rng(0)
for d in (3,100,1000,12288):
    X=rng.standard_normal((2000,d)); X/=np.linalg.norm(X,axis=1,keepdims=True)
    c=np.sum(X[:1000]*X[1000:],axis=1); a=np.degrees(np.arccos(c))
    print(d,"dims: median |angle-90|",round(float(np.median(abs(a-90))),2),"95%",round(float(np.percentile(abs(a-90),95)),2))
# 2D projection on community/transaction plane
stop=set("a an the and or of to for in on your you get gets their its is it any our with at by".split())
def ws(t): return [w for w in re.findall(r"[a-z]+",t.lower()) if w not in stop and w in m]
def cen(ws_,wt=None):
    wt=np.ones(len(ws_)) if wt is None else wt; wt=wt/wt.sum()
    v=sum(a*u(w) for a,w in zip(wt,ws_)); return v/np.linalg.norm(v)
C=cen(ws("community neighbors together belong gratitude volunteer friends honor"))
T=cen(ws("discount price purchase sale deal cost payment customer"))
e1=T; e2=C-(C@T)*T; e2/=np.linalg.norm(e2)
P=lambda v:(round(float(v@e1),3),round(float(v@e2),3))
print("T",P(T),"C",P(C))
A="Back to school special. Bring in your device and get 10 percent off any repair."
B="Nominate a teacher who needs a phone repair. You get 10 percent off and the teacher gets their phone repaired free."
for name,t in [("A",A),("B",B)]:
    w=ws(t); print(name, "center",P(cen(w)), "wcenter",P(cen(w,np.array([np.log(m.key_to_index[x]+2) for x in w]))))
    for x in dict.fromkeys(w): print("   ",x,P(u(x)))
print("---means")
for name,t in [("A",A),("B",B)]:
    w=ws(t); M=np.mean([u(x) for x in w],axis=0); print(name,"mean",P(M))
    wt=np.array([np.log(m.key_to_index[x]+2) for x in w]); wt/=wt.sum()
    M2=sum(a*u(x) for a,x in zip(wt,w)); print(name,"wmean",P(M2))
