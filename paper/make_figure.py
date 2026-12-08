import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
S="research/results"
d=[json.load(open(f"{S}/sensitivity_seed{s}.json")) for s in range(5)]
noise=[0,1,5,10]
def arr(f): return np.array([[f(x["studies"][i]) for x in d] for i in range(4)])
fld=arr(lambda s:s["baseline"]["tau_between_fields_mean"])
spl=arr(lambda s:s["matched_split_baseline"]["mean"])
boo=arr(lambda s:s["baseline"]["bootstrap_tau_mean"])
plt.rcParams.update({"font.family":"serif","font.size":9,"axes.spines.top":False,"axes.spines.right":False})
fig,ax=plt.subplots(1,2,figsize=(6.6,2.7))
a=ax[0]
for y,lab,ls,mk in [(boo,"Whole-pool bootstrap","--","s"),(spl,"Same field, split halves","-.","^"),(fld,"Between different fields","-","o")]:
    m=y.mean(1)
    a.plot(noise,m,ls,marker=mk,color="black",ms=4,lw=1.1,label=lab)
    a.fill_between(noise,y.min(1),y.max(1),color="black",alpha=0.12,lw=0)
a.set_xlabel("Execution error rate (%)")
a.set_ylabel("Kendall $\\tau_b$")
a.set_ylim(0,1.02)
a.set_xticks(noise)
a.legend(frameon=False,fontsize=7.5,loc="lower left")
a.set_title("(a) Agreement between rankings",fontsize=9)
b=ax[1]
sizes=[6,8,12,16]
for i,(nz,ls,mk) in enumerate([(0,"-","o"),(2,"--","s")]):
    y=np.array([[x["studies"][i*2]["field_size_sweep"][j]["tau_between_fields_mean"] for x in d] for j in range(4)])
    b.plot(sizes,y.mean(1),ls,marker=mk,color="black",ms=4,lw=1.1,label=f"{[0,5][i]}% noise")
    b.fill_between(sizes,y.min(1),y.max(1),color="black",alpha=0.12,lw=0)
b.set_xlabel("Field size (opponents of 20)")
b.set_ylabel("Kendall $\\tau_b$ between fields")
b.set_ylim(0,1.02)
b.set_xticks(sizes)
b.legend(frameon=False,fontsize=7.5,loc="lower right")
b.set_title("(b) Field size (overlap-confounded)",fontsize=9)
fig.tight_layout()
fig.savefig("paper/fig1.pdf")
print(fld.mean(1).round(3),spl.mean(1).round(3),boo.mean(1).round(3))
