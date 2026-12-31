import pandas as pd, numpy as np, json
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family':'serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False})
df = pd.read_csv('data.csv')
W = df[df.winner==1]; L = df[df.winner==0]
res = {}

pvals = {}
for k in ['n_img','story_len','n_head','live_links']:
    u,p = stats.mannwhitneyu(W[k],L[k],alternative='two-sided'); pvals[k]=p
for k in ['repo','video','quant','dataset','model','limits']:
    t=[[int(W[k].sum()),int(len(W)-W[k].sum())],[int(L[k].sum()),int(len(L)-L[k].sum())]]
    orr,p = stats.fisher_exact(t); pvals[k]=p
order = sorted(pvals, key=lambda k: pvals[k])
m=len(order); adj={}; prev=0
for i,k in enumerate(order):
    val=min(1.0,(m-i)*pvals[k]); prev=max(prev,val); adj[k]=prev
res['pvals']={k:float(v) for k,v in pvals.items()}; res['holm']={k:float(v) for k,v in adj.items()}

desc={}
for k in ['n_img','story_len','n_head','live_links']:
    desc[k]=dict(med_w=float(W[k].median()), med_l=float(L[k].median()),
                 iqr_w=[float(W[k].quantile(.25)),float(W[k].quantile(.75))],
                 iqr_l=[float(L[k].quantile(.25)),float(L[k].quantile(.75))])
for k in ['repo','video','quant','dataset','model','limits']:
    desc[k]=dict(prop_w=float(W[k].mean()), prop_l=float(L[k].mean()),
                 n_w=int(W[k].sum()), n_l=int(L[k].sum()))
res['desc']=desc

def score(r):
    return int(r.n_img>=6)+int(r.story_len>=8000)+int(r.n_head>=10)+int(r.model==1)+int(r.repo==1)
df['evidence']=df.apply(score,axis=1)
res['evidence_win']=float(df[df.winner==1].evidence.mean())
res['evidence_lose']=float(df[df.winner==0].evidence.mean())
u,p=stats.mannwhitneyu(df[df.winner==1].evidence, df[df.winner==0].evidence, alternative='two-sided')
res['evidence_p']=float(p)
def auc(x,y):
    r=stats.rankdata(np.concatenate([x,y]))
    n1,n0=len(x),len(y)
    return (r[:n1].sum()-n1*(n1+1)/2)/(n1*n0)
res['auc']=float(auc(df[df.winner==1].evidence.values, df[df.winner==0].evidence.values))

X=[]
for _,r in df.iterrows():
    X.append([1.0, (r.n_img-df.n_img.mean())/df.n_img.std(), (r.story_len-df.story_len.mean())/df.story_len.std(),
              (r.n_head-df.n_head.mean())/df.n_head.std(), float(r.model), float(r.repo), float(r.event=='mlbc4')])
X=np.array(X); y=df.winner.values.astype(float)
beta=np.zeros(X.shape[1])
for _ in range(200):
    p=1/(1+np.exp(-X@beta)); Wd=p*(1-p)
    H=X.T@(X*Wd[:,None])+1e-6*np.eye(X.shape[1])
    g=X.T@(y-p)
    step=np.linalg.solve(H,g); beta=beta+step
    if np.max(np.abs(step))<1e-8: break
p=1/(1+np.exp(-X@beta)); Wd=p*(1-p)
cov=np.linalg.inv(X.T@(X*Wd[:,None])+1e-6*np.eye(X.shape[1]))
se=np.sqrt(np.diag(cov))
names=['intercept','images','story length','headings','model named','repo linked','event (MLBC4)']
res['logit']=[dict(name=n,beta=float(b),se=float(s),or_=float(np.exp(b)),
                   lo=float(np.exp(b-1.96*s)),hi=float(np.exp(b+1.96*s))) for n,b,s in zip(names,beta,se)]
res['logit_auc']=float(auc(p[y==1],p[y==0]))
json.dump(res, open('results.json','w'), indent=1)

fig,axes=plt.subplots(1,3,figsize=(7.2,2.3))
labels=[('n_img','Gallery images'),('story_len','Story length (chars)'),('n_head','Sections')]
for ax,(k,lab) in zip(axes,labels):
    vals=[W[k].values,L[k].values]
    bp=ax.boxplot(vals,widths=.55,patch_artist=True,showfliers=False)
    for patch,c in zip(bp['boxes'],['#a8330d','#b9b3a4']): patch.set_facecolor(c); patch.set_alpha(.85)
    for med in bp['medians']: med.set_color('black')
    ax.set_xticks([1,2]); ax.set_xticklabels(['Winners','Others'])
    ax.set_title(lab,fontsize=9)
    if k=='story_len': ax.set_yscale('log')
plt.tight_layout(); plt.savefig('figs/fig1_counts.png',dpi=220)

props=[('model','Names a model'),('repo','Links a repository'),('quant','Quantitative claim'),('video','Demo video link')]
fig,ax=plt.subplots(figsize=(4.2,2.4))
xs=np.arange(len(props)); w=.36
wv=[W[k].mean()*100 for k,_ in props]; lv=[L[k].mean()*100 for k,_ in props]
ax.bar(xs-w/2,wv,w,label='Winners',color='#a8330d')
ax.bar(xs+w/2,lv,w,label='Others',color='#b9b3a4')
ax.set_xticks(xs); ax.set_xticklabels([lab for _,lab in props],fontsize=7.5,rotation=12)
ax.set_ylabel('% of entries'); ax.legend(frameon=False,fontsize=7)
plt.tight_layout(); plt.savefig('figs/fig2_props.png',dpi=220)

fig,axes=plt.subplots(1,2,figsize=(7.2,2.3))
scores=np.arange(0,6)
cw=[(df[df.winner==1].evidence==s).sum() for s in scores]
cl=[(df[df.winner==0].evidence==s).sum() for s in scores]
axes[0].bar(scores-.2,cw,.4,label='Winners',color='#a8330d')
axes[0].bar(scores+.2,cl,.4,label='Others',color='#b9b3a4')
axes[0].set_xlabel('Evidence score'); axes[0].set_ylabel('Entries'); axes[0].legend(frameon=False,fontsize=7)
pts=sorted(zip(df.evidence,df.winner),reverse=True)
tp=fp=0; T=df.winner.sum(); F=len(df)-T; roc=[(0,0)]
for e,yy in pts:
    if yy: tp+=1
    else: fp+=1
    roc.append((fp/F,tp/T))
axes[1].plot([r[0] for r in roc],[r[1] for r in roc],color='#a8330d')
axes[1].plot([0,1],[0,1],linestyle='--',color='#b9b3a4',linewidth=.8)
axes[1].set_xlabel('False positive rate'); axes[1].set_ylabel('True positive rate')
axes[1].set_title(f"Evidence score, AUC = {res['auc']:.2f}",fontsize=9)
plt.tight_layout(); plt.savefig('figs/fig3_score.png',dpi=220)
print(json.dumps({k:v for k,v in res.items() if k in ('holm','pvals','evidence_win','evidence_lose','evidence_p','auc','logit_auc')}, indent=1))
print(json.dumps(desc, indent=1))
print(json.dumps(res['logit'], indent=1))
print(df.groupby(['event','winner']).size())
