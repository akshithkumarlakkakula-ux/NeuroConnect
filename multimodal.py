import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score
from scipy.stats import ttest_ind, false_discovery_control
from xgboost import XGBClassifier, DMatrix
from train import load, model, weights, score

def run(root,out,ids,nested=False):
    out.mkdir(parents=True,exist_ok=True)
    d,q,c=load(root)
    path=root/'TRAIN_FUNCTIONAL_CONNECTOME_MATRICES_new_36P_Pearson.csv'
    cols=pd.read_csv(path,nrows=0).columns[1:]
    a=pd.read_csv(path,dtype={k:'float32' for k in cols}).set_index('participant_id')
    assert a.index.is_unique and set(a.index)==set(d.participant_id)
    X=a.loc[d.participant_id].to_numpy()
    y=d[['ADHD_Outcome','Sex_F']].to_numpy(); w=weights(y); strata=y[:,0]*2+y[:,1]
    hold=pd.read_csv(ids).participant_id
    test=np.flatnonzero(d.participant_id.isin(hold)); dev=np.flatnonzero(~d.participant_id.isin(hold))
    assert len(test)==len(hold)==243
    ii,jj=np.triu_indices(200,1)
    assert list(cols)==[f"{i}throw_{j}thcolumn" for i,j in zip(ii,jj)]
    def matrix(v,diag=0):
        m=np.zeros((200,200)); m[ii,jj]=v; m[jj,ii]=v; np.fill_diagonal(m,diag); return m
    neg=np.nanmean(X[dev][y[dev,0]==0],axis=0); pos=np.nanmean(X[dev][y[dev,0]==1],axis=0); diff=pos-neg
    np.savez_compressed(out/'group_matrices.npz',negative=matrix(neg,1),positive=matrix(pos,1),difference=matrix(diff))
    fig,axs=plt.subplots(1,3,figsize=(14,4))
    for ax,v,title,lim in zip(axs,[matrix(neg,1),matrix(pos,1),matrix(diff)],['Non-ADHD','ADHD','Difference'],[1,1,max(abs(diff))]):
        im=ax.imshow(v,cmap='coolwarm',vmin=-lim,vmax=lim); ax.set_title(title); fig.colorbar(im,ax=ax,fraction=.046)
    fig.tight_layout(); fig.savefig(out/'connectivity.png',dpi=150); plt.close(fig)
    p=ttest_ind(X[dev][y[dev,0]==1],X[dev][y[dev,0]==0],axis=0,equal_var=False,nan_policy='omit').pvalue
    adj=false_discovery_control(np.nan_to_num(p,nan=1))
    top=np.argsort(adj)[:50]
    pd.DataFrame({'edge':cols[top],'difference':diff[top],'p':p[top],'q':adj[top]}).to_csv(out/'edge_tests.csv',index=False)
    theta=np.arange(200)*2*np.pi/200; xy=np.c_[np.cos(theta),np.sin(theta)]
    fig,ax=plt.subplots(figsize=(7,7)); ax.scatter(*xy.T,s=5)
    for k in np.argsort(abs(diff))[-40:]:
        ax.plot(xy[[ii[k],jj[k]],0],xy[[ii[k],jj[k]],1],alpha=.45,color='red' if diff[k]>0 else 'blue')
    ax.set_title('Largest 40 mean connectivity differences (not anatomical)'); ax.axis('equal'); ax.axis('off'); fig.savefig(out/'network.png',dpi=150); plt.close(fig)
    rows=[]; subs=[]; rng=np.random.default_rng(42)
    for j,target in enumerate(['ADHD_Outcome','Sex_F']):
        def fit(tr,va):
            meta=model(q,c,'XGB'); meta.fit(d.iloc[tr][q+c],y[tr,j],clf__sample_weight=w[tr])
            prep=Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),('select',SelectKBest(f_classif,k=100)),('scale',StandardScaler())])
            u=prep.fit_transform(X[tr],y[tr,j]); v=prep.transform(X[va])
            xgb=XGBClassifier(n_estimators=60,max_depth=2,learning_rate=.05,reg_lambda=5,n_jobs=2,random_state=42)
            xgb.fit(u,y[tr,j],sample_weight=w[tr])
            lr=LogisticRegression(C=.05,max_iter=500).fit(u,y[tr,j],sample_weight=w[tr])
            m=meta.predict_proba(d.iloc[va][q+c])[:,1]; b=xgb.predict_proba(v)[:,1]; l=lr.predict_proba(v)[:,1]
            return np.array([np.ones(len(va)),m,b,l,(m+b)/2]),(prep,xgb,v)
        names=['Always positive','Metadata XGB','Connectome XGB','Connectome LR','Late fusion']
        def tune(tr):
            o=np.zeros((5,len(tr)))
            for a,b in StratifiedKFold(3,shuffle=True,random_state=42).split(tr,strata[tr]): o[:,b]=fit(tr[a],tr[b])[0]
            return np.array([max(np.linspace(.25,.75,21),key=lambda t:score(y[tr,j],v>=t,w[tr])) for v in o])
        vals=[]
        for a,b in StratifiedKFold(5,shuffle=True,random_state=42).split(dev,strata[dev]):
            tr,va=dev[a],dev[b]; ts=tune(tr) if nested else np.full(5,.5); probs,_=fit(tr,va)
            vals.append([score(y[va,j],v>=t,w[va]) for v,t in zip(probs,ts)])
        ts=tune(dev) if nested else np.full(5,.5); probs,(prep,xgb,v)=fit(dev,test)
        for k,(name,pr,t) in enumerate(zip(names,probs,ts)):
            pred=pr>=t; yt=y[test,j]; wt=w[test]; tn,fp,fn,tp=confusion_matrix(yt,pred,labels=[0,1]).ravel()
            boots=[]
            for _ in range(500):
                ix=rng.integers(0,len(test),len(test)); boots.append(score(yt[ix],pred[ix],wt[ix]))
            rows.append(dict(target=target,model=name,cv_f1=np.mean(vals,axis=0)[k],cv_sd=np.std(vals,axis=0,ddof=1)[k],holdout_f1=score(yt,pred,wt),ci_low=np.quantile(boots,.025),ci_high=np.quantile(boots,.975),threshold=t,auc=roc_auc_score(yt,pr),ap=average_precision_score(yt,pr),tn=tn,fp=fp,fn=fn,tp=tp))
            if j==0:
                for g in [0,1]:
                    mask=y[test,1]==g; subs.append(dict(model=name,sex=g,n=int(mask.sum()),f1=score(yt[mask],pred[mask],wt[mask])))
        shap=xgb.get_booster().predict(DMatrix(v),pred_contribs=True)[:,:-1]
        selected=np.asarray(cols)[prep['select'].get_support()]
        imp=pd.Series(abs(shap).mean(axis=0),index=selected).sort_values(ascending=False)
        imp.to_csv(out/f'edge_shap_{target}.csv',header=['mean_abs_shap'])
        ax=imp.head(15).sort_values().plot.barh(figsize=(9,6)); ax.set_xlabel('Mean absolute TreeSHAP (log-odds)'); plt.tight_layout(); plt.savefig(out/f'edge_shap_{target}.png',dpi=150); plt.close()
    pd.DataFrame(rows).to_csv(out/'multimodal_metrics.csv',index=False); pd.DataFrame(subs).to_csv(out/'multimodal_subgroups.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,required=True); p.add_argument('--holdout',type=Path,required=True); p.add_argument('--out',type=Path,default=Path('results')); p.add_argument('--nested',action='store_true'); a=p.parse_args(); run(a.data,a.out,a.holdout,a.nested)
