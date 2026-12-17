import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import f1_score, confusion_matrix, roc_auc_score, average_precision_score, precision_score, recall_score, RocCurveDisplay, PrecisionRecallDisplay
from xgboost import XGBClassifier

def weights(y): return 1+((y[:,0]==1)&(y[:,1]==1)).astype(int)
def score(y,p,w): return f1_score(y,p,sample_weight=w,zero_division=0)
def load(root):
    q=pd.read_excel(root/'TRAIN_QUANTITATIVE_METADATA_new.xlsx'); c=pd.read_excel(root/'TRAIN_CATEGORICAL_METADATA_new.xlsx'); y=pd.read_excel(root/'TRAINING_SOLUTIONS.xlsx')
    d=q.merge(c,on='participant_id',validate='one_to_one').merge(y,on='participant_id',validate='one_to_one')
    assert len(d)==len(q)==len(c)==len(y)
    return d,q.columns[1:].tolist(),c.columns[1:].tolist()
def model(q,c,kind):
    prep=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median',add_indicator=True)),('scale',StandardScaler())]),q),('cat',Pipeline([('impute',SimpleImputer(strategy='constant',fill_value=-999)),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),c)])
    clf=LogisticRegression(C=.1,max_iter=1000) if kind=='LR' else XGBClassifier(n_estimators=100,max_depth=3,learning_rate=.05,subsample=.8,colsample_bytree=.8,reg_lambda=5,n_jobs=1,random_state=42)
    return Pipeline([('prep',prep),('clf',clf)])
def run(root,out):
    out.mkdir(parents=True,exist_ok=True); d,q,c=load(root); targets=['ADHD_Outcome','Sex_F']; y=d[targets].to_numpy(); X=d[q+c]; w=weights(y); strata=y[:,0]*2+y[:,1]
    dev,test=train_test_split(np.arange(len(d)),test_size=.2,random_state=42,stratify=strata)
    tab=pd.crosstab(d.Sex_F,d.ADHD_Outcome); chi,p,_,_=chi2_contingency(tab,correction=False); tab.to_csv(out/'association.csv'); (out/'statistics.json').write_text(json.dumps({'chi_square':chi,'p_value':p,'cramers_v':float(np.sqrt(chi/len(d)))},indent=2))
    corr=d[q+targets].corr(); corr.to_csv(out/'correlation.csv'); fig,ax=plt.subplots(figsize=(12,10)); im=ax.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm'); ax.set_xticks(range(len(corr)),corr.columns,rotation=90,fontsize=7); ax.set_yticks(range(len(corr)),corr.columns,fontsize=7); fig.colorbar(im); fig.tight_layout(); fig.savefig(out/'metadata_heatmap.png',dpi=150); plt.close(fig)
    rows=[]; subs=[]; curves,axs=plt.subplots(2,2,figsize=(10,8)); cv=StratifiedKFold(5,shuffle=True,random_state=42)
    for j,target in enumerate(targets):
        def fit_predict(kind,tr,va):
            m=model(q,c,kind); m.fit(X.iloc[tr],y[tr,j],clf__sample_weight=w[tr]); return m,m.predict_proba(X.iloc[va])[:,1]
        for kind in ['Always positive','LR','XGB','Soft vote']:
            def predict(tr,va):
                if kind=='Always positive': return np.ones(len(va))
                if kind=='Soft vote': return np.mean([fit_predict(k,tr,va)[1] for k in ['LR','XGB']],axis=0)
                return fit_predict(kind,tr,va)[1]
            def tune(tr):
                if kind=='Always positive': return .5
                o=np.zeros(len(tr)); inner=StratifiedKFold(3,shuffle=True,random_state=42)
                for a,b in inner.split(tr,strata[tr]): o[b]=predict(tr[a],tr[b])
                return float(max(np.linspace(.25,.75,21),key=lambda t:score(y[tr,j],o>=t,w[tr])))
            vals=[]
            for a,b in cv.split(dev,strata[dev]):
                tr,va=dev[a],dev[b]; t=tune(tr); vals.append(score(y[va,j],predict(tr,va)>=t,w[va]))
            t=tune(dev); prob=predict(dev,test); pred=prob>=t; tn,fp,fn,tp=confusion_matrix(y[test,j],pred,labels=[0,1]).ravel()
            rows.append(dict(target=target,model=kind,cv_f1=np.mean(vals),cv_sd=np.std(vals,ddof=1),holdout_f1=score(y[test,j],pred,w[test]),threshold=t,auc=roc_auc_score(y[test,j],prob),ap=average_precision_score(y[test,j],prob),precision=precision_score(y[test,j],pred,zero_division=0),recall=recall_score(y[test,j],pred),specificity=tn/(tn+fp),tn=tn,fp=fp,fn=fn,tp=tp))
            for g in [0,1]:
                mask=y[test,1]==g; subs.append(dict(target=target,model=kind,sex=g,n=int(mask.sum()),f1=score(y[test,j][mask],pred[mask],w[test][mask])))
            RocCurveDisplay.from_predictions(y[test,j],prob,name=kind,ax=axs[j,0]); PrecisionRecallDisplay.from_predictions(y[test,j],prob,name=kind,ax=axs[j,1])
        m,_=fit_predict('XGB',dev,test); names=m['prep'].get_feature_names_out(); import xgboost as xgb
        values=m['clf'].get_booster().predict(xgb.DMatrix(m['prep'].transform(X.iloc[test])),pred_contribs=True)[:,:-1]; imp=pd.Series(np.abs(values).mean(axis=0),index=names).sort_values(ascending=False); imp.to_csv(out/f'shap_{target}.csv',header=['mean_abs_shap']); ax=imp.head(15).sort_values().plot.barh(figsize=(9,6)); ax.set_xlabel('Mean absolute TreeSHAP (log-odds)'); plt.tight_layout(); plt.savefig(out/f'shap_{target}.png',dpi=150); plt.close()
    curves.tight_layout(); curves.savefig(out/'curves.png',dpi=150); plt.close(curves); pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False); pd.DataFrame(subs).to_csv(out/'subgroups.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,required=True); p.add_argument('--out',type=Path,default=Path('results')); a=p.parse_args(); run(a.data,a.out)
