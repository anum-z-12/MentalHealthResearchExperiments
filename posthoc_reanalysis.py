"""Post hoc re-analysis added to the manuscript (Study 2, DAIC-WOZ).
Usage: python posthoc_reanalysis.py DATA_DIR
DATA_DIR holds manifest.csv (participant_text, full_text, interviewer_text, depression_label),
cams_feats.csv (the nested-ensemble CAMS context features), and the out-of-fold prediction files,
each renamed to <experiment>.csv (for example A_daic_text_without_cams.csv; Condition F is
multimodal_static_without_cams.csv). Writes tuned_threshold_predictions.csv.
"""
import sys, os
import pandas as pd, numpy as np
from sklearn.metrics import f1_score, confusion_matrix, brier_score_loss, average_precision_score
D=os.path.join(sys.argv[1],'')
from scipy.stats import rankdata
def roc_auc_score(y,p):
    y=np.asarray(y); r=rankdata(p); n1=y.sum(); n0=len(y)-n1
    return (r[y==1].sum()-n1*(n1+1)/2)/(n1*n0)
N={'A':'A_daic_text_without_cams','B':'B_cams_encoder_transfer','C':'C_daic_text_plus_cams_probabilities','D':'D_alternating_auxiliary_multitask','E':'E_multimodal_static_with_cams','F':'multimodal_static_without_cams','T':'temporal_reliability_with_cams','Full':'full_transcript_leakage_diagnostic','Int':'interviewer_only_leakage_diagnostic'}
P={k:pd.read_csv(D+v+'.csv').sort_values('participant_id').reset_index(drop=True) for k,v in N.items()}
mf1=lambda y,p:f1_score(y,p,average='macro',zero_division=0)
base=P['A']
for k,d in P.items():
    assert (d.participant_id==base.participant_id).all() and (d.fold==base.fold).all(), k
    y=d.depression_label.values; pr=d.depression_probability.values; pred=(pr>=.5).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred).ravel()
    fa=np.mean([roc_auc_score(g.depression_label,g.depression_probability) for _,g in d.groupby('fold')])
    fm=np.mean([mf1(g.depression_label,(g.depression_probability>=.5).astype(int)) for _,g in d.groupby('fold')])
    print(f'{k:5s} AUCfold {fa:.3f} AUCpool {roc_auc_score(y,pr):.3f} mF1fold {fm:.3f} mF1pool {mf1(y,pred):.3f} TP{tp} FP{fp} FN{fn} TN{tn} brier {brier_score_loss(y,pr):.3f} prob {pr.min():.2f}-{pr.max():.2f}')
# paired within-fold bootstrap of mean-of-fold AUC
rng=np.random.default_rng(42)
folds=[np.where(base.fold==f)[0] for f in sorted(base.fold.unique())]
y=base.depression_label.values
def boot(a,b,n=2000):
    obs=np.mean([roc_auc_score(y[i],a[i])-roc_auc_score(y[i],b[i]) for i in folds])
    ds=[]
    for _ in range(n):
        v=[]
        for i in folds:
            while True:
                j=rng.choice(i,len(i))
                if 0<y[j].sum()<len(j): break
            v.append(roc_auc_score(y[j],a[j])-roc_auc_score(y[j],b[j]))
        ds.append(np.mean(v))
    ds=np.array(ds); lo,hi=np.quantile(ds,[.025,.975]); p=min(1,2*min((ds<=0).mean(),(ds>=0).mean()))
    return obs,lo,hi,p
pr={k:d.depression_probability.values for k,d in P.items()}
for a,b in [('B','A'),('C','A'),('D','A'),('E','A'),('F','A'),('T','A'),('E','F'),('Int','A'),('Full','A')]:
    print('dAUC',a,'-',b,'%.3f [%.3f, %.3f] p=%.4f'%boot(pr[a],pr[b]))

# ---- decision thresholds selected inside the training folds ----
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from scipy.sparse import hstack, csr_matrix
m=pd.read_csv(D+'manifest.csv'); c=pd.read_csv(D+'cams_feats.csv')
cc=[x for x in c.columns if x.startswith('cams_prob_')]
base=pd.read_csv(D+'A_daic_text_without_cams.csv')
w=m.merge(c[['participant_id']+cc],on='participant_id').merge(base[['participant_id','fold']],on='participant_id').sort_values('participant_id').reset_index(drop=True)
mf1=lambda y,p:f1_score(y,p,average='macro',zero_division=0)
def fit(tr,te,col,cams):
    v=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_df=.98,sublinear_tf=True,strip_accents="unicode",max_features=60000)
    a=v.fit_transform(tr[col].fillna('')); b=v.transform(te[col].fillna(''))
    if cams:
        im=SimpleImputer(strategy="median"); sc=StandardScaler()
        a=hstack([a,csr_matrix(sc.fit_transform(im.fit_transform(tr[cc])))]); b=hstack([b,csr_matrix(sc.transform(im.transform(te[cc])))])
    clf=LogisticRegression(C=1.0,max_iter=4000,class_weight="balanced",random_state=42).fit(a,tr.depression_label)
    return clf.predict_proba(b)[:,1]
out={}
for name,col,cams,oofn in [('participant','participant_text',False,'A_daic_text_without_cams'),('participant+CAMS','participant_text',True,'C_daic_text_plus_cams_probabilities'),('full transcript','full_text',False,'full_transcript_leakage_diagnostic'),('interviewer','interviewer_text',False,'interviewer_only_leakage_diagnostic')]:
    prob=np.zeros(len(w)); pred=np.zeros(len(w),int); ths=[]
    for f in sorted(w.fold.unique()):
        tr=w[w.fold!=f].reset_index(drop=True); te=w[w.fold==f]
        prob[te.index]=fit(tr,te,col,cams)
        inner=np.zeros(len(tr))
        for i,j in StratifiedKFold(3,shuffle=True,random_state=42).split(tr,tr.depression_label):
            inner[j]=fit(tr.iloc[i],tr.iloc[j],col,cams)
        u=np.unique(inner); cand=(u[:-1]+u[1:])/2
        t=cand[int(np.argmax([mf1(tr.depression_label,(inner>=t).astype(int)) for t in cand]))]
        ths.append(t); pred[te.index]=(prob[te.index]>=t).astype(int)
    oof=pd.read_csv(D+oofn+'.csv').sort_values('participant_id')
    print(name,'| max abs diff from saved probabilities: %.2e'%np.abs(prob-oof.depression_probability.values).max(), '| thresholds',np.round(ths,3))
    y=w.depression_label.values
    tn,fp,fn,tp=confusion_matrix(y,pred).ravel()
    fm=np.mean([mf1(y[w.fold==f],pred[w.fold==f]) for f in sorted(w.fold.unique())])
    print('   tuned: mF1 fold-mean %.3f pooled %.3f  TP %d FP %d FN %d TN %d sens %.3f spec %.3f'%(fm,mf1(y,pred),tp,fp,fn,tn,tp/(tp+fn),tn/(tn+fp)))
    out[name]=pred
out=pd.DataFrame(out); out['participant_id']=w.participant_id; out['fold']=w.fold; out['y']=w.depression_label
out.to_csv('tuned_threshold_predictions.csv',index=False)
rng=np.random.default_rng(42); y=out.y.values
folds=[np.where(out.fold==f)[0] for f in sorted(out.fold.unique())]
for a,b in [('participant+CAMS','participant'),('interviewer','participant'),('full transcript','participant')]:
    A,B=out[a].values,out[b].values
    for label,stat,resample in [('pooled',lambda j:mf1(y[j],A[j])-mf1(y[j],B[j]),lambda:rng.integers(0,len(y),len(y))),]:
        obs=mf1(y,A)-mf1(y,B); ds=np.array([stat(resample()) for _ in range(2000)])
        lo,hi=np.quantile(ds,[.025,.975]); p=min(1,2*min((ds<=0).mean(),(ds>=0).mean()))
        print(a,'-',b,'dmF1 %.3f [%.3f, %.3f] p=%.3f'%(obs,lo,hi,p))

