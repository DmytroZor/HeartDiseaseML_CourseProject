# %% Імпорт бібліотек та параметри експерименту
from pathlib import Path
import hashlib, json, platform, urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn, scipy, joblib
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_validate, cross_val_predict
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, fbeta_score,
                             roc_auc_score, confusion_matrix, make_scorer, roc_curve)
SEED = 42
ROOT = Path.cwd()
DATA = ROOT / 'data' / 'processed.cleveland.data'
REPORT = ROOT / 'reports'
FIG = REPORT / 'figures'
MODELS = ROOT / 'models'
for folder in (DATA.parent, FIG, MODELS): folder.mkdir(parents=True, exist_ok=True)
URL = 'https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data'
FEATURES = ['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal']
NUM = ['age','trestbps','chol','thalach','oldpeak']
CAT = [c for c in FEATURES if c not in NUM]
CODES = {'sex':[0,1], 'cp':[1,2,3,4], 'fbs':[0,1], 'restecg':[0,1,2], 'exang':[0,1], 'slope':[1,2,3], 'ca':[0,1,2,3], 'thal':[3,6,7]}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'figure.dpi':110})
sns.set_theme(style='whitegrid', font='DejaVu Sans')
# %% Завантаження та перевірка схеми
if not DATA.exists():
    urllib.request.urlretrieve(URL, DATA)
df = pd.read_csv(DATA, header=None, names=FEATURES+['num'], na_values='?', dtype=float)
assert df.shape == (303,14)
assert df['num'].notna().all() and set(df['num']) == {0,1,2,3,4}
assert df['num'].value_counts().sort_index().tolist() == [164,55,36,35,13]
assert df.isna().sum().to_dict() == {c: (4 if c=='ca' else 2 if c=='thal' else 0) for c in FEATURES+['num']}
for c, codes in CODES.items(): assert set(df[c].dropna()).issubset(codes), c
assert df.duplicated().sum() == 0
sha256 = hashlib.sha256(DATA.read_bytes()).hexdigest()
print('Розмір:', df.shape, '\nSHA-256:', sha256)
print(df.head().to_string(index=False))
print(df.isna().sum().to_string())
print(df['num'].value_counts().sort_index())
# %% Цільова змінна та незалежна тестова вибірка
X = df[FEATURES].copy()
y = (df['num'] > 0).astype(int).rename('target')
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=.2,stratify=y,random_state=SEED)
assert (len(X_train),len(X_test)) == (242,61)
assert set(X_train.index).isdisjoint(X_test.index)
assert 'num' not in X_train and set(y_train)=={0,1} and set(y_test)=={0,1}
folds = list(StratifiedKFold(5,shuffle=True,random_state=SEED).split(X_train,y_train))
assert sorted(np.concatenate([v for _,v in folds]).tolist()) == list(range(len(X_train)))
for tr,va in folds: assert not set(tr)&set(va)
print('Розподіл класів:')
print(pd.DataFrame({'Усі':y.value_counts(),'Train':y_train.value_counts(),'Test':y_test.value_counts()}).sort_index())
pd.DataFrame({'row_id':X.index,'split':np.where(X.index.isin(X_train.index),'train','test')}).to_csv(REPORT/'split.csv',index=False)
# %% Дослідницький аналіз даних
# Опис усієї вибірки: контроль якості. Аналіз зв'язків і викидів — тільки train.
eda = X_train.assign(target=y_train)
stats_all = df[NUM].describe().T
stats_train = X_train[NUM].describe().T
stats_all.to_csv(REPORT/'descriptive_all.csv'); stats_train.to_csv(REPORT/'descriptive_train.csv')
missing = df.isna().sum().rename('missing').to_frame(); missing['percent']=100*missing['missing']/len(df)
missing.to_csv(REPORT/'missing.csv')
q1,q3=eda[NUM].quantile(.25),eda[NUM].quantile(.75)
iqr=q3-q1
outliers=pd.DataFrame({'lower':q1-1.5*iqr,'upper':q3+1.5*iqr,'count':((eda[NUM]<q1-1.5*iqr)|(eda[NUM]>q3+1.5*iqr)).sum()})
outliers.to_csv(REPORT/'outliers.csv')
print(stats_all.round(2)); print(outliers.round(2))

def save_plot(fig,name):
    fig.tight_layout(); fig.savefig(FIG/f'{name}.png', dpi=180,bbox_inches='tight'); plt.show(); plt.close(fig)
fig,ax=plt.subplots(figsize=(6,3.2)); y.value_counts().sort_index().plot.bar(ax=ax,color=['#567894','#b87862'],rot=0)
ax.set(xlabel='Клас',ylabel='Кількість записів',xticklabels=['0: відсутність','1: наявність']); ax.bar_label(ax.containers[0]); save_plot(fig,'01_classes')
fig,ax=plt.subplots(figsize=(6,3)); missing.loc[missing['missing']>0,'missing'].plot.bar(ax=ax,rot=0,color='#567894'); ax.set(ylabel='Кількість пропусків',xlabel='Ознака'); ax.bar_label(ax.containers[0]); save_plot(fig,'02_missing')
fig,axes=plt.subplots(2,3,figsize=(11,6));
for c,ax in zip(NUM,axes.flat): sns.histplot(data=eda,x=c,hue='target',element='step',stat='count',bins=15,common_norm=False,ax=ax)
axes.flat[-1].axis('off'); save_plot(fig,'03_histograms')
fig,axes=plt.subplots(2,3,figsize=(11,6));
for c,ax in zip(NUM,axes.flat): sns.boxplot(data=eda,x='target',y=c,ax=ax,color='#8ba6bb')
axes.flat[-1].axis('off'); save_plot(fig,'04_boxplots')
fig,axes=plt.subplots(2,4,figsize=(12,5.8));
for c,ax in zip(CAT,axes.flat): sns.countplot(data=eda,x=c,hue='target',ax=ax); ax.set(ylabel='Кількість')
save_plot(fig,'05_categories')
corr=eda[NUM+['target']].corr(); corr.to_csv(REPORT/'correlation_train.csv')
fig,ax=plt.subplots(figsize=(6.6,5)); sns.heatmap(corr,annot=True,fmt='.2f',vmin=-1,vmax=1,cmap='vlag',ax=ax); save_plot(fig,'06_correlation')
# %% Попередня обробка: усі fit усередині Pipeline

def make_preprocessor(scale=True):
    numeric_steps=[('imputer',SimpleImputer(strategy='median'))]
    if scale: numeric_steps.append(('scaler',StandardScaler()))
    return ColumnTransformer([('numeric',Pipeline(numeric_steps),NUM),
                              ('categorical',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),
                                                      ('encoder',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),CAT)])

def make_pipeline(estimator,scale=True):
    return Pipeline([('preprocess',make_preprocessor(scale)),('model',estimator)])
check=make_preprocessor(True).fit(X_train)
transformed=check.transform(X_train)
assert np.isfinite(transformed).all() and transformed.shape[0]==242
assert np.allclose(transformed[:,:len(NUM)].mean(axis=0),0,atol=1e-10)
assert np.allclose(transformed[:,:len(NUM)].std(axis=0),1,atol=1e-10)
print('Кількість ознак після перетворення:',transformed.shape[1])
# %% Метрики, початкові моделі та експеримент масштабування

def specificity(y_true,y_pred):
    tn,fp,fn,tp=confusion_matrix(y_true,y_pred,labels=[0,1]).ravel()
    return tn/(tn+fp) if tn+fp else 0.

def measure(y_true,y_pred,score):
    tn,fp,fn,tp=confusion_matrix(y_true,y_pred,labels=[0,1]).ravel()
    result={'accuracy':accuracy_score(y_true,y_pred),'precision':precision_score(y_true,y_pred,zero_division=0),
            'recall':recall_score(y_true,y_pred,zero_division=0),'f1':f1_score(y_true,y_pred,zero_division=0),
            'roc_auc':roc_auc_score(y_true,score),'f2':fbeta_score(y_true,y_pred,beta=2,zero_division=0),
            'specificity':specificity(y_true,y_pred),'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp)}
    assert tn+fp+fn+tp==len(y_true)
    assert np.isclose(result['f2'],5*tp/(5*tp+4*fn+fp) if (5*tp+4*fn+fp) else 0)
    assert np.isclose(result['accuracy'],(tp+tn)/len(y_true))
    return result

scoring={'accuracy':'accuracy','precision':make_scorer(precision_score,zero_division=0),
         'recall':make_scorer(recall_score,zero_division=0),'f1':make_scorer(f1_score,zero_division=0),
         'roc_auc':'roc_auc','f2':make_scorer(fbeta_score,beta=2,zero_division=0),
         'specificity':make_scorer(specificity)}
base={'LR':LogisticRegression(max_iter=5000,random_state=SEED),
      'SVM':SVC(kernel='rbf'), 'RF':RandomForestClassifier(n_estimators=100,random_state=SEED,n_jobs=1)}
base_rows=[]
for name,est,scale in [('Dummy majority',DummyClassifier(strategy='most_frequent'),False),('Dummy positive',DummyClassifier(strategy='constant',constant=1),False)]+[(n,m,s) for n,m in base.items() for s in ([False] if n=='RF' else [False,True])]:
    res=cross_validate(make_pipeline(clone(est),scale),X_train,y_train,cv=folds,scoring=scoring,error_score='raise',n_jobs=1)
    base_rows.append({'model':name,'scaled':scale,**{k:float(np.mean(res['test_'+k])) for k in scoring},**{k+'_sd':float(np.std(res['test_'+k],ddof=1)) for k in scoring}})
baseline=pd.DataFrame(base_rows); baseline.to_csv(REPORT/'baseline_cv.csv',index=False)
print(baseline[['model','scaled','accuracy','recall','f1','f2','specificity','roc_auc']].round(4).to_string(index=False))
# %% Підбір гіперпараметрів на тренувальних даних
# Правило зафіксоване до оцінки test: середній F2, specificity >=0.50, AUC >0.50;
# за рівності — specificity, ROC-AUC, порядок конфігурації. 0.50 — навчальний захист від тривіального класифікатора.
grids={'LR':{'model__C':[.01,.1,1,10],'model__class_weight':[None,'balanced']},
       'SVM':{'model__C':[.1,1,10],'model__gamma':['scale',.01,.1],'model__class_weight':[None,'balanced']},
       'RF':{'model__n_estimators':[100,200],'model__max_depth':[None,4,8],'model__min_samples_leaf':[1,3,5]}}

def choose_grid(cv_results):
    eligible=[i for i,s in enumerate(cv_results['mean_test_specificity']) if s>=.50 and cv_results['mean_test_roc_auc'][i]>.50]
    if not eligible: raise RuntimeError('Немає конфігурації з мінімальною специфічністю')
    return max(eligible,key=lambda i:(cv_results['mean_test_f2'][i],cv_results['mean_test_specificity'][i],cv_results['mean_test_roc_auc'][i],-i))

searches={}; grid_rows=[]
for name,est in base.items():
    gs=GridSearchCV(make_pipeline(clone(est),name!='RF'),grids[name],scoring=scoring,refit=choose_grid,cv=folds,n_jobs=1,error_score='raise')
    gs.fit(X_train,y_train); searches[name]=gs
    i=gs.best_index_; r=gs.cv_results_
    grid_rows.append({'model':name,'params':json.dumps(gs.best_params_),**{k:float(r['mean_test_'+k][i]) for k in scoring},**{k+'_sd':float(np.std([r[f'split{j}_test_{k}'][i] for j in range(5)],ddof=1)) for k in scoring}})
    pd.DataFrame(r).to_csv(REPORT/f'grid_{name}.csv',index=False)
grid_table=pd.DataFrame(grid_rows); grid_table.to_csv(REPORT/'grid_best.csv',index=False)
print(grid_table[['model','params','f2','specificity','roc_auc']].to_string(index=False))
# %% Оптимізація порогу за out-of-fold оцінками
# Оцінки CV після підбору параметрів мають оптимістичне зміщення. Незалежна оцінка — test.
threshold_rows=[]; cv_rows=[]; selected={}; scores_oof={}
for name,gs in searches.items():
    estimator=gs.best_estimator_
    method='predict_proba' if name=='RF' else 'decision_function'
    default=.5 if name=='RF' else 0.
    candidates=np.array([.20,.25,.30,.35,.40,.45,.50,.55,.60]) if name=='RF' else np.array([-1.5,-1,-.75,-.5,-.25,0,.25,.5,1.])
    raw=cross_val_predict(estimator,X_train,y_train,cv=folds,method=method,n_jobs=1)
    score=raw[:,1] if method=='predict_proba' else raw
    assert len(score)==len(y_train) and np.isfinite(score).all()
    scores_oof[name]=score
    rows=[]
    for threshold in candidates:
        fold_metrics=[measure(y_train.iloc[v],(score[v]>=threshold).astype(int),score[v]) for _,v in folds]
        row={'model':name,'threshold':float(threshold),**{k:float(np.mean([m[k] for m in fold_metrics])) for k in scoring},**{k+'_sd':float(np.std([m[k] for m in fold_metrics],ddof=1)) for k in scoring}}
        rows.append(row); threshold_rows.append(row)
    dummy_f2=float(baseline.loc[baseline.model=='Dummy positive','f2'].iloc[0])
    eligible=[r for r in rows if r['specificity']>=.5 and r['roc_auc']>.5 and r['f2']>dummy_f2]
    if not eligible: raise RuntimeError(f'{name}: відсутній прийнятний поріг')
    best=max(eligible,key=lambda r:(r['f2'],r['specificity'],r['roc_auc'],-abs(r['threshold']-default)))
    selected[name]={'pipeline':estimator,'threshold':best['threshold'],'method':method,'default':default,'cv':best}
    cv_rows.append(best)
threshold_table=pd.DataFrame(threshold_rows); threshold_table.to_csv(REPORT/'threshold_cv.csv',index=False)
cv_table=pd.DataFrame(cv_rows).sort_values(['f2','specificity','roc_auc','model'],ascending=[False,False,False,True]); cv_table.to_csv(REPORT/'selected_cv.csv',index=False)
winner=str(cv_table.iloc[0]['model'])
print('Вибрано до тестування:',winner); print(cv_table[['model','threshold','f2','recall','specificity','roc_auc']].round(4).to_string(index=False))
fig,axes=plt.subplots(1,3,figsize=(12,3.7))
for name,ax in zip(base,axes):
    sub=threshold_table[threshold_table.model==name]
    for key in ['recall','specificity','f2']: ax.plot(sub.threshold,sub[key],marker='o',label=key)
    ax.axvline(selected[name]['threshold'],linestyle='--',color='gray'); ax.set(title=name,xlabel='Поріг',ylim=(0,1.05)); ax.legend(fontsize=8)
save_plot(fig,'07_thresholds')
# %% Фінальне оцінювання: відкладена тестова вибірка

def score_model(bundle, X):
    raw=getattr(bundle['pipeline'],bundle['method'])(X)
    return raw[:,1] if bundle['method']=='predict_proba' else raw

test_rows=[]; default_rows=[]; predictions=pd.DataFrame({'row_id':X_test.index,'actual':y_test.to_numpy()}); roc_data={}
for name,bundle in selected.items():
    s=score_model(bundle,X_test); pred=(s>=bundle['threshold']).astype(int)
    test_rows.append({'model':name,'threshold':bundle['threshold'],**measure(y_test,pred,s)})
    default_rows.append({'model':name,'threshold':bundle['default'],**measure(y_test,(s>=bundle['default']).astype(int),s)})
    predictions[name]=pred; predictions[name+'_score']=s; roc_data[name]=s
for strategy,name in [('most_frequent','Dummy majority'),('constant','Dummy positive')]:
    dm=DummyClassifier(strategy=strategy,constant=1 if strategy=='constant' else None).fit(X_train,y_train)
    test_rows.append({'model':name,'threshold':.5,**measure(y_test,dm.predict(X_test),dm.predict_proba(X_test)[:,1])})
test_table=pd.DataFrame(test_rows); test_table.to_csv(REPORT/'test_metrics.csv',index=False)
pd.DataFrame(default_rows).to_csv(REPORT/'test_default.csv',index=False); predictions.to_csv(REPORT/'predictions.csv',index=False)
print(test_table.round(4).to_string(index=False))
fig,ax=plt.subplots(figsize=(6,5))
for name,s in roc_data.items():
    fpr,tpr,_=roc_curve(y_test,s); ax.plot(fpr,tpr,label=f'{name} ({roc_auc_score(y_test,s):.3f})')
ax.plot([0,1],[0,1],'--',color='gray'); ax.set(xlabel='Частка хибнопозитивних',ylabel='Частка істиннопозитивних'); ax.legend(); save_plot(fig,'08_roc')
fig,axes=plt.subplots(1,3,figsize=(10,3.3))
for name,ax in zip(base,axes):
    cm=confusion_matrix(y_test,predictions[name],labels=[0,1]); sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',cbar=False,ax=ax); ax.set(title=name,xlabel='Прогноз',ylabel='Фактичний клас')
save_plot(fig,'09_confusion')
fig,ax=plt.subplots(figsize=(10,4)); test_table.iloc[:3].set_index('model')[list(scoring)].T.plot.bar(ax=ax,rot=0); ax.set(ylim=(0,1.05),ylabel='Значення метрики'); ax.legend(); save_plot(fig,'10_metrics')
# %% Збереження моделі та контроль прогнозів
bundle=selected[winner]
versions={'python':platform.python_version(),'scikit-learn':sklearn.__version__,'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'joblib':joblib.__version__}
meta={'model':winner,'threshold':bundle['threshold'],'method':bundle['method'],'features':FEATURES,'versions':versions,'sha256':sha256,'data_url':URL,'params':searches[winner].best_params_,'cv':bundle['cv'],'test':test_table.loc[test_table.model==winner].iloc[0].to_dict(),'numeric_train_ranges':{c:[float(X_train[c].min()),float(X_train[c].max())] for c in NUM}}
joblib.dump(bundle['pipeline'],MODELS/'best_model.joblib',compress=3)
(MODELS/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
loaded=joblib.load(MODELS/'best_model.joblib')
np.testing.assert_allclose(score_model({'pipeline':loaded,'method':bundle['method']},X_test),score_model(bundle,X_test),rtol=0,atol=0)
for name in base:
    pred=predictions[name].to_numpy(); row=test_table.loc[test_table.model==name].iloc[0]
    tn,fp,fn,tp=confusion_matrix(y_test,pred,labels=[0,1]).ravel()
    assert [tn,fp,fn,tp]==[row[k] for k in ['TN','FP','FN','TP']]
# Демонстраційні записи з відкладеної вибірки, обрані за прогнозованим класом.
examples=[]
for cls in [0,1]:
    ids=np.flatnonzero((predictions[winner].to_numpy()==cls)&X_test.notna().all(axis=1).to_numpy())
    if len(ids):
        idx=int(ids[0]); examples.append({'features':{k:float(v) for k,v in X_test.iloc[idx].items()},'expected':cls,'actual':int(y_test.iloc[idx]),'row_id':int(X_test.index[idx])})
(MODELS/'examples.json').write_text(json.dumps(examples,ensure_ascii=False,indent=2),encoding='utf-8')
print('Перевірку збереження пройдено. Версії:',versions)
print('Модель:',winner,'Поріг:',bundle['threshold'])
