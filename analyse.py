# %% [markdown]
# # GiftLine – Analyse intégrée du comportement d'achat
# Douae Zouizine · EMSI Tanger · 5IIR DDSIT · Prof. H. Badir · 2026–2027
# Objectifs : ventes croisées, ciblage RFM, rétention et recommandation par similarité. Les KPI proposés sont le panier moyen, le taux de retour et le rappel des clients à risque. Les gains commerciaux restent à mesurer en expérimentation.
# %%
from pathlib import Path
from collections import Counter
from itertools import combinations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.neighbors import KNeighborsClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (silhouette_score, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, RocCurveDisplay, make_scorer)
import json
SEED=42
OUT=Path('resultats'); OUT.mkdir(exist_ok=True)
Path('orange').mkdir(exist_ok=True)
plt.rcParams.update({'figure.dpi':120,'axes.spines.top':False,'axes.spines.right':False})
def savefig(name):
    plt.tight_layout(); plt.savefig(OUT/name, bbox_inches='tight'); plt.show(); plt.close()
# %% [markdown]
# ## 1–2. Compréhension métier et exploration
# Les données correspondent aux factures Online Retail (UCI). Les montants sont en GBP. Les factures anonymes servent aux paniers, pas au profilage. La dernière période est partielle (jusqu'au 9 décembre).
# %%
raw=pd.read_csv('data/online_retail.csv', dtype={'InvoiceNo':str,'StockCode':str})
raw['InvoiceDate']=pd.to_datetime(raw.InvoiceDate, errors='coerce')
print('Dimensions :', raw.shape)
print('Valeurs manquantes :\n',raw.isna().sum())
print('Dates :',raw.InvoiceDate.min(), raw.InvoiceDate.max())
print('Quantité et prix :\n',raw[['Quantity','UnitPrice']].describe())
# %% [markdown]
# ## 3. Préparation
# Dédoublonnage, annulations/retours, quantités/prix non positifs, dates invalides et codes de service sont retirés pour ne compter que des ventes de produits. Les grossistes sont conservés ; le logarithme atténue les valeurs extrêmes. Les filtres sont mesurés séquentiellement.
# %%
df=raw.copy(); audit=[]
def filtre(nom, mask):
    global df
    before=len(df); df=df.loc[mask].copy();audit.append({'Filtre':nom,'Retirees':before-len(df),'Restantes':len(df)})
filtre('Doublons exacts',~df.duplicated())
filtre('Annulations',~df.InvoiceNo.str.startswith('C',na=False))
filtre('Quantites non positives',df.Quantity.gt(0))
filtre('Prix non positifs',df.UnitPrice.gt(0))
filtre('Dates et codes valides',df.InvoiceDate.notna() & df.StockCode.notna())
filtre('Codes techniques',df.StockCode.str.match(r'^\d{5}[A-Za-z]*$',na=False))
df['Montant']=df.Quantity*df.UnitPrice
clients=df.dropna(subset=['CustomerID']).copy(); clients['CustomerID']=clients.CustomerID.astype(int)
print(pd.DataFrame(audit).to_string(index=False));print('Clients identifies :',clients.CustomerID.nunique())
pd.DataFrame(audit).to_csv(OUT/'nettoyage.csv',index=False)
monthly=df.groupby(df.InvoiceDate.dt.to_period('M')).Montant.sum();countries=df.groupby('Country').Montant.sum().nlargest(10)
fig,ax=plt.subplots(1,3,figsize=(15,4));monthly.plot.bar(ax=ax[0],color='#137c8b');ax[0].set_title('Ventes mensuelles (GBP)');countries.sort_values().plot.barh(ax=ax[1],color='#137c8b');ax[1].set_title('Top 10 pays (GBP)');ax[2].hist(np.log10(df.Montant),bins=50,color='#137c8b');ax[2].set(title='Montant de ligne (log10 GBP)',xlabel='log10(montant)');savefig('exploration.png')
# %% [markdown]
# ## 4. Apriori : associations sur paniers France
# Implémentation Apriori pour les itemsets de taille 1 et 2 (offres de deux produits) : élimination des singletons non fréquents avant génération des paires. Support = fréquence conjointe / nombre de paniers ; confiance = P(Y|X) ; lift = confiance / P(Y). Lift > 1 indique une association positive, pas une causalité.
# %%
labels=df.dropna(subset=['Description']).groupby('StockCode').Description.agg(lambda s:s.mode().iloc[0]).to_dict()
def apriori_pairs(data, support=.05, confidence=.6):
    baskets=data.groupby('InvoiceNo').StockCode.agg(lambda x:sorted(set(x)))
    n=len(baskets); cols=['X','Y','Support','Confiance','Lift','Paniers']
    if n==0:return pd.DataFrame(columns=cols)
    singles=Counter(i for basket in baskets for i in basket)
    frequent={i for i,c in singles.items() if c/n>=support}
    pairs=Counter(pair for basket in baskets for pair in combinations([i for i in basket if i in frequent],2))
    rows=[]
    for (a,b),c in pairs.items():
        if c/n<support:continue
        for x,y in [(a,b),(b,a)]:
            conf=c/singles[x]; lift=conf/(singles[y]/n)
            if conf>=confidence and lift>1:rows.append([labels.get(x,x),labels.get(y,y),c/n,conf,lift,c])
    return pd.DataFrame(rows,columns=cols).sort_values(['Lift','Support'],ascending=False).reset_index(drop=True)
fr=apriori_pairs(df[df.Country.eq('France')]);fr.to_csv(OUT/'regles_france.csv',index=False)
print('Paniers France :',df[df.Country.eq('France')].InvoiceNo.nunique(),'Regles :',len(fr));print(fr.head(10).round(3).to_string(index=False))
for i,r in fr.head(10).iterrows():print(f"{i+1}. {r.X} -> {r.Y} : association positive (lift {r.Lift:.2f}), {r.Paniers} paniers, confiance {r.Confiance:.1%}. Tester le lot, sans supposer de causalite.")
# %% [markdown]
# ## 5. Segmentation et cible sans fuite temporelle
# Les indicateurs sont calculés avant le 01/09/2011 ; la cible vaut 1 si un achat est observé ensuite, jusqu'au 09/12/2011. Les nouveaux clients arrivés après la coupure ne sont pas évalués. Le split stratifié précède le fit du scaler et de k-means ; le test reste hors entraînement. Le plus grand coefficient de silhouette départage k=2..8, avec le coude comme diagnostic.
# %%
cut=pd.Timestamp('2011-09-01');avant=clients[clients.InvoiceDate.lt(cut)];apres=clients[clients.InvoiceDate.ge(cut)]
feat=avant.groupby('CustomerID').agg(Recence=('InvoiceDate',lambda d:(cut-d.max()).days),Frequence=('InvoiceNo','nunique'),Montant=('Montant','sum'),NbProduits=('StockCode','nunique'))
feat['PanierMoyen']=feat.Montant/feat.Frequence;feat['Retour']=feat.index.isin(apres.CustomerID.unique()).astype(int)
train,test=train_test_split(feat.index,test_size=.3,stratify=feat.Retour,random_state=SEED)
rfm=['Recence','Frequence','Montant']; scaler=StandardScaler().fit(np.log1p(feat.loc[train,rfm]));Z=scaler.transform(np.log1p(feat[rfm]));Ztr=scaler.transform(np.log1p(feat.loc[train,rfm]))
ks=[];models={}
for k in range(2,9):
    km=KMeans(n_clusters=k,n_init=10,random_state=SEED).fit(Ztr);models[k]=km;ks.append((k,km.inertia_,silhouette_score(Ztr,km.labels_)))
choix=pd.DataFrame(ks,columns=['k','Inertie','Silhouette']);print(choix.round(3));bestk=int(choix.loc[choix.Silhouette.idxmax(),'k']);km=models[bestk];feat['Segment']=km.predict(Z)
prof=feat.groupby('Segment').agg(Clients=('Retour','size'),Recence=('Recence','median'),Frequence=('Frequence','median'),Montant=('Montant','median'),PanierMoyen=('PanierMoyen','median'),RetourObserve=('Retour','mean'))
rank=prof.Montant.rank(method='first').astype(int)
noms={i:('Faible valeur / occasionnels' if rank[i]==1 else 'Forte valeur / fideles' if rank[i]==bestk else f'Valeur intermediaire {rank[i]}') for i in prof.index}
prof['Profil']=[noms[i] for i in prof.index];print('k choisi :',bestk);print(prof.round(2));print('Train/test :',len(train),len(test),'taux retour :',feat.Retour.mean());prof.to_csv(OUT/'segments.csv')
fig,ax=plt.subplots(1,2,figsize=(10,4));ax[0].plot(choix.k,choix.Inertie,'o-',color='#137c8b');ax[0].set(title='Coude',xlabel='k',ylabel='Inertie');ax[1].plot(choix.k,choix.Silhouette,'o-',color='#137c8b');ax[1].set(title='Silhouette (train)',xlabel='k',ylabel='Score');savefig('choix_k.png')
fig,ax=plt.subplots(figsize=(7,4));p=ax.scatter(Z[:,0],Z[:,2],c=feat.Segment,cmap='viridis',s=9,alpha=.5);ax.set(xlabel='Recence log-standardisee',ylabel='Montant log-standardise',title='Segments RFM');fig.colorbar(p,ax=ax,label='Segment');savefig('segments.png')
# %% [markdown]
# ## 6. Associations par segment
# Les paniers historiques sont rattachés aux segments par CustomerID. Le seuil 3 % (confiance 50 %) est choisi pour les segments de tailles différentes ; les règles sont descriptives.
# %%
joined=avant.join(feat[['Segment']],on='CustomerID');seg_rules={}
for seg in prof.index:
    rules=apriori_pairs(joined[joined.Segment.eq(seg)],.03,.5);seg_rules[int(seg)]=rules;rules.to_csv(OUT/f'regles_segment_{seg}.csv',index=False);print('Segment',seg,noms[seg],':',len(rules),'regles');print(rules.head(3).round(3).to_string(index=False))
# %% [markdown]
# ## 7. Arbre et KNN : mêmes variables, même test
# La variable segment est encodée one-hot (pas d'ordre artificiel). L'arbre est limité en profondeur et élagué via alpha. KNN utilise la standardisation ajustée au train à chaque fold. Optimisation par F1 de la classe 0 (« ne revient pas »), puis comparaison avec la majorité. La segmentation est fixée à partir du train avant la CV ; test indépendant, CV interne potentiellement optimiste pour la segmentation.
# %%
X=pd.get_dummies(feat.drop(columns='Retour'),columns=['Segment'],dtype=float);y=feat.Retour
Xtr,Xte=X.loc[train],X.loc[test];ytr,yte=y.loc[train],y.loc[test]
cv=StratifiedKFold(5,shuffle=True,random_state=SEED);score=make_scorer(f1_score,pos_label=0,zero_division=0)
tree=GridSearchCV(DecisionTreeClassifier(random_state=SEED,class_weight='balanced'),{'max_depth':[3,4,5,6],'min_samples_leaf':[20,30,50],'ccp_alpha':[0,.001,.005]},scoring=score,cv=cv,n_jobs=1).fit(Xtr,ytr)
knn=GridSearchCV(make_pipeline(StandardScaler(),KNeighborsClassifier()),{'kneighborsclassifier__n_neighbors':list(range(3,32,2)),'kneighborsclassifier__weights':['uniform','distance']},scoring=score,cv=cv,n_jobs=1).fit(Xtr,ytr)
base=DummyClassifier(strategy='most_frequent').fit(Xtr,ytr)
print('Arbre :',tree.best_params_,'F1 CV',tree.best_score_);print('KNN :',knn.best_params_,'F1 CV',knn.best_score_)
print(export_text(tree.best_estimator_,feature_names=list(X.columns),decimals=1))
metrics=[];preds={};risks={}
fig,axs=plt.subplots(1,3,figsize=(11,3.5));fig2,roc=plt.subplots(figsize=(6,4))
for ax,(name,model) in zip(axs,[('Majorite',base),('Arbre',tree),('KNN',knn)]):
    pred=model.predict(Xte);risk=model.predict_proba(Xte)[:,list(model.classes_).index(0)];preds[name]=pred;risks[name]=risk;cm=confusion_matrix(yte,pred,labels=[0,1]);metrics.append(dict(Modele=name,Accuracy=accuracy_score(yte,pred),Precision0=precision_score(yte,pred,pos_label=0,zero_division=0),Rappel0=recall_score(yte,pred,pos_label=0),F1_0=f1_score(yte,pred,pos_label=0),AUC=roc_auc_score(1-yte,risk)))
    ax.imshow(cm,cmap='Blues');ax.set(title=name,xticks=[0,1],yticks=[0,1],xlabel='Predit',ylabel='Reel');
    for i in range(2):
        for j in range(2):ax.text(j,i,cm[i,j],ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    RocCurveDisplay.from_predictions(1-yte,risk,name=name,ax=roc)
plt.figure(fig.number);savefig('matrices.png');plt.figure(fig2.number);roc.plot([0,1],[0,1],'--',color='gray');savefig('roc.png')
metrics=pd.DataFrame(metrics);print(metrics.round(3).to_string(index=False));metrics.to_csv(OUT/'comparaison.csv',index=False)
fig,ax=plt.subplots(figsize=(15,7));plot_tree(tree.best_estimator_,feature_names=list(X.columns),class_names=['Non-retour','Retour'],filled=True,rounded=True,max_depth=3,fontsize=7,ax=ax);savefig('arbre.png')
# %% [markdown]
# ## 8. Intégration et plan d'action
# Le score de non-retour est estimé pour les clients du test uniquement (évite les prédictions d'entraînement optimistes). Le produit à pousser vient de la meilleure règle par segment. Les voisins du KNN sont des clients du train : leurs produits peuvent compléter le panier du client cible.
# %%
scored=feat.loc[test,['Segment','Retour']].copy();scored['RisqueArbre']=risks['Arbre'];scored['RisqueKNN']=risks['KNN'];scored['RisquePredit']=(preds['Arbre']==0)
plan=[]
for seg,p in prof.iterrows():
    r=seg_rules[int(seg)]; sub=scored[scored.Segment.eq(seg)]; top=r.iloc[0] if len(r) else None
    plan.append(dict(Segment=int(seg),Profil=noms[seg],Clients=int(p.Clients),Test=int(len(sub)),ARelancer=int(sub.RisquePredit.sum()),PartRisque=float(sub.RisquePredit.mean()),Offre=f'{top.X} + {top.Y}' if top is not None else 'Pas de regle au seuil',Lift=float(top.Lift) if top is not None else None,Action='Relance decouverte / panier groupe' if rank[seg]==1 else 'Offre VIP / relance personnalisee' if rank[seg]==bestk else 'Offre personnalisee'))
plan=pd.DataFrame(plan);print(plan.to_string(index=False));plan.to_csv(OUT/'plan_action.csv',index=False)
model=knn.best_estimator_; q=Xte.iloc[[0]];dist,idx=model[-1].kneighbors(model[0].transform(q));neighbors=Xtr.iloc[idx[0]].index;already=set(avant[avant.CustomerID.eq(q.index[0])].StockCode);rec=avant[avant.CustomerID.isin(neighbors)&~avant.StockCode.isin(already)].groupby('StockCode').CustomerID.nunique().nlargest(5)
print('Client test',q.index[0],'voisins',list(neighbors),'produits proposes',[(labels.get(i,i),int(n)) for i,n in rec.items()])
# Orange : mêmes données et séparation, standardisation ajustée UNIQUEMENT sur train.
orange_scaler=StandardScaler().fit(Xtr)
for name,xx,yy in [('train',Xtr,ytr),('test',Xte,yte)]:
    t=pd.DataFrame(orange_scaler.transform(xx),columns=xx.columns);t['Retour']=yy.map({0:'Non-retour',1:'Retour'}).to_numpy();t.to_csv(f'orange/{name}.csv',index=False)
summary={'raw':len(raw),'clean':len(df),'missing_customer':int(raw.CustomerID.isna().sum()),'clients':int(clients.CustomerID.nunique()),'factures':int(df.InvoiceNo.nunique()),'sales':float(df.Montant.sum()),'basket':float(df.Montant.sum()/df.InvoiceNo.nunique()),'train':len(train),'test':len(test),'cohort':len(feat),'return_rate':float(feat.Retour.mean()),'k':bestk,'silhouette':float(choix.Silhouette.max()),'rules_fr':len(fr),'tree_params':tree.best_params_,'knn_params':knn.best_params_,'metrics':metrics.to_dict('records')}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');scored.to_csv(OUT/'scores_test.csv');print(json.dumps(summary,indent=2))
fig,ax=plt.subplots(1,2,figsize=(10,4));prof.Clients.plot.bar(ax=ax[0],color='#137c8b');ax[0].set(title='Effectifs par segment',ylabel='Clients');plan.set_index('Segment').PartRisque.mul(100).plot.bar(ax=ax[1],color='#da8b30');ax[1].set(title='Clients a relancer (test)',ylabel='%');savefig('dashboard.png')
