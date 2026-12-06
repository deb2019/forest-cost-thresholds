"""Optional explicit reproduction of uniform bootstrap with weighted tree fitting."""
import numpy as np
from sklearn.tree import DecisionTreeClassifier
class RandomForestClassifier:
 def __init__(self,n_estimators,min_samples_leaf,random_state,n_jobs=1):
  self.seeds=np.random.RandomState(random_state).randint(np.iinfo(np.int32).max,size=n_estimators)
  self.leaf=min_samples_leaf
 def fit(self,X,y,sample_weight):
  self.trees=[]
  for seed in self.seeds:
   i=np.random.RandomState(seed).randint(0,len(y),len(y),dtype=np.int32)
   tree=DecisionTreeClassifier(random_state=seed,min_samples_leaf=self.leaf,max_features='sqrt')
   self.trees.append(tree.fit(X,y,sample_weight=sample_weight*np.bincount(i,minlength=len(y))))
  return self
 def predict_proba(self,X):return np.mean([t.predict_proba(X) for t in self.trees],axis=0)
