# Synthetic drift and group fairness audit
# Install: pip install numpy
import numpy as np
rng=np.random.default_rng(42)
reference=rng.normal(0,1,1000)
current=rng.normal(1,1,1000)
shift=abs(current.mean()-reference.mean())/reference.std()
print("Standardized mean shift:",shift)
print("Drift flag:",shift>.5)
groups=np.array(["A"]*4+["B"]*4)
truth=np.array([1,1,0,0,1,1,0,0])
pred=np.array([1,1,0,0,1,0,0,0])
recall={g:pred[(groups==g)&(truth==1)].mean() for g in np.unique(groups)}
print("Group recall:",recall)
assert recall["A"]-recall["B"]==.5
