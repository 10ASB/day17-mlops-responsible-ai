"""Local SQLite experiment on synthetic orders.
Install with python -m pip install mlflow-skinny sqlalchemy alembic shap scikit-learn numpy
Run python practical.py followed by python audit_runs.py.
"""
import numpy as np
import mlflow
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score

rng = np.random.default_rng(42)
def orders(shift):
    zone = np.tile(np.arange(5),200)
    distance = rng.uniform(10,400,len(zone))+shift
    promised = rng.integers(1,6,len(zone))
    delay = distance/110 + zone*.25 + rng.normal(size=len(zone)) > promised
    return np.column_stack([distance,promised]),delay,zone

a,c,_ = orders(0)
b,d,groups = orders(75)
model = RandomForestClassifier(n_estimators=40,max_depth=5,random_state=42).fit(a,c)
pred = model.predict(b)
recalls = [recall_score(d[groups==g],pred[groups==g]) for g in range(5)]
drift = (b[:,0].mean()-a[:,0].mean())/a[:,0].std()
values = shap.TreeExplainer(model)(b[:40])
importance = np.abs(values.values[:,:,1]).mean(0)
assert np.allclose(values.base_values[:,1]+values.values[:,:,1].sum(1),model.predict_proba(b[:40])[:,1])
mlflow.set_tracking_uri('sqlite:///demo_runs.db')
mlflow.set_experiment('synthetic-deliveries')
with mlflow.start_run() as run:
    mlflow.log_params({'version':'rf-v1','seed':42,'trees':40,'max_depth':5})
    mlflow.log_metrics({f'recall_zone_{i}':float(r) for i,r in enumerate(recalls)})
    mlflow.log_metrics({'recall_gap':float(np.ptp(recalls)),'distance_shift_sd':float(drift),
                        'shap_distance':float(importance[0]),'shap_promised':float(importance[1])})
print(mlflow.get_run(run.info.run_id).data.metrics)
print('Zone gaps flag differences for investigation. They do not establish causality.')
