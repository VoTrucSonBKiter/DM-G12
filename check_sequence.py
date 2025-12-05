import numpy as np, json
d=np.load('sequences.npz')
X_test=d['X_test']; y_test=d['y_test']
# load norm to inverse and get prev close
norm=json.load(open('norm_params.json'))
features=norm['features']; params=norm['params']; target=norm['target']
def inv(v): p=params[target]; return v*(p['max']-p['min'])+p['min']
# compute real y and prev_close
y_test_real = np.array([inv(float(v)) for v in y_test])
close_idx = features.index('Close') if 'Close' in features else 3
prev_close_real = np.array([inv(float(v)) for v in X_test[:,-1,close_idx]])
y_true_label = (y_test_real > prev_close_real).astype(int)
# load produced confusion if exists
try:
    metrics=json.load(open('results/metrics.json'))
    print('metrics.json ->', metrics)
except Exception:
    pass
print('Test label counts:', np.bincount(y_true_label))
