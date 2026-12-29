import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from da4bci import domain_adaptation

# Two simulated sessions: 120 trials, 6 features, two classes of 60 trials.
rng = np.random.default_rng(19)
labels = np.repeat([0, 1], 60)
mixing = rng.normal(size=(6, 6))

def session():
    signal = rng.normal(size=(120, 6))
    signal[:, 0] += 3 * labels
    return signal @ mixing

drift = np.eye(6) + 0.2 * rng.normal(size=(6, 6))
gain = rng.uniform(0.6, 1.6, 6)
source = session()
target = session() @ drift * gain + 1.5 * rng.normal(size=6)
