import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score
from da4bci import domain_adaptation

# Session 1 has 60 trials per class. Session 2 has 24 and 96.
rng = np.random.default_rng(5)
labels = np.repeat([0, 1], 60)
target_labels = np.repeat([0, 1], [24, 96])
mixing = rng.normal(size=(6, 6))

def session(classes):
    signal = rng.normal(size=(120, 6))
    signal[:, 0] += 4 * classes
    return signal @ mixing

source = session(labels)
target = session(target_labels) + 1.5 * rng.normal(size=6)
