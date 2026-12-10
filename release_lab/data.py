"""One deterministic synthetic population shared by training and monitoring."""
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

SEED = 42
FEATURES = [f"feature_{i}" for i in range(8)]


def dataset():
    X, y = make_classification(n_samples=2400, n_features=8, n_informative=6,
                               n_redundant=0, class_sep=1.2, flip_y=0.03,
                               random_state=SEED)
    return train_test_split(X, y, test_size=0.25, random_state=SEED, stratify=y)


def monitoring_samples(shift=0.0):
    """Use disjoint training and holdout rows; shift the first feature only."""
    train, holdout, _, _ = dataset()
    current = holdout.copy()
    current[:, 0] += shift * np.std(train[:, 0])
    return train, current
