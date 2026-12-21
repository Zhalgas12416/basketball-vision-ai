"""Evaluate a frozen CPU role forest on an ordered feature matrix."""

import cv2
import numpy as np


def load_forest(model_yaml):
    storage = cv2.FileStorage(model_yaml, cv2.FileStorage_READ | cv2.FileStorage_MEMORY)
    model = cv2.ml.RTrees_create()
    model.read(storage.root())
    return model


def forest_score(model, x):
    if len(x) == 0:
        return np.empty(0)
    votes = model.getVotes(x.astype(np.float32), 0)
    player = np.flatnonzero(votes[0] == 1).item()
    return votes[1:, player] / votes[1:].sum(axis=1)
