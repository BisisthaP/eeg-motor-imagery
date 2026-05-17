import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mne
from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

#constants for data loading and preprocessing
SUBJECT_ID = 1
EVENTS = ["left_hand", "right_hand"]
FMIN, FMAX = 4.0, 38.0    # bandpass limits (Hz)
TMIN, TMAX = 0.0, 4.0     # epoch window (seconds, post-cue)

#left hand vs right hand motor imagery

# 1. Load dataset via MOABB
def load_raw_dataset(subject_id: int = SUBJECT_ID) -> tuple:
    print(f" Loading BNCI2014-001 | Subject {subject_id}")

    # MOABB paradigm handles epoching + class selection in one call
    paradigm = MotorImagery(
        events=EVENTS,
        n_classes=2,
        fmin=FMIN,
        fmax=FMAX,
        tmin=TMIN,
        tmax=TMAX,
        resample=250,          # downsample to 250 Hz for efficiency
    )

    dataset = BNCI2014_001()
    dataset.subject_list = [subject_id]
    #Creates a MotorImagery paradigm object from MOABB.

    # X: (n_trials, n_channels, n_times)
    # labels: string array  e.g. ["left_hand", "right_hand", ...]
    # meta:   DataFrame with run/session info
    X, labels, meta = paradigm.get_data(dataset=dataset, subjects=[subject_id])

    print(f"\n Trials loaded   : {X.shape[0]}")
    print(f"Channels        : {X.shape[1]}")
    print(f"Time points     : {X.shape[2]}")
    print(f"Sampling rate   : 250 Hz (resampled)")
    print(f"Class counts    : { {c: np.sum(labels == c) for c in np.unique(labels)} }")

    return X, labels, meta

def main():
    mne.set_log_level("WARNING")   # suppress MNE's verbose output
    # 1. Load
    X, labels, meta = load_raw_dataset(subject_id=SUBJECT_ID)
    print(X.shape, labels.shape, meta.shape)

if __name__ == "__main__":
    main()