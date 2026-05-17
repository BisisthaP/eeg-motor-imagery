import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mne
from moabb.datasets import BNCI2014001
from moabb.paradigms import MotorImagery

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

#constants for data loading and preprocessing
SUBJECT_ID = 1
EVENTS = ["left_hand", "right_hand"]
FMIN, FMAX = 4.0, 38.0    # bandpass limits (Hz)
TMIN, TMAX = 0.0, 4.0     # epoch window (seconds, post-cue)

#left hand vs right hand motor imagery
