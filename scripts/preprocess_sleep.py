import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from eeg_cl.data import sleep

if __name__ == "__main__":
    sleep.preprocess(max_subjects=80, workers=2)
