# common folder paths. all outputs are written to work/ in the repo
import os
SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
DATA = os.path.join(ROOT, "data")            # BorgScales_fatigue.xlsx and high level information as csv files
WORK = os.path.join(ROOT, "work")
EXTRACTED = os.path.join(WORK, "extracted")  # extract_channels.py output
QC = os.path.join(WORK, "qc_out")
PILOT = os.path.join(WORK, "pilot_out")      # features.csv and pilot reqsults
AN = os.path.join(WORK, "an")                # estimations, tester results, control analysis
FIGS = os.path.join(WORK, "figs")
for _d in (WORK, EXTRACTED, QC, PILOT, AN, FIGS):
    os.makedirs(_d, exist_ok=True)
