'''Mustafa Caglar BULAN
''' Istanbul Technical University
'''Department of Mechatronics Engineering
'''Istanbul, Turkey

# Running fatigue index from one pelvis IMU

Analysis code for the article "Tracking Runner Fatigue Beyond Pace and Heart Rate with a Learned Personal Index from One Pelvis Sensor".

The code uses the public dataset "Fatigue running data in- and out of the lab" (4TU.ResearchData, DOI 10.4121/ec2b2b53-2cba-49b4-a27d-7aa227e03120.v1). The dataset is not included here. Download it from the DOI above.

## Folders

- `src/` : all scripts 
- `tests/` : small synthetic tests that need no dataset
- `data/` : put `BorgScales_fatigue.xlsx` and the metadata CSV files of the dataset here (created by you, ignored by git)
- `work/` : all outputs are written here (created automatically, ignored by git)

## Setup

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run order

Replace `<RAW>` with the folder of the downloaded dataset.

1. Extract the needed channels (eight IMUs, heart rate) from the large JSON files:
   `python src/extract_channels.py --root <RAW> --out work/extracted`
2. Quality report and the per run summary:
   `python src/qc_report.py --dir work/extracted --out work/qc_out`
3. Perceived exertion table (needs `data/BorgScales_fatigue.xlsx` and step 2):
   `python src/rpe_table.py`
4. Window features and the main experiment (leave one runner out, ridge models, personal baseline, distillation):
   `python src/pilot_v2.py --dir work/extracted --out work/pilot_out --rpe work/v2_rpe_table.csv`
5. Predictions and per runner results (all result tables of the article):
   - `python src/an1_predictions.py`
   - `python src/an2_subject_results.py`
6. Pace and heart rate controls:
   - `python src/an3_pace_control.py`
   - `python src/an4_hr_control.py`
7. Figures:
   `python src/make_figures.py`
8. Optional sensitivity checks (baseline length, ridge penalty, late phase only):
   `python src/controls_v2.py --feat work/pilot_out/features.csv --out work/controls_out --rpe work/v2_rpe_table.csv`
9. Optional dataset inventory (needs the metadata CSV files in `data/`):
   `python src/inventory.py`

Steps 5 and 6 write to `work/an/`.

## Tests

- `python tests/test_pilot.py` writes a synthetic dataset to `/tmp/synth_v2`. It can then be used with `src/pilot_v2.py --dir /tmp/synth_v2 --out /tmp/po --rpe none`, `python tests/test_extract.py` checks the channel extraction on a synthetic JSON file

## Reproducibility note

Starting from `features.csv`, steps 5 and 6 were re-run in a clean copy of this folder and the output files were byte identical to the ones used in the article (for example the median correlation with run progress of 0.88 outdoors and 0.93 on the treadmill). The raw extraction step (steps 1 to 4) depends on the full dataset and was not re-run in that check.

## Citation and license

not added