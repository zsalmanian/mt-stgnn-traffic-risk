# MT-STGNN: joint flow forecasting + high-risk congested-state prediction (Paper 1)

Data: PEMS04 / PEMS08 (public; e.g. github.com/Davidham3/ASTGCN -> data/).
Place them as data/PEMS04/{pems04.npz,distance.csv} and data/PEMS08/...

```
src/data.py      loading, standard 6:2:2 split, 12->12 windows, risk label (speed < 0.6 x free-flow)
src/models.py    MT-STGNN (+ ablations), LSTM baseline
src/train.py     train/evaluate one model -> results/results.csv
src/onset.py     early-warning (onset) analysis -> results/onset.csv
src/analyze.py   tables.md + figures
run_all.sh       full pipeline
```
Results in this package: 15 epochs, 1 seed, CPU. For a journal submission, train
longer on a GPU (e.g. EPOCHS=100) and with 3+ seeds.

Note on the earlier code: `1_data_preprocessing.py` read pems-4w.csv with sensors
as columns (`df.values[:, :307]`), but in that file rows are sensors and columns are
5-min time steps (8064 = 4 weeks x 288). That dataset also has no sensor graph,
so PEMS04/PEMS08 are used here instead.
