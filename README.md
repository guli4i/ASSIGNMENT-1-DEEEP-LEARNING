# CIC-IDS2017 · Binary intrusion detection

The six numbered Python files are source exports of sequential Colab cells. They share variables and local files. Run the complete notebook `DLC_A1_Tasks_1_6_Colab.ipynb` in a fresh Google Colab session. Do not run each export in a separate process.

## Reproduce

1. Put the original eight-session archive at `MyDrive/DLC_Assignment_1/MachineLearningCSV.zip`. The notebook checks MD5 `4f83860afbf29cac8163854095bf6cf7`. Do not commit the dataset.
2. Open the notebook in Colab. Connect to a fresh runtime, mount Drive and run cells in order. Use the recorded package versions from the final run.
3. Tasks 1–2 audit the data and create stratified 70/15/15 splits. Confirm zero overlap for all three pairs before and after preprocessing. The manifest records zero-based source indices in sorted CSV filename order.
4. Tasks 3–4 tune baselines and train the MLP. Task 5 freezes thresholds on validation and scores clean test once. Task 6 reuses the clean tree scores and fits the naive comparison. Avoid rerunning Task 5.
5. Save the executed notebook with all outputs. Tables and the split manifest are backed up under `MyDrive/DLC_Assignment_1/Results_<timestamp>/`. Raw data, arrays, model checkpoints and per-flow examples must stay out of Git.

## Run record

- NumPy and scikit-learn seed 42. PyTorch seeds 42, 123 and 2026.
- Hardware and available memory: [record actual Colab CPU/GPU and RAM]
- Expected runtime: [record measured elapsed time]
- Environment: [include pinned versions from the actual run]
- Team repository: https://github.com/guli4i/ASSIGNMENT-1-DEEEP-LEARNING
- Individual contributions and permitted AI assistance: see report Appendix B.
