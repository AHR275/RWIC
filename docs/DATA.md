# Dataset and model status

## Candidate dataset

Use the **plastic**, **paper**, **metal**, and **glass** classes from the [TrashNet dataset](https://github.com/garythung/trashnet). Its repository documents six classes and gives counts for each; the selected classes have 482 plastic, 594 paper, 410 metal, and 501 glass images in the classic collection. The authors describe images photographed against a white posterboard in sunlight and/or room lighting, so this is a controlled-background prototype dataset rather than evidence of real-world generalization. The repository points to downloadable archives and asks users to cite the project.

The source repository is marked MIT licensed, but confirm the license terms that apply to the image archive itself before redistributing or including data in a public artifact. Do not commit dataset images. Record the downloaded archive version/date and final verified counts after obtaining it. Dataset source: https://github.com/garythung/trashnet.

The preparation utility expects the selected four classes arranged locally as `data/raw/plastic/`, `data/raw/paper/`, `data/raw/metal/`, and `data/raw/glass/`. When extracting TrashNet, copy or link only those four class folders into that layout; keep `cardboard` and `trash` out of this experiment and do not relabel cardboard as paper. The script does not download data.

## Preparation procedure

1. Obtain the dataset archive from the source linked above after checking the applicable terms.
2. Extract it locally and arrange only `plastic`, `paper`, `metal`, and `glass` class folders under `data/raw/`.
3. Inspect for duplicates, mislabeled files, and image quality. The script can verify image decoding and skip corrupt files.
4. Install the optional data and development dependencies, then run:

   ```bash
   pip install -e ".[dev,data]"
   python scripts/prepare_data.py --data-dir data/raw --output-dir data/splits --seed 42 --check-integrity
   ```

The defaults create a deterministic, stratified 70/15/15 train/validation/test split and CSV manifests with paths relative to the repository. Every class needs at least three readable images. Review printed class counts and open the manifests before training. The seed and split method should be recorded in experiment results. Keep raw dataset images out of Git; `.gitignore` excludes the local `data/` directory. The selected `models/best_model.pt` checkpoint is committed so the Docker and Render deployment images can serve predictions.
