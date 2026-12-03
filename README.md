# Career value of NFL Combine outliers

Santiago Criado, Phu Duong, Sri Indla, and Steven Goetz

COS 424: Reasoning with Data · Princeton University

We study how often NFL Combine outliers are drafted, how early they are picked, and whether they produce more career value than expected for their pick, position, and draft year. [The notebook](nfl_draft_analysis.ipynb) explains the methods and presents the overall results and the comparisons by position and round.

## Reproduce the analysis

Run the following commands from the repository root using Python 3.12.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter execute --timeout=120 nfl_draft_analysis.ipynb
```

The last command runs the notebook and regenerates the tables and figures in `outputs/`. The checked-in notebook includes the results. You can also open it in a notebook editor, select the Python interpreter from `.venv`, and run all cells.

The notebook reads the Combine and Draft Picks tables from the October 2026 [nflverse](https://github.com/nflverse/nflverse-data) snapshot in [`data/raw/`](data/raw/). The reusable analysis code is in [`utils/`](utils/).

Run `python -m utils.prepare` to export the cleaned prospect sample to `data/processed/prospects.csv`.
