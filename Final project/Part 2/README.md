# Final project, Part 2: starter kit

Tools for Part 2 of the final project, *Detecting and counting fruits on
trees*. The full description of the task is on the Part 2 page of the Virtual
Campus. Download the train set, `fruits_part2.zip`, from the Virtual
Campus too.

| File | Use |
|---|---|
| `evaluate.py` | Scores a counts file against the true counts, with the official metrics |
| `check_submission.py` | Checks your submission the way we run it, before you submit it |
| `visualize.py` | Draws the annotated fruits, and their 3D centers, over the frames of a sequence |
| `example_submission/` | A minimal submission that follows the rules. Its counter is deliberately naive: it shows the format, not a method |

## Installation

The requirements are the same as in Part 1, so you can keep using that
environment. To create a new one:

```bash
python3.12 -m venv .venv                # Linux and macOS
source .venv/bin/activate
pip install -r requirements.txt
```

```bat
py -3.12 -m venv .venv                  :: Windows
.venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

Score your counts (the whole train set, or some sequences, e.g. a validation split):

```bash
python evaluate.py --gt fruits_part2/train/counts.json --pred counts.json
python evaluate.py --gt fruits_part2/train/counts.json --pred counts.json --sequences 4
```

Look at the ground truth of a sequence:

```bash
python visualize.py --sequence fruits_part2/train/seq_01 --out vis/
python visualize.py --sequence fruits_part2/train/seq_01 --out vis/ --centers --step 10
```

Run the example submission on the train set and score it:

```bash
cd example_submission
pip install -r requirements.txt
python main.py count --input ../fruits_part2/train --output ../counts.json --device cpu
cd ..
python evaluate.py --gt fruits_part2/train/counts.json --pred counts.json
```

Check your submission before submitting it. It installs it in a new virtual
environment and runs it on one sequence of the train set given with `--data`,
then scores it. It does not disable the internet, so make sure yourself that
your program does not download anything: on our machine, it runs without
internet access.

```bash
python check_submission.py team_<name>/ --data fruits_part2/train
python check_submission.py team_<name>/ --data fruits_part2/train --device cpu       # without a GPU
python check_submission.py team_<name>/ --data fruits_part2/train --sequences 1 2 3 4  # the whole train set
```
