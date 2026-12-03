# Dynamic External Benchmark Coverage & Future Domain Expansion Ledger

Computed dynamically against loaded manifests in `modules` (**15 modules**).

- **Loaded modules:** `audio, control_flow, cryptography, cv2, matplotlib, numpy, pandas, pathlib, pillow, pygame, python_core, requests, seaborn, sklearn, sqlite3`
- **Graduation invariant:** Whenever a new `modules/<domain>.json` manifest (with matching `module` / `aliases`) is added, running `--filter-mode in_domain` automatically promotes every deferred task whose missing dependency set becomes empty into the evaluable slice.

## 1. DS-1000 Domain Coverage

- **In-Domain Evaluable:** `742 / 1000` (`74.2%`)
- **Deferred (Missing Domains):** `258 / 1000`

| Library | Total Tasks | In-Domain Tasks | Deferred Tasks | Primary Blocker(s) |
| :--- | ---: | ---: | ---: | :--- |
| `Matplotlib` | 155 | 154 | 1 | `textwrap` |
| `Numpy` | 220 | 202 | 18 | `copy`, `scipy`, `tensorflow`, `torch` |
| `Pandas` | 291 | 282 | 9 | `io`, `itertools`, `math`, `yaml` |
| `Pytorch` | 68 | 0 | 68 | `gensim`, `pytorch`, `torch` |
| `Scipy` | 106 | 0 | 106 | `io`, `itertools`, `math`, `random`, `scipy` |
| `Sklearn` | 115 | 104 | 11 | `pandas_datareader`, `pickle`, `scipy`, `statsmodels`, `xgboost` |
| `Tensorflow` | 45 | 0 | 45 | `tensorflow` |

## 2. BigCodeBench-Instruct Coverage

- **Strictly In-Domain (`libs <= loaded`):** `79 / 300` (`26.3%`)
- **Deferred (Missing Domains):** `221 / 300`

## 3. Future Domain Backlog (Tasks Unlocked Upon Adding `modules/<domain>.json`)

| Missing Domain | Proposed Manifest | DS-1000 Tasks Referencing | BigCodeBench Tasks Referencing | Sample Task IDs |
| :--- | :--- | ---: | ---: | :--- |
| `scipy` | `modules/scipy.json` | 125 | 28 | `row_350`, `row_351`, `BigCodeBench/36`, `BigCodeBench/39` |
| `torch` | `modules/torch.json` | 70 | 0 | `row_377`, `row_378` |
| `pytorch` | `modules/pytorch.json` | 68 | 0 | `row_932`, `row_933` |
| `random` | `modules/random.json` | 3 | 54 | `row_728`, `row_729`, `BigCodeBench/0`, `BigCodeBench/1` |
| `tensorflow` | `modules/tensorflow.json` | 47 | 1 | `row_379`, `row_380`, `BigCodeBench/289` |
| `os` | `modules/os.json` | 0 | 34 | `BigCodeBench/6`, `BigCodeBench/12` |
| `json` | `modules/json.json` | 0 | 32 | `BigCodeBench/12`, `BigCodeBench/25` |
| `collections` | `modules/collections.json` | 0 | 28 | `BigCodeBench/1`, `BigCodeBench/4` |
| `itertools` | `modules/itertools.json` | 6 | 20 | `row_151`, `row_152`, `BigCodeBench/0`, `BigCodeBench/4` |
| `re` | `modules/re.json` | 0 | 21 | `BigCodeBench/6`, `BigCodeBench/30` |
| `math` | `modules/math.json` | 8 | 12 | `row_51`, `row_52`, `BigCodeBench/5`, `BigCodeBench/90` |
| `datetime` | `modules/datetime.json` | 0 | 17 | `BigCodeBench/12`, `BigCodeBench/27` |
| `io` | `modules/io.json` | 8 | 5 | `row_117`, `row_118`, `BigCodeBench/78`, `BigCodeBench/79` |
| `csv` | `modules/csv.json` | 0 | 10 | `BigCodeBench/7`, `BigCodeBench/15` |
| `base64` | `modules/base64.json` | 0 | 9 | `BigCodeBench/24`, `BigCodeBench/25` |
| `statistics` | `modules/statistics.json` | 0 | 9 | `BigCodeBench/2`, `BigCodeBench/10` |
| `subprocess` | `modules/subprocess.json` | 0 | 9 | `BigCodeBench/12`, `BigCodeBench/13` |
| `time` | `modules/time.json` | 0 | 9 | `BigCodeBench/17`, `BigCodeBench/48` |
| `glob` | `modules/glob.json` | 0 | 8 | `BigCodeBench/16`, `BigCodeBench/18` |
| `hashlib` | `modules/hashlib.json` | 0 | 7 | `BigCodeBench/24`, `BigCodeBench/77` |
| `django` | `modules/django.json` | 0 | 6 | `BigCodeBench/76`, `BigCodeBench/77` |
| `string` | `modules/string.json` | 0 | 6 | `BigCodeBench/1`, `BigCodeBench/31` |
| `operator` | `modules/operator.json` | 0 | 5 | `BigCodeBench/7`, `BigCodeBench/96` |
| `ast` | `modules/ast.json` | 0 | 4 | `BigCodeBench/20`, `BigCodeBench/71` |
| `binascii` | `modules/binascii.json` | 0 | 4 | `BigCodeBench/77`, `BigCodeBench/130` |
| `bs4` | `modules/bs4.json` | 0 | 4 | `BigCodeBench/32`, `BigCodeBench/129` |
| `flask` | `modules/flask.json` | 0 | 4 | `BigCodeBench/80`, `BigCodeBench/81` |
| `ipaddress` | `modules/ipaddress.json` | 0 | 4 | `BigCodeBench/144`, `BigCodeBench/145` |
| `regex` | `modules/regex.json` | 0 | 4 | `BigCodeBench/52`, `BigCodeBench/53` |
| `shutil` | `modules/shutil.json` | 0 | 4 | `BigCodeBench/14`, `BigCodeBench/118` |
