# STRATA Benchmark Fairness & Universe Coverage Audit

Read-only static audit (zero LLM calls, zero benchmark execution) checking every suite
against the compiled Schema v8 universe.

- **Default loaded modules (`modules/*.json`):** 16 (audio, control_flow, cryptography, cv2, matplotlib, numpy, pandas, pathlib, pillow, pygame, python_core, requests, scipy, seaborn, sklearn, sqlite3)
- **Total compiled morphisms:** 1376
- **Distinct declared carrier symbols:** 306

---

## 1. `internal_full` & `heldout_unseen` (`benchmarks/suites.py`)

- **`internal_full`:** 30 tasks (26 synthesize, 4 refuse) — **0 fairness/missing-resource issue(s)**
- **`heldout_unseen`:** 10 tasks (9 synthesize, 1 refuse) — **0 fairness/missing-resource issue(s)**

---

## 2. `BFCL v3` (Dynamic Per-Task Tool Manifests)

### Split `simple` (cached total: 400)
- **`per_split=40` sample (40):** schema_errors=0, carrier_any_fallbacks=0, enum_loss=0, gt_missing_tool=0, gt_missing_param=0
- **All cached (400):** schema_errors=0, carrier_any_fallbacks=0, enum_loss=0, gt_missing_tool=0, gt_missing_param=0

### Split `multiple` (cached total: 200)
- **`per_split=40` sample (40):** schema_errors=0, carrier_any_fallbacks=0, enum_loss=0, gt_missing_tool=0, gt_missing_param=0
- **All cached (200):** schema_errors=0, carrier_any_fallbacks=0, enum_loss=0, gt_missing_tool=0, gt_missing_param=0

### Split `irrelevance` (cached total: 240)
- **`per_split=40` sample (40):** schema_errors=0, carrier_any_fallbacks=0, enum_loss=0, gt_missing_tool=0, gt_missing_param=0
- **All cached (240):** schema_errors=0, carrier_any_fallbacks=0, enum_loss=0, gt_missing_tool=0, gt_missing_param=0

---

## 3. `DS-1000` (All 1,000 Cached Rows)

- **Default 4 libraries (`Numpy`, `Pandas`, `Matplotlib`, `Sklearn`):** 781 total | **772** `in_domain` (98.8%) | **725** `basis_complete` (92.8%)

| Library | Total | `in_domain` | `basis_complete` | Missing-Mod Tasks | Unparseable Ref |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Matplotlib` | 155 | 155 | 142 | 0 | 0 |
| `Numpy` | 220 | 216 | 195 | 4 | 0 |
| `Pandas` | 291 | 290 | 280 | 1 | 0 |
| `Pytorch` | 68 | 0 | 0 | 68 | 0 |
| `Scipy` | 106 | 106 | 36 | 0 | 0 |
| `Sklearn` | 115 | 111 | 108 | 4 | 0 |
| `Tensorflow` | 45 | 0 | 0 | 45 | 0 |

**Top missing modules across all 1,000 DS-1000 rows:**
`torch` (70), `pytorch` (68), `tensorflow` (47), `xgboost` (2), `gensim` (2), `yaml` (1), `statsmodels` (1), `pandas_datareader` (1)

### Missing APIs/Morphisms inside `in_domain` `Matplotlib` (top 14)
| API Symbol | Tasks Affected | Sample Task IDs |
| :--- | ---: | :--- |
| `set_markerfacecolor` | 2 | `ds1000_matplotlib_529`, `ds1000_matplotlib_596` |
| `set_markeredgecolor` | 2 | `ds1000_matplotlib_530`, `ds1000_matplotlib_531` |
| `set_major_formatter` | 2 | `ds1000_matplotlib_593`, `ds1000_matplotlib_595` |
| `set_label_coords` | 1 | `ds1000_matplotlib_538` |
| `wrap` | 1 | `ds1000_matplotlib_540` |
| `set_label_position` | 1 | `ds1000_matplotlib_564` |
| `ScalarFormatter` | 1 | `ds1000_matplotlib_593` |
| `set_scientific` | 1 | `ds1000_matplotlib_593` |
| `PercentFormatter` | 1 | `ds1000_matplotlib_595` |
| `Circle` | 1 | `ds1000_matplotlib_630` |
| `add_patch` | 1 | `ds1000_matplotlib_630` |
| `matshow` | 1 | `ds1000_matplotlib_649` |
| `table` | 1 | `ds1000_matplotlib_650` |
| `GridSpec` | 1 | `ds1000_matplotlib_665` |

### Missing APIs/Morphisms inside `in_domain` `Numpy` (top 18)
| API Symbol | Tasks Affected | Sample Task IDs |
| :--- | ---: | :--- |
| `in1d` | 4 | `ds1000_numpy_353`, `ds1000_numpy_354`, `ds1000_numpy_442` |
| `rvs` | 3 | `ds1000_numpy_395`, `ds1000_numpy_396`, `ds1000_numpy_397` |
| `simpson` | 2 | `ds1000_numpy_371`, `ds1000_numpy_372` |
| `ttest_ind_from_stats` | 1 | `ds1000_numpy_352` |
| `deepcopy` | 1 | `ds1000_numpy_367` |
| `shuffle` | 1 | `ds1000_numpy_376` |
| `matrix_power` | 1 | `ds1000_numpy_384` |
| `sliding_window_view` | 1 | `ds1000_numpy_386` |
| `matrix` | 1 | `ds1000_numpy_394` |
| `comb` | 1 | `ds1000_numpy_421` |
| `filled` | 1 | `ds1000_numpy_432` |
| `masked_where` | 1 | `ds1000_numpy_432` |
| `f` | 1 | `ds1000_numpy_475` |
| `interp2d` | 1 | `ds1000_numpy_475` |
| `DatetimeIndex` | 1 | `ds1000_numpy_479` |
| `Timestamp` | 1 | `ds1000_numpy_479` |
| `tensordot` | 1 | `ds1000_numpy_485` |
| `minmax_scale` | 1 | `ds1000_numpy_487` |

### Missing APIs/Morphisms inside `in_domain` `Pandas` (top 4)
| API Symbol | Tasks Affected | Sample Task IDs |
| :--- | ---: | :--- |
| `set_levels` | 3 | `ds1000_pandas_91`, `ds1000_pandas_92`, `ds1000_pandas_93` |
| `fromarrays` | 3 | `ds1000_pandas_226`, `ds1000_pandas_227`, `ds1000_pandas_228` |
| `product` | 2 | `ds1000_pandas_151`, `ds1000_pandas_152` |
| `lexsort` | 2 | `ds1000_pandas_173`, `ds1000_pandas_174` |

### Missing APIs/Morphisms inside `in_domain` `Scipy` (top 40)
| API Symbol | Tasks Affected | Sample Task IDs |
| :--- | ---: | :--- |
| `label` | 6 | `ds1000_scipy_737`, `ds1000_scipy_738`, `ds1000_scipy_739` |
| `kstest` | 5 | `ds1000_scipy_728`, `ds1000_scipy_729`, `ds1000_scipy_730` |
| `cKDTree` | 5 | `ds1000_scipy_765`, `ds1000_scipy_766`, `ds1000_scipy_803` |
| `tocsr` | 4 | `ds1000_scipy_731`, `ds1000_scipy_732`, `ds1000_scipy_792` |
| `combinations` | 4 | `ds1000_scipy_749`, `ds1000_scipy_750`, `ds1000_scipy_751` |
| `quad` | 4 | `ds1000_scipy_772`, `ds1000_scipy_773`, `ds1000_scipy_808` |
| `cdf` | 3 | `ds1000_scipy_717`, `ds1000_scipy_718`, `ds1000_scipy_720` |
| `griddata` | 3 | `ds1000_scipy_724`, `ds1000_scipy_725`, `ds1000_scipy_811` |
| `solve_ivp` | 3 | `ds1000_scipy_788`, `ds1000_scipy_789`, `ds1000_scipy_790` |
| `curve_fit` | 2 | `ds1000_scipy_713`, `ds1000_scipy_748` |
| `ks_2samp` | 2 | `ds1000_scipy_714`, `ds1000_scipy_715` |
| `linear_sum_assignment` | 2 | `ds1000_scipy_734`, `ds1000_scipy_735` |
| `eliminate_zeros` | 2 | `ds1000_scipy_736`, `ds1000_scipy_798` |
| `anderson_ksamp` | 2 | `ds1000_scipy_753`, `ds1000_scipy_754` |
| `ranksums` | 2 | `ds1000_scipy_759`, `ds1000_scipy_760` |
| `RectBivariateSpline` | 2 | `ds1000_scipy_763`, `ds1000_scipy_764` |
| `spl` | 2 | `ds1000_scipy_763`, `ds1000_scipy_764` |
| `quadrature` | 2 | `ds1000_scipy_794`, `ds1000_scipy_795` |
| `eqn` | 2 | `ds1000_scipy_806`, `ds1000_scipy_807` |
| `fsolve` | 2 | `ds1000_scipy_806`, `ds1000_scipy_807` |
| `bekkers` | 2 | `ds1000_scipy_808`, `ds1000_scipy_809` |
| `argrelextrema` | 2 | `ds1000_scipy_814`, `ds1000_scipy_815` |
| `ppf` | 1 | `ds1000_scipy_719` |
| `lognorm` | 1 | `ds1000_scipy_720` |
| `diagonal` | 1 | `ds1000_scipy_727` |

### Missing APIs/Morphisms inside `in_domain` `Sklearn` (top 2)
| API Symbol | Tasks Affected | Sample Task IDs |
| :--- | ---: | :--- |
| `cut_tree` | 3 | `ds1000_sklearn_883`, `ds1000_sklearn_884`, `ds1000_sklearn_885` |
| `linkage` | 3 | `ds1000_sklearn_883`, `ds1000_sklearn_884`, `ds1000_sklearn_885` |

---

## 4. `BigCodeBench` (`v0.1.3`, 300 Cached Rows)

- **Total cached:** 300 | **250** `in_domain` (83.3%) | **124** `basis_complete` (41.3%) | unparseable refs: 0

**Top missing modules/libraries across BigCodeBench 300:**
`django` (6), `bs4` (4), `regex` (4), `flask` (4), `nltk` (3), `folium` (3), `psutil` (2), `platform` (2), `wordcloud` (2), `pytz` (2), `statsmodels` (2), `gzip` (2), `geopy` (2), `mechanize` (2), `ftplib` (1), `configparser` (1), `zlib` (1), `wikipedia` (1), `flask_restful` (1), `flask_login` (1), `flask_wtf` (1), `werkzeug` (1), `wtforms` (1), `flask_mail` (1), `threading` (1), `mimetypes` (1), `holidays` (1), `skimage` (1), `uuid` (1), `geopandas` (1), `shapely` (1), `multiprocessing` (1), `turtle` (1), `librosa` (1), `email` (1)

### Missing APIs/Morphisms inside `in_domain` BigCodeBench (top 35)
| API Symbol | Tasks Affected | Sample Task IDs |
| :--- | ---: | :--- |
| `Counter` | 22 | `BigCodeBench/1`, `BigCodeBench/4`, `BigCodeBench/8` |
| `listdir` | 11 | `BigCodeBench/6`, `BigCodeBench/67`, `BigCodeBench/72` |
| `dumps` | 8 | `BigCodeBench/27`, `BigCodeBench/28`, `BigCodeBench/189` |
| `combinations` | 8 | `BigCodeBench/97`, `BigCodeBench/125`, `BigCodeBench/275` |
| `loads` | 7 | `BigCodeBench/172`, `BigCodeBench/178`, `BigCodeBench/202` |
| `itemgetter` | 5 | `BigCodeBench/7`, `BigCodeBench/96`, `BigCodeBench/209` |
| `now` | 5 | `BigCodeBench/12`, `BigCodeBench/27`, `BigCodeBench/61` |
| `makedirs` | 5 | `BigCodeBench/15`, `BigCodeBench/16`, `BigCodeBench/118` |
| `zip_longest` | 5 | `BigCodeBench/22`, `BigCodeBench/23`, `BigCodeBench/248` |
| `timedelta` | 5 | `BigCodeBench/75`, `BigCodeBench/85`, `BigCodeBench/88` |
| `most_common` | 5 | `BigCodeBench/98`, `BigCodeBench/202`, `BigCodeBench/204` |
| `choices` | 4 | `BigCodeBench/1`, `BigCodeBench/22`, `BigCodeBench/87` |
| `defaultdict` | 4 | `BigCodeBench/7`, `BigCodeBench/125`, `BigCodeBench/266` |
| `reader` | 4 | `BigCodeBench/7`, `BigCodeBench/15`, `BigCodeBench/18` |
| `call` | 4 | `BigCodeBench/12`, `BigCodeBench/15`, `BigCodeBench/16` |
| `isfile` | 4 | `BigCodeBench/12`, `BigCodeBench/19`, `BigCodeBench/30` |
| `toordinal` | 4 | `BigCodeBench/104`, `BigCodeBench/105`, `BigCodeBench/106` |
| `search` | 4 | `BigCodeBench/175`, `BigCodeBench/179`, `BigCodeBench/182` |
| `chain` | 3 | `BigCodeBench/8`, `BigCodeBench/10`, `BigCodeBench/11` |
| `writer` | 3 | `BigCodeBench/18`, `BigCodeBench/266`, `BigCodeBench/286` |
| `skew` | 3 | `BigCodeBench/41`, `BigCodeBench/137`, `BigCodeBench/276` |
| `strptime` | 3 | `BigCodeBench/48`, `BigCodeBench/161`, `BigCodeBench/172` |
| `get_xlim` | 3 | `BigCodeBench/94`, `BigCodeBench/217`, `BigCodeBench/239` |
| `random_seed` | 3 | `BigCodeBench/120`, `BigCodeBench/124`, `BigCodeBench/126` |
| `unhexlify` | 3 | `BigCodeBench/130`, `BigCodeBench/131`, `BigCodeBench/132` |
| `IPv4Network` | 3 | `BigCodeBench/144`, `BigCodeBench/145`, `BigCodeBench/146` |
| `writerow` | 3 | `BigCodeBench/145`, `BigCodeBench/266`, `BigCodeBench/286` |
| `bisect_right` | 3 | `BigCodeBench/198`, `BigCodeBench/200`, `BigCodeBench/201` |
| `shuffle` | 2 | `BigCodeBench/0`, `BigCodeBench/18` |
| `getmtime` | 2 | `BigCodeBench/6`, `BigCodeBench/263` |
| `writerows` | 2 | `BigCodeBench/18`, `BigCodeBench/286` |
| `ZipFile` | 2 | `BigCodeBench/19`, `BigCodeBench/211` |
| `basename` | 2 | `BigCodeBench/19`, `BigCodeBench/211` |
| `getsize` | 2 | `BigCodeBench/67`, `BigCodeBench/266` |
| `read_sql_query` | 2 | `BigCodeBench/73`, `BigCodeBench/190` |

### Sample `in_domain` Return Annotations (for carrier review)
- `BigCodeBench/148: -> pd.DataFrame`
- `BigCodeBench/231: -> Axes`

---

## 5. `multilang` (`benchmarks/multilang_tasks.json`)

- **Total:** 17 | **Fair & verified (Profile-0):** 17/17

| Task ID | Language | Expected | Result | Refusal / Error |
| :--- | :--- | :--- | :--- | :--- |
| `rust_vec_slice_sum` | `rust` | `synthesize` | **OK** |  |
| `rust_buf_linear_roundtrip` | `rust` | `synthesize` | **OK** |  |
| `rust_buf_missing_drop_refusal` | `rust` | `refuse` | **OK** | UNCOMPOSABLE_TYPES |
| `rust_closure_double_map` | `rust` | `synthesize` | **OK** |  |
| `rust_type_mismatch_refusal` | `rust` | `refuse` | **OK** | UNCOMPOSABLE_TYPES |
| `html_doc_card` | `html` | `synthesize` | **OK** |  |
| `html_unclosed_doc_refusal` | `html` | `refuse` | **OK** | UNCLOSED_RESOURCE |
| `ts_react_click_component` | `typescript` | `synthesize` | **OK** |  |
| `ts_react_audited_handler` | `typescript` | `synthesize` | **OK** |  |
| `ts_react_ood_refusal` | `typescript` | `refuse` | **OK** | NO_MATCHING_OPERATION |
| `wasm_alloc_compute_free` | `wasm` | `synthesize` | **OK** |  |
| `ifc_secret_declassify_public` | `ifc` | `synthesize` | **OK** |  |
| `ifc_secret_leak_refusal` | `ifc` | `refuse` | **OK** | UNCOMPOSABLE_TYPES |
| `json_config_build_validate` | `json` | `synthesize` | **OK** |  |
| `flutter_scaffold_button` | `dart` | `synthesize` | **OK** |  |
| `rest_authed_get_page` | `openapi` | `synthesize` | **OK** |  |
| `rest_unauth_get_refusal` | `openapi` | `refuse` | **OK** | UNCOMPOSABLE_TYPES |
