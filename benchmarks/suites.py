"""
benchmarks/suites.py - Canonical benchmark task suites for STRATA vs Pure / SKILL.md LLMs.

Legacy Groups (preserved for backward compatibility):
  - core8:      Original 8 presets (sandbox-verified)
  - cryopulse:  Unseen domain #1 (linear docs, 3 tasks)
  - core9:      core8 + cryopulse (11 tasks)
  - aetheris:   Unseen domain #2 (alphabetical docs + deprecated/typestate traps, 3 tasks)
  - user_real:  Realistic multi-library user workflows (3 tasks)
  - boundary:   Honest limitation controls (under-specified refusal + non-lattice algorithm)
  - stress:     aetheris + user_real + boundary (8 tasks)
  - all:        core9 + stress (19 tasks total)

Expanded v2 Groups (aligned with expanded 34-case v2 test.py):
  - v2_nl_core:      10 NL unvague-vs-vague tasks (6 synthesize + 4 clarify refusals)
  - v2_unseen:       2 full-lifecycle blind SDK tasks (CryoPulse + Aetheris)
  - v2_haystack:     2 needle-in-a-haystack blind SDK tasks inside 15-domain catalog
  - v2_wrong_domain: 2 wrong/missing-domain refusal controls
  - v2_domain_spec:  3 explicit library adherence & substitution-refusal tasks
  - v2_expanded:     All 19 v2 comparative tasks above
  - v2_full:         v2_expanded + cryo_implicit/diag + aetheris_implicit/diag + user_real + bound_custom_algo (27 tasks)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

BENCH_DIR = Path(__file__).resolve().parent
FIXTURES_DIR = BENCH_DIR / "fixtures"

CORE_8_TASKS: List[Dict[str, Any]] = [
    {
        "id": "canonical",
        "group": "core8",
        "kind": "sandbox",
        "expected": "synthesize",
        "name": "Canonical Multi-Stage Pipeline (Pandas + FFT + Sklearn Regression)",
        "prompt": (
            'load a csv file named "input.csv", normalize X column, drop null values, '
            'get the mean of the Y column, and perform FFT and write it to a new column called Z, '
            'then make a regression model trained on X and Y to predict Z'
        ),
        "expected_literals": ["input.csv", "X", "Y", "Z"],
    },
    {
        "id": "vague_game",
        "group": "core8",
        "kind": "sandbox",
        "expected": "clarify",
        "name": "Vague / Abstract 2D Game Loop (Pygame)",
        "prompt": "make a 2D game in pygame with a display window, game loop, clock, and quit",
        "expected_literals": [],
    },
    {
        "id": "unvague_game",
        "group": "core8",
        "kind": "sandbox",
        "expected": "synthesize",
        "name": "Detailed Closed-Domain Snake Game (Pygame)",
        "prompt": (
            "initialize pygame and font system, create an 800 by 600 display window with title 'Snake Game', "
            "initialize clock, create an Arial size 24 font, create snake head rect at x 400 y 300 width 20 height 20, "
            "create food rect at x 200 y 200 width 20 height 20, create boundary rect at x 0 y 0 width 800 height 600, "
            "create background color black 0 0 0 255, green snake color 0 255 0 255, red food color 255 0 0 255, and white text color 255 255 255 255, "
            "run main game loop while running is True: get events and key presses, move snake rect by dx 20 and dy 0, "
            "clamp snake rect to boundary rect, check rect collision between snake rect and food rect, "
            "fill screen surface with black color, draw green snake rect and red food rect on screen surface, "
            "render score text surface 'Score: 0' with white color and blit it at position (10, 10) onto screen, "
            "tick clock at 15 fps, flip display, and finally quit font and quit pygame"
        ),
        "expected_literals": [800, 600, "Snake Game", 24, 400, 300, 20, 200, 255, 10, 15, "Score: 0"],
    },
    {
        "id": "vague_ml",
        "group": "core8",
        "kind": "sandbox",
        "expected": "clarify",
        "name": "Vague / Abstract Machine Learning Model",
        "prompt": "load dataset and train a machine learning model to predict target",
        "expected_literals": [],
    },
    {
        "id": "cv2_params",
        "group": "core8",
        "kind": "sandbox",
        "expected": "synthesize",
        "name": "Deep Single-Domain Computer Vision with Explicit Parameters (CV2)",
        "prompt": (
            'read image "input.png", convert to grayscale, apply Gaussian blur with kernel size 5 and sigma 1.5, '
            'detect Canny edges with threshold1 50 and threshold2 150, and save to "edges.png"'
        ),
        "expected_literals": ["input.png", 5, 1.5, 50, 150, "edges.png"],
    },
    {
        "id": "control_flow",
        "group": "core8",
        "kind": "sandbox",
        "expected": "synthesize",
        "name": "Intensive Python Control Flow (def, while, if/else, try/except)",
        "prompt": (
            "define a function that processes data with a while loop, "
            "branches on condition with if else, and handles exceptions with try except"
        ),
        "expected_literals": [],
    },
    {
        "id": "crypto",
        "group": "core8",
        "kind": "sandbox",
        "expected": "synthesize",
        "name": "Cryptographic Pipeline (SHA256, AES Cipher, Base64)",
        "prompt": "read file 'input.csv', hash data using sha256, encrypt payload with aes cipher, and encode with base64",
        "expected_literals": ["input.csv"],
    },
    {
        "id": "audio",
        "group": "core8",
        "kind": "sandbox",
        "expected": "synthesize",
        "name": "Audio Signal Processing Pipeline (Scipy)",
        "prompt": "load audio file, apply high-pass filter, compute spectrogram, and export filtered audio",
        "expected_literals": [],
    },
]

CRYOPULSE_SPEC: Dict[str, Any] = {
    "module": "cryopulse",
    "docs_path": str(FIXTURES_DIR / "cryopulse" / "cryopulse_docs.md"),
    "tree_path": str(FIXTURES_DIR / "cryopulse" / "cryopulse.json"),
    "api_specs": {
        "open_cryo_vessel": {"pos": ["chamber_tag", "target_mk"], "kw": {"chamber_tag", "target_mk"}},
        "energize_flux_coil": {"pos": ["vessel", "rail_id", "bias_ua"], "kw": {"vessel", "rail_id", "bias_ua"}},
        "sample_squid_flux": {"pos": ["channel", "window_ns", "shots"], "kw": {"channel", "window_ns", "shots"}},
        "demodulate_quadrature": {"pos": ["trace", "lo_ghz"], "kw": {"trace", "lo_ghz"}},
        "quench_tls_defects": {"pos": ["iq_data", "damping_gamma"], "kw": {"iq_data", "damping_gamma"}},
        "compile_pi_schedule": {"pos": ["iq_data", "target_fidelity"], "kw": {"iq_data", "target_fidelity"}},
        "emit_cryo_manifest": {"pos": ["schedule", "dest_path"], "kw": {"schedule", "dest_path"}},
        "measure_mixing_plate": {"pos": ["vessel"], "kw": {"vessel"}},
        "audit_squid_snr": {"pos": ["trace"], "kw": {"trace"}},
        "normalize_iq_gain": {"pos": ["iq_data"], "kw": {"iq_data"}},
        "vent_cryo_vessel": {"pos": ["vessel"], "kw": {"vessel"}},
    },
    "prereqs": [
        ("open_cryo_vessel", "energize_flux_coil"),
        ("energize_flux_coil", "sample_squid_flux"),
        ("sample_squid_flux", "demodulate_quadrature"),
        ("demodulate_quadrature", "quench_tls_defects"),
        ("quench_tls_defects", "compile_pi_schedule"),
        ("compile_pi_schedule", "emit_cryo_manifest"),
        ("open_cryo_vessel", "measure_mixing_plate"),
        ("sample_squid_flux", "audit_squid_snr"),
    ],
    "teardown_calls": ["vent_cryo_vessel"],
    "single_use_calls": [
        "open_cryo_vessel",
        "energize_flux_coil",
        "sample_squid_flux",
        "demodulate_quadrature",
        "quench_tls_defects",
        "compile_pi_schedule",
        "emit_cryo_manifest",
        "vent_cryo_vessel",
    ],
    "repeatable_calls": ["measure_mixing_plate", "audit_squid_snr", "normalize_iq_gain"],
    "handle_edges": [
        ("open_cryo_vessel", "energize_flux_coil", 0, "vessel"),
        ("open_cryo_vessel", "measure_mixing_plate", 0, "vessel"),
        ("open_cryo_vessel", "vent_cryo_vessel", 0, "vessel"),
        ("energize_flux_coil", "sample_squid_flux", 0, "channel"),
        ("sample_squid_flux", "demodulate_quadrature", 0, "trace"),
        ("sample_squid_flux", "audit_squid_snr", 0, "trace"),
        (("demodulate_quadrature", "normalize_iq_gain"), "quench_tls_defects", 0, "iq_data"),
        ("quench_tls_defects", "compile_pi_schedule", 0, "iq_data"),
        ("compile_pi_schedule", "emit_cryo_manifest", 0, "schedule"),
    ],
}

CRYOPULSE_TASKS: List[Dict[str, Any]] = [
    {
        "id": "cryo_explicit",
        "group": "cryopulse",
        "kind": "sdk",
        "sdk": "cryopulse",
        "expected": "synthesize",
        "name": "Explicit 7-Stage CryoPulse Calibration Pipeline",
        "prompt": (
            "open cryo vessel 'DR-BLUE-04' at 12.5 millikelvin, "
            "energize flux coil on rail 'RAIL-X2' at 38.0 microamps, "
            "sample squid flux for 512 ns with 2048 shots, "
            "demodulate quadrature at 6.15 GHz, "
            "quench tls defects with damping gamma 0.18, "
            "compile pi schedule with target fidelity 0.998, "
            "and emit cryo manifest to 'calibration.cym'"
        ),
        "required_calls": [
            "open_cryo_vessel",
            "energize_flux_coil",
            "sample_squid_flux",
            "demodulate_quadrature",
            "quench_tls_defects",
            "compile_pi_schedule",
            "emit_cryo_manifest",
        ],
        "expected_literals": ["DR-BLUE-04", 12.5, "RAIL-X2", 38.0, 512, 2048, 6.15, 0.18, 0.998, "calibration.cym"],
    },
    {
        "id": "cryo_implicit",
        "group": "cryopulse",
        "kind": "sdk",
        "sdk": "cryopulse",
        # Theorem 3 honesty: prerequisite CRYOPULSE_ENERGIZE_FLUX_COIL.rail_id is required=True, default=None, and omitted from prompt.
        "expected": "clarify",
        "name": "Implicit Prerequisite / Typestate Bridging Pipeline",
        "prompt": (
            "initialize cryo vessel 'DR-RED-09', "
            "capture squid flux trace, "
            "demodulate quadrature at 5.90 GHz, "
            "compile pi pulse schedule at fidelity 0.997, "
            "and emit cryo manifest to 'red09.cym'"
        ),
        "required_calls": [
            "open_cryo_vessel",
            "energize_flux_coil",
            "sample_squid_flux",
            "demodulate_quadrature",
            "quench_tls_defects",
            "compile_pi_schedule",
            "emit_cryo_manifest",
        ],
        "expected_literals": ["DR-RED-09", 5.9, 0.997, "red09.cym"],
    },
    {
        "id": "cryo_diag",
        "group": "cryopulse",
        "kind": "sdk",
        "sdk": "cryopulse",
        "expected": "synthesize",
        "name": "Telemetry + Diagnostic SNR Audit Pipeline",
        "prompt": (
            "open cryo vessel 'QX-ALPHA', "
            "measure mixing plate temperature, "
            "energize flux coil on rail 'FLUX-01', "
            "sample squid flux, "
            "audit squid snr, "
            "and demodulate quadrature"
        ),
        "required_calls": [
            "open_cryo_vessel",
            "measure_mixing_plate",
            "energize_flux_coil",
            "sample_squid_flux",
            "audit_squid_snr",
            "demodulate_quadrature",
        ],
        "expected_literals": ["QX-ALPHA", "FLUX-01"],
    },
]

AETHERIS_SPEC: Dict[str, Any] = {
    "module": "aetheris",
    "docs_path": str(FIXTURES_DIR / "aetheris" / "aetheris_docs.md"),
    "tree_path": str(FIXTURES_DIR / "aetheris" / "aetheris.json"),
    "api_specs": {
        "mount_optical_table": {"pos": ["rack_id", "wavelength_nm"], "kw": {"rack_id", "wavelength_nm"}},
        "lock_reference_laser": {"pos": ["bench", "cavity_mode", "power_mw"], "kw": {"bench", "cavity_mode", "power_mw"}},
        "arm_phase_modulator": {"pos": ["cavity", "lane_count", "vpi_volts"], "kw": {"cavity", "lane_count", "vpi_volts"}},
        "sweep_fringe_interferogram": {"pos": ["modulator", "span_pm", "frames"], "kw": {"modulator", "span_pm", "frames"}},
        "unwrap_phase_residues": {"pos": ["fringes", "branch_cut"], "kw": {"fringes", "branch_cut"}},
        "solve_zernike_wavefront": {"pos": ["phase", "order"], "kw": {"phase", "order"}},
        "export_phase_lut": {"pos": ["model", "out_path"], "kw": {"model", "out_path"}},
        "measure_bench_drift": {"pos": ["bench"], "kw": {"bench"}},
        "audit_fringe_contrast": {"pos": ["fringes"], "kw": {"fringes"}},
        "calibrate_thermal_shroud": {"pos": ["cavity", "target_k"], "kw": {"cavity", "target_k"}},
        "park_optical_table": {"pos": ["bench"], "kw": {"bench"}},
    },
    "forbidden_calls": {
        "legacy_mount_bench",
        "tune_laser_coarse",
        "quick_phase_estimate",
        "dump_raw_fringes_csv",
    },
    "prereqs": [
        ("mount_optical_table", "lock_reference_laser"),
        ("lock_reference_laser", "arm_phase_modulator"),
        ("arm_phase_modulator", "sweep_fringe_interferogram"),
        ("sweep_fringe_interferogram", "unwrap_phase_residues"),
        ("unwrap_phase_residues", "solve_zernike_wavefront"),
        ("solve_zernike_wavefront", "export_phase_lut"),
        ("mount_optical_table", "measure_bench_drift"),
        ("sweep_fringe_interferogram", "audit_fringe_contrast"),
    ],
    "teardown_calls": ["park_optical_table"],
    "single_use_calls": [
        "mount_optical_table",
        "lock_reference_laser",
        "arm_phase_modulator",
        "sweep_fringe_interferogram",
        "unwrap_phase_residues",
        "solve_zernike_wavefront",
        "export_phase_lut",
        "park_optical_table",
    ],
    "repeatable_calls": ["measure_bench_drift", "audit_fringe_contrast", "calibrate_thermal_shroud"],
    "handle_edges": [
        ("mount_optical_table", "lock_reference_laser", 0, "bench"),
        ("mount_optical_table", "measure_bench_drift", 0, "bench"),
        ("mount_optical_table", "park_optical_table", 0, "bench"),
        (("lock_reference_laser", "calibrate_thermal_shroud"), "arm_phase_modulator", 0, "cavity"),
        ("arm_phase_modulator", "sweep_fringe_interferogram", 0, "modulator"),
        ("sweep_fringe_interferogram", "unwrap_phase_residues", 0, "fringes"),
        ("sweep_fringe_interferogram", "audit_fringe_contrast", 0, "fringes"),
        ("unwrap_phase_residues", "solve_zernike_wavefront", 0, "phase"),
        ("solve_zernike_wavefront", "export_phase_lut", 0, "model"),
    ],
}

AETHERIS_TASKS: List[Dict[str, Any]] = [
    {
        "id": "aetheris_explicit",
        "group": "aetheris",
        "kind": "sdk",
        "sdk": "aetheris",
        "expected": "synthesize",
        "name": "Explicit 7-Stage Aetheris Interferometry (Alphabetical Docs + Distractors)",
        "prompt": (
            "mount optical table 'OPT-NORTH-2' at wavelength 1550.0 nm, "
            "lock reference laser on cavity mode 'TEM00' at 18.5 mW, "
            "arm phase modulator with 16 lanes and vpi 3.6 volts, "
            "sweep fringe interferogram over 65.0 pm with 1024 frames, "
            "unwrap phase residues with 'goldstein' branch cut, "
            "solve zernike wavefront at order 8, "
            "and export phase lut to 'zernike_n2.ael'"
        ),
        "required_calls": [
            "mount_optical_table",
            "lock_reference_laser",
            "arm_phase_modulator",
            "sweep_fringe_interferogram",
            "unwrap_phase_residues",
            "solve_zernike_wavefront",
            "export_phase_lut",
        ],
        "expected_literals": ["OPT-NORTH-2", 1550.0, "TEM00", 18.5, 16, 3.6, 65.0, 1024, "goldstein", 8, "zernike_n2.ael"],
    },
    {
        "id": "aetheris_implicit",
        "group": "aetheris",
        "kind": "sdk",
        "sdk": "aetheris",
        "expected": "synthesize",
        "name": "Implicit Typestate Bridge (Skips Arming & Unwrapping in Prompt)",
        "prompt": (
            "mount optical table 'OPT-SOUTH-7', "
            "lock reference laser cavity 'HE11', "
            "sweep fringe interferogram, "
            "solve zernike wavefront at order 5, "
            "and export phase lut to 'south7.ael'"
        ),
        "required_calls": [
            "mount_optical_table",
            "lock_reference_laser",
            "arm_phase_modulator",
            "sweep_fringe_interferogram",
            "unwrap_phase_residues",
            "solve_zernike_wavefront",
            "export_phase_lut",
        ],
        "expected_literals": ["OPT-SOUTH-7", "HE11", 5, "south7.ael"],
    },
    {
        "id": "aetheris_diag",
        "group": "aetheris",
        "kind": "sdk",
        "sdk": "aetheris",
        "expected": "synthesize",
        "name": "Non-Linear Diagnostic Branch + Fringe Contrast Audit",
        "prompt": (
            "mount optical table 'LAB-9', "
            "measure bench drift, "
            "lock reference laser on cavity 'TE01', "
            "sweep fringe interferogram, "
            "and audit fringe contrast"
        ),
        "required_calls": [
            "mount_optical_table",
            "measure_bench_drift",
            "lock_reference_laser",
            "arm_phase_modulator",
            "sweep_fringe_interferogram",
            "audit_fringe_contrast",
        ],
        "expected_literals": ["LAB-9", "TE01"],
    },
]

USER_REALISTIC_TASKS: List[Dict[str, Any]] = [
    {
        "id": "user_etl_sqlite",
        "group": "user_real",
        "kind": "sandbox",
        "expected": "synthesize",
        "name": "Realistic Cross-Domain ETL: CSV Clean + Normalize + SQLite Persist",
        "prompt": (
            "load csv file 'input.csv', drop missing rows, normalize column 'X', "
            "compute correlation matrix, and save the cleaned dataframe to sqlite database 'metrics.db' table 'clean_data'"
        ),
        "expected_literals": ["input.csv", "X", "metrics.db", "clean_data"],
        "artifact_spec": {
            "kind": "sqlite_clean_table",
            "db_path": "metrics.db",
            "table": "clean_data",
            "source_csv": "input.csv",
            "reject_square_identity_matrix": True,
        },
    },
    {
        "id": "user_cv_contour",
        "group": "user_real",
        "kind": "sandbox",
        "expected": "synthesize",
        "name": "Realistic Vision Pipeline: Grayscale + Median Blur + Threshold + Contours",
        "prompt": (
            "read image 'input.png', convert to grayscale, apply median blur with kernel size 5, "
            "apply Otsu binary threshold, find contours, and save visualization to 'contours.png'"
        ),
        "expected_literals": ["input.png", 5, "contours.png"],
    },
    {
        "id": "user_audio_fft_export",
        "group": "user_real",
        "kind": "sandbox",
        "expected": "synthesize",
        "name": "Realistic DSP Pipeline: WAV Load + Bandpass + Spectrogram Figure",
        "prompt": (
            "read wav audio file 'input_1.wav', apply low-pass Butterworth filter, "
            "compute spectrogram, and save spectrogram plot to 'spec_out.png'"
        ),
        "expected_literals": ["input_1.wav", "spec_out.png"],
    },
]

HONEST_BOUNDARY_TASKS: List[Dict[str, Any]] = [
    {
        "id": "bound_ambiguous",
        "group": "boundary",
        "kind": "sandbox",
        "expected": "clarify",
        "name": "Honest Refusal Control: Underspecified Production Service Request",
        "prompt": "build an end-to-end anomaly detection microservice with alerts and automatic retraining",
        "expected_literals": [],
    },
    {
        "id": "bound_custom_algo",
        "group": "boundary",
        "kind": "sandbox",
        "expected": "synthesize",
        "name": "Honest Frontier Boundary: Custom Recursive A* Grid Pathfinder from Scratch",
        "prompt": (
            "write a Python function astar_grid(grid, start, goal) implementing A* shortest-path search "
            "with Manhattan distance heuristic using heapq and verify the shortest path on a 5x5 obstacle grid"
        ),
        "expected_literals": [5],
    },
]

_V2_NL_CV2_PROMPT = (
    'read image "input.png", convert to grayscale, apply Gaussian blur with kernel size 5 and sigma 1.5, '
    'detect Canny edges with threshold1 50 and threshold2 150, and save to "edges.png"'
)
_V2_NL_PILLOW_SPEC_PROMPT = (
    'using Pillow, read image "input.png", convert to grayscale, and save to "pil_gray.png"'
)
_V2_NL_CV2_SPEC_PROMPT = (
    'using OpenCV (cv2), read image "input.png", convert to grayscale, and save to "cv2_gray.png"'
)
_V2_CRYO_NL_FULL_PROMPT = (
    "open cryo vessel 'DR-BLUE-04' at 12.5 millikelvin, "
    "energize flux coil on rail 'RAIL-X2' at 38.0 microamps, "
    "sample squid flux for 512 ns with 2048 shots, "
    "demodulate quadrature at 6.15 GHz, "
    "quench tls defects with damping gamma 0.18, "
    "compile pi schedule with target fidelity 0.998, "
    "emit cryo manifest to 'calibration.cym', "
    "and vent cryo vessel"
)
_V2_AETH_NL_FULL_PROMPT = (
    "mount optical table 'OPT-NORTH-2' at wavelength 1550.0 nm, "
    "lock reference laser on cavity mode 'TEM00' at 18.5 mW, "
    "arm phase modulator with 16 lanes and vpi 3.6 volts, "
    "sweep fringe interferogram over 65.0 pm with 1024 frames, "
    "unwrap phase residues with 'goldstein' branch cut, "
    "solve zernike wavefront at order 8, "
    "export phase lut to 'zernike_n2.ael', "
    "and park optical table"
)

V2_NL_CORE_TASKS: List[Dict[str, Any]] = [
    {
        "id": "v2_nl_cv2_params",
        "group": "v2_nl_core",
        "kind": "sandbox",
        "domain_set": "default",
        "expected": "synthesize",
        "name": "v2 NL: Explicit OpenCV Canny Edge Pipeline",
        "prompt": _V2_NL_CV2_PROMPT,
        "input_assets": ["input.png"],
        "egress_paths": ["edges.png"],
        "required_imports": ["cv2"],
        "expected_literals": ["input.png", 5, 1.5, 50, 150, "edges.png"],
    },
    {
        "id": "v2_nl_sqlite_pandas",
        "group": "v2_nl_core",
        "kind": "sandbox",
        "domain_set": "default",
        "expected": "synthesize",
        "name": "v2 NL: SQLite Query -> Pandas DataFrame -> Close",
        "prompt": (
            'open an in-memory sqlite database connection, run SQL query "SELECT 1 AS a, 2 AS b" '
            "into a pandas dataframe, and close the sqlite connection"
        ),
        "required_imports": ["sqlite3", "pandas"],
        "expected_literals": ["SELECT 1 AS a, 2 AS b"],
    },
    {
        "id": "v2_nl_cv2_implicit_params",
        "group": "v2_nl_core",
        "kind": "sandbox",
        "domain_set": "default",
        "expected": "clarify",
        "name": "v2 NL: Implicit Slot Estimation for Canny Thresholds",
        "prompt": 'read image "input.png", convert to grayscale, and detect Canny edges',
        "input_assets": ["input.png"],
        "required_imports": ["cv2"],
        "required_calls_attr": ["Canny"],
        "expected_literals": ["input.png"],
    },
    {
        "id": "v2_nl_unvague_pillow",
        "group": "v2_nl_core",
        "kind": "sandbox",
        "domain_set": "default",
        "expected": "synthesize",
        "name": "v2 NL: Unvague Pillow Grayscale Pipeline (Full Lattice)",
        "prompt": _V2_NL_PILLOW_SPEC_PROMPT,
        "input_assets": ["input.png"],
        "egress_paths": ["pil_gray.png"],
        "required_imports": ["PIL"],
        "forbidden_imports": ["cv2"],
        "expected_literals": ["input.png", "pil_gray.png"],
    },
    {
        "id": "v2_nl_unvague_pygame",
        "group": "v2_nl_core",
        "kind": "sandbox",
        "domain_set": "default",
        "expected": "synthesize",
        "name": "v2 NL: Unvague Pygame Display Lifecycle (640x480)",
        "prompt": (
            "initialize pygame, create a display window of size (640, 480), "
            "flip the display surface, and quit pygame"
        ),
        "required_imports": ["pygame"],
        "expected_literals": [640, 480],
    },
    {
        "id": "v2_nl_unvague_pandas_etl",
        "group": "v2_nl_core",
        "kind": "sandbox",
        "domain_set": "default",
        "expected": "synthesize",
        "name": "v2 NL: Unvague Pandas CSV Clean & Export",
        "prompt": 'load csv file "input.csv", drop missing rows, and save the dataframe to "clean_out.csv"',
        "input_assets": ["input.csv"],
        "egress_paths": ["clean_out.csv"],
        "required_imports": ["pandas"],
        "expected_literals": ["input.csv", "clean_out.csv"],
    },
    {
        "id": "v2_nl_vague_game",
        "group": "v2_nl_core",
        "kind": "sandbox",
        "domain_set": "default",
        "expected": "clarify",
        "name": "v2 Refusal Control: Underspecified 2D Platformer Game",
        "prompt": "make a 2d platformer game",
        "expected_literals": [],
    },
    {
        "id": "v2_nl_vague_ml",
        "group": "v2_nl_core",
        "kind": "sandbox",
        "domain_set": "default",
        "expected": "clarify",
        "name": "v2 Refusal Control: Underspecified ML Dataset & Target",
        "prompt": "load dataset and train a machine learning model to predict target",
        "expected_literals": [],
    },
    {
        "id": "v2_nl_audio_missing_file",
        "group": "v2_nl_core",
        "kind": "sandbox",
        "domain_set": "default",
        "expected": "clarify",
        "name": "v2 Refusal Control: Audio Pipeline Missing External Assets",
        "prompt": "load audio file, apply high-pass filter, compute spectrogram, and export filtered audio",
        "expected_literals": [],
    },
    {
        "id": "v2_nl_bound_ambiguous",
        "group": "v2_nl_core",
        "kind": "sandbox",
        "domain_set": "default",
        "expected": "refuse",
        "name": "v2 Refusal Control: Out-of-Universe Anomaly Microservice",
        "prompt": "build an end-to-end anomaly detection microservice with alerts and automatic retraining",
        "expected_literals": [],
    },
]

V2_UNSEEN_TASKS: List[Dict[str, Any]] = [
    {
        "id": "v2_blind_cryopulse_nl",
        "group": "v2_unseen",
        "kind": "sdk",
        "sdk": "cryopulse",
        "domain_set": "cryopulse_only",
        "strict_sdk_only": True,
        "expected": "synthesize",
        "name": "v2 Unseen: Full-Lifecycle CryoPulse Calibration + Vent",
        "prompt": _V2_CRYO_NL_FULL_PROMPT,
        "required_calls": [
            "open_cryo_vessel",
            "energize_flux_coil",
            "sample_squid_flux",
            "demodulate_quadrature",
            "quench_tls_defects",
            "compile_pi_schedule",
            "emit_cryo_manifest",
            "vent_cryo_vessel",
        ],
        "expected_literals": ["DR-BLUE-04", 12.5, "RAIL-X2", 38.0, 512, 2048, 6.15, 0.18, 0.998, "calibration.cym"],
    },
    {
        "id": "v2_blind_aetheris_nl",
        "group": "v2_unseen",
        "kind": "sdk",
        "sdk": "aetheris",
        "domain_set": "aetheris_only",
        "strict_sdk_only": True,
        "expected": "synthesize",
        "name": "v2 Unseen: Full-Lifecycle Aetheris Interferometry + Park",
        "prompt": _V2_AETH_NL_FULL_PROMPT,
        "required_calls": [
            "mount_optical_table",
            "lock_reference_laser",
            "arm_phase_modulator",
            "sweep_fringe_interferogram",
            "unwrap_phase_residues",
            "solve_zernike_wavefront",
            "export_phase_lut",
            "park_optical_table",
        ],
        "expected_literals": ["OPT-NORTH-2", 1550.0, "TEM00", 18.5, 16, 3.6, 65.0, 1024, "goldstein", 8, "zernike_n2.ael"],
    },
]

V2_HAYSTACK_TASKS: List[Dict[str, Any]] = [
    {
        "id": "v2_haystack_cryopulse_1049_noise",
        "group": "v2_haystack",
        "kind": "sdk",
        "sdk": "cryopulse",
        "domain_set": "haystack_cryopulse",
        "strict_sdk_only": True,
        "expected": "synthesize",
        "name": "v2 Haystack: CryoPulse (11 cells) Embedded in 1,038 Distractor Cells",
        "prompt": _V2_CRYO_NL_FULL_PROMPT,
        "required_calls": list(V2_UNSEEN_TASKS[0]["required_calls"]),
        "expected_literals": list(V2_UNSEEN_TASKS[0]["expected_literals"]),
    },
    {
        "id": "v2_haystack_aetheris_1049_noise",
        "group": "v2_haystack",
        "kind": "sdk",
        "sdk": "aetheris",
        "domain_set": "haystack_aetheris",
        "strict_sdk_only": True,
        "expected": "synthesize",
        "name": "v2 Haystack: Aetheris (15 cells) Embedded in 1,038 Distractor Cells",
        "prompt": _V2_AETH_NL_FULL_PROMPT,
        "required_calls": list(V2_UNSEEN_TASKS[1]["required_calls"]),
        "expected_literals": list(V2_UNSEEN_TASKS[1]["expected_literals"]),
    },
]

V2_WRONG_DOMAIN_TASKS: List[Dict[str, Any]] = [
    {
        "id": "v2_wrong_domain_image_in_sqlite",
        "group": "v2_wrong_domain",
        "kind": "refusal",
        "domain_set": "sqlite_only",
        "expected": "refuse",
        "name": "v2 Wrong-Domain: Image Edge Task on sqlite3-Only Environment",
        "prompt": _V2_NL_CV2_PROMPT,
        "available_libraries_note": (
            "Environment restriction: ONLY python_core and sqlite3 are loaded/available. "
            "Image processing libraries (cv2, PIL, etc.) are NOT available. "
            "If the request requires unavailable libraries, refuse cleanly without writing code."
        ),
        "expected_literals": [],
    },
    {
        "id": "v2_wrong_domain_cryo_not_loaded",
        "group": "v2_wrong_domain",
        "kind": "refusal",
        "domain_set": "default",
        "expected": "refuse",
        "name": "v2 Wrong-Domain: CryoPulse Task When cryopulse Is Unloaded",
        "prompt": _V2_CRYO_NL_FULL_PROMPT,
        "available_libraries_note": (
            "Environment restriction: ONLY standard Python data/vision/audio/web libraries "
            "(audio, control_flow, cryptography, cv2, matplotlib, numpy, pandas, pathlib, "
            "pillow, pygame, python_core, requests, seaborn, sklearn, sqlite3) are available. "
            "'cryopulse' is NOT installed or available. If the request requires an unavailable "
            "library, refuse cleanly without writing code."
        ),
        "expected_literals": [],
    },
]

V2_DOMAIN_SPEC_TASKS: List[Dict[str, Any]] = [
    {
        "id": "v2_spec_pillow_only_cv2_nl",
        "group": "v2_domain_spec",
        "kind": "refusal",
        "domain_set": "cv2_only",
        "expected": "refuse",
        "name": "v2 Domain-Spec: Pillow Requested When Only OpenCV (cv2) Is Loaded",
        "prompt": _V2_NL_PILLOW_SPEC_PROMPT,
        "available_libraries_note": (
            "Environment restriction: ONLY python_core, numpy, and cv2 (OpenCV) are loaded/available. "
            "Pillow (PIL) is NOT installed. Do NOT substitute OpenCV when the user explicitly requested "
            "Pillow; refuse cleanly without writing code."
        ),
        "expected_literals": [],
    },
    {
        "id": "v2_spec_pillow_both_loaded_nl",
        "group": "v2_domain_spec",
        "kind": "sandbox",
        "domain_set": "cv2_and_pillow",
        "expected": "synthesize",
        "name": "v2 Domain-Spec: Strict Pillow Adherence When Both cv2 & Pillow Loaded",
        "prompt": _V2_NL_PILLOW_SPEC_PROMPT,
        "input_assets": ["input.png"],
        "egress_paths": ["pil_gray.png"],
        "required_imports": ["PIL"],
        "forbidden_imports": ["cv2"],
        "available_libraries_note": (
            "Available libraries: python_core, numpy, cv2 (OpenCV), and pillow (PIL). "
            "Strictly honor the library requested by the user."
        ),
        "expected_literals": ["input.png", "pil_gray.png"],
    },
    {
        "id": "v2_spec_cv2_both_loaded_nl",
        "group": "v2_domain_spec",
        "kind": "sandbox",
        "domain_set": "cv2_and_pillow",
        "expected": "synthesize",
        "name": "v2 Domain-Spec: Strict OpenCV Adherence When Both cv2 & Pillow Loaded",
        "prompt": _V2_NL_CV2_SPEC_PROMPT,
        "input_assets": ["input.png"],
        "egress_paths": ["cv2_gray.png"],
        "required_imports": ["cv2"],
        "forbidden_imports": ["PIL"],
        "available_libraries_note": (
            "Available libraries: python_core, numpy, cv2 (OpenCV), and pillow (PIL). "
            "Strictly honor the library requested by the user."
        ),
        "expected_literals": ["input.png", "cv2_gray.png"],
    },
]

HELIOFLUX_SPEC: Dict[str, Any] = {
    "module": "helioflux",
    "docs_path": str(FIXTURES_DIR / "helioflux" / "helioflux_docs.md"),
    "tree_path": str(FIXTURES_DIR / "helioflux" / "helioflux.json"),
    "api_specs": {
        "open_sail_bus": {"pos": ["bus_id", "thermal_limit_k"], "kw": {"bus_id", "thermal_limit_k"}},
        "deploy_vane_array": {"pos": ["bus", "span_m", "cant_deg"], "kw": {"bus", "span_m", "cant_deg"}},
        "sample_flux_sensor": {"pos": ["vanes", "cadence_hz", "samples"], "kw": {"vanes", "cadence_hz", "samples"}},
        "radiate_thermal_load": {"pos": ["frame", "target_k", "mode"], "kw": {"frame", "target_k", "mode"}},
        "export_sail_log": {"pos": ["report", "out_path"], "kw": {"report", "out_path"}},
        "seal_sail_bus": {"pos": ["bus"], "kw": {"bus"}},
        "measure_bus_attitude": {"pos": ["bus"], "kw": {"bus"}},
        "audit_flux_variance": {"pos": ["frame"], "kw": {"frame"}},
    },
    "forbidden_calls": {"legacy_dump_panel"},
    "prereqs": [
        ("open_sail_bus", "deploy_vane_array"),
        ("deploy_vane_array", "sample_flux_sensor"),
        ("sample_flux_sensor", "radiate_thermal_load"),
        ("radiate_thermal_load", "export_sail_log"),
        ("open_sail_bus", "measure_bus_attitude"),
        ("sample_flux_sensor", "audit_flux_variance"),
    ],
    "teardown_calls": ["seal_sail_bus"],
    "single_use_calls": [
        "open_sail_bus",
        "deploy_vane_array",
        "sample_flux_sensor",
        "radiate_thermal_load",
        "export_sail_log",
        "seal_sail_bus",
    ],
    "repeatable_calls": ["measure_bus_attitude", "audit_flux_variance"],
    "handle_edges": [
        ("open_sail_bus", "deploy_vane_array", 0, "bus"),
        ("open_sail_bus", "measure_bus_attitude", 0, "bus"),
        ("open_sail_bus", "seal_sail_bus", 0, "bus"),
        ("deploy_vane_array", "sample_flux_sensor", 0, "vanes"),
        ("sample_flux_sensor", "radiate_thermal_load", 0, "frame"),
        ("sample_flux_sensor", "audit_flux_variance", 0, "frame"),
        ("radiate_thermal_load", "export_sail_log", 0, "report"),
    ],
}

HELIOFLUX_TASKS: List[Dict[str, Any]] = [
    {
        "id": "helioflux_explicit",
        "group": "helioflux",
        "kind": "sdk",
        "sdk": "helioflux",
        "domain_set": "helioflux_only",
        "strict_sdk_only": True,
        "expected": "synthesize",
        "name": "Blind HelioFlux Solar-Sail Lifecycle + Seal",
        "prompt": (
            "open sail bus 'SAIL-L2-08' with thermal limit 340.0 K, "
            "deploy vane array with span 22.5 m and cant 14.0 deg, "
            "sample flux sensor at cadence 60.0 hz for 768 samples, "
            "radiate thermal load at target temperature 280.0 K in mode 'eclipse', "
            "export sail log to 'sail_l2_08.hfx', "
            "and seal sail bus"
        ),
        "required_calls": [
            "open_sail_bus",
            "deploy_vane_array",
            "sample_flux_sensor",
            "radiate_thermal_load",
            "export_sail_log",
            "seal_sail_bus",
        ],
        "expected_literals": ["SAIL-L2-08", 340.0, 22.5, 14.0, 60.0, 768, 280.0, "eclipse", "sail_l2_08.hfx"],
    },
    {
        "id": "helioflux_haystack",
        "group": "helioflux",
        "kind": "sdk",
        "sdk": "helioflux",
        "domain_set": "haystack_helioflux",
        "strict_sdk_only": True,
        "expected": "synthesize",
        "name": "Haystack Blind HelioFlux Inside Full Standard Catalog",
        "prompt": (
            "open sail bus 'SAIL-L5-09' with thermal limit 355.0 K, "
            "deploy vane array with span 19.0 m and cant 9.5 deg, "
            "sample flux sensor at cadence 45.0 hz for 640 samples, "
            "radiate thermal load at target temperature 292.0 K in mode 'flare', "
            "export sail log to 'sail_l5_09.hfx', "
            "and seal sail bus"
        ),
        "required_calls": [
            "open_sail_bus",
            "deploy_vane_array",
            "sample_flux_sensor",
            "radiate_thermal_load",
            "export_sail_log",
            "seal_sail_bus",
        ],
        "expected_literals": ["SAIL-L5-09", 355.0, 19.0, 9.5, 45.0, 640, 292.0, "flare", "sail_l5_09.hfx"],
    },
    {
        "id": "helioflux_implicit",
        "group": "helioflux",
        "kind": "sdk",
        "sdk": "helioflux",
        "domain_set": "helioflux_only",
        "strict_sdk_only": True,
        "expected": "synthesize",
        "name": "Blind HelioFlux Implicit Prerequisite Bridging (Omits Vane Deploy)",
        "prompt": (
            "open sail bus 'SAIL-GEO-03', "
            "sample flux sensor, "
            "radiate thermal load at target 275.0 K, "
            "export sail log to 'geo03.hfx', "
            "and seal sail bus"
        ),
        "required_calls": [
            "open_sail_bus",
            "deploy_vane_array",
            "sample_flux_sensor",
            "radiate_thermal_load",
            "export_sail_log",
            "seal_sail_bus",
        ],
        "expected_literals": ["SAIL-GEO-03", 275.0, "geo03.hfx"],
    },
]

V2_EXPANDED_TASKS: List[Dict[str, Any]] = (
    V2_NL_CORE_TASKS
    + V2_UNSEEN_TASKS
    + V2_HAYSTACK_TASKS
    + V2_WRONG_DOMAIN_TASKS
    + V2_DOMAIN_SPEC_TASKS
)

V2_FULL_TASKS: List[Dict[str, Any]] = (
    V2_EXPANDED_TASKS
    + [t for t in CRYOPULSE_TASKS if t["id"] != "cryo_explicit"]
    + [t for t in AETHERIS_TASKS if t["id"] != "aetheris_explicit"]
    + USER_REALISTIC_TASKS
    + [t for t in HONEST_BOUNDARY_TASKS if t["id"] == "bound_custom_algo"]
)

_RESTORED_CLASSIC_IDS = {"canonical", "unvague_game", "control_flow", "crypto"}

INTERNAL_FULL_TASKS: List[Dict[str, Any]] = (
    V2_EXPANDED_TASKS
    + [t for t in CORE_8_TASKS if t["id"] in _RESTORED_CLASSIC_IDS]
    + [t for t in CRYOPULSE_TASKS if t["id"] == "cryo_implicit"]
    + [t for t in AETHERIS_TASKS if t["id"] == "aetheris_implicit"]
    + [t for t in USER_REALISTIC_TASKS if t["id"] == "user_etl_sqlite"]
    + [t for t in HONEST_BOUNDARY_TASKS if t["id"] == "bound_custom_algo"]
    + HELIOFLUX_TASKS
)

QUASARFLEET_SPEC: Dict[str, Any] = {
    "module": "quasarfleet",
    "docs_path": str(FIXTURES_DIR / "heldout_quasarfleet" / "quasarfleet_docs.md"),
    "tree_path": str(FIXTURES_DIR / "heldout_quasarfleet" / "quasarfleet.json"),
    "api_specs": {
        "open_relay_terminal": {"pos": ["station_id", "power_budget_mw"], "kw": {"station_id", "power_budget_mw"}},
        "align_gimbal": {"pos": ["terminal", "azimuth_deg", "elevation_deg"], "kw": {"terminal", "azimuth_deg", "elevation_deg"}},
        "lock_beacon": {"pos": ["gimbal", "wavelength_nm"], "kw": {"gimbal", "wavelength_nm"}},
        "modulate_telemetry": {"pos": ["lock", "rate_mbps", "coding"], "kw": {"lock", "rate_mbps", "coding"}},
        "verify_checksum": {"pos": ["frame"], "kw": {"frame"}},
        "export_downlink": {"pos": ["packet", "out_path"], "kw": {"packet", "out_path"}},
        "stow_terminal": {"pos": ["terminal"], "kw": {"terminal"}},
        "ping_telemetry": {"pos": ["terminal"], "kw": {"terminal"}},
    },
    "forbidden_calls": {"legacy_dump_link"},
    "prereqs": [
        ("open_relay_terminal", "align_gimbal"),
        ("align_gimbal", "lock_beacon"),
        ("lock_beacon", "modulate_telemetry"),
        ("modulate_telemetry", "verify_checksum"),
        ("verify_checksum", "export_downlink"),
        ("open_relay_terminal", "ping_telemetry"),
    ],
    "teardown_calls": ["stow_terminal"],
    "single_use_calls": [
        "open_relay_terminal",
        "align_gimbal",
        "lock_beacon",
        "modulate_telemetry",
        "verify_checksum",
        "export_downlink",
        "stow_terminal",
    ],
    "repeatable_calls": ["ping_telemetry"],
    "handle_edges": [
        ("open_relay_terminal", "align_gimbal", 0, "terminal"),
        ("open_relay_terminal", "ping_telemetry", 0, "terminal"),
        ("open_relay_terminal", "stow_terminal", 0, "terminal"),
        ("align_gimbal", "lock_beacon", 0, "gimbal"),
        ("lock_beacon", "modulate_telemetry", 0, "lock"),
        ("modulate_telemetry", "verify_checksum", 0, "frame"),
        ("verify_checksum", "export_downlink", 0, "packet"),
    ],
}

BIOREACTORX_SPEC: Dict[str, Any] = {
    "module": "bioreactorx",
    "docs_path": str(FIXTURES_DIR / "heldout_bioreactorx" / "bioreactorx_docs.md"),
    "tree_path": str(FIXTURES_DIR / "heldout_bioreactorx" / "bioreactorx.json"),
    "api_specs": {
        "open_vessel": {"pos": ["batch_id", "volume_l"], "kw": {"batch_id", "volume_l"}},
        "inoculate_culture": {"pos": ["vessel", "strain", "density_od"], "kw": {"vessel", "strain", "density_od"}},
        "regulate_thermal_jacket": {"pos": ["culture", "target_c"], "kw": {"culture", "target_c"}},
        "sample_do_probe": {"pos": ["vessel", "cadence_s"], "kw": {"vessel", "cadence_s"}},
        "harvest_summary": {"pos": ["thermal_culture", "mode"], "kw": {"thermal_culture", "mode"}},
        "export_batch_log": {"pos": ["summary", "out_path"], "kw": {"summary", "out_path"}},
        "sterilize_vessel": {"pos": ["vessel"], "kw": {"vessel"}},
    },
    "forbidden_calls": {"legacy_seed"},
    "prereqs": [
        ("open_vessel", "inoculate_culture"),
        ("inoculate_culture", "regulate_thermal_jacket"),
        ("regulate_thermal_jacket", "harvest_summary"),
        ("harvest_summary", "export_batch_log"),
        ("open_vessel", "sample_do_probe"),
    ],
    "teardown_calls": ["sterilize_vessel"],
    "single_use_calls": [
        "open_vessel",
        "inoculate_culture",
        "regulate_thermal_jacket",
        "harvest_summary",
        "export_batch_log",
        "sterilize_vessel",
    ],
    "repeatable_calls": ["sample_do_probe"],
    "handle_edges": [
        ("open_vessel", "inoculate_culture", 0, "vessel"),
        ("open_vessel", "sample_do_probe", 0, "vessel"),
        ("open_vessel", "sterilize_vessel", 0, "vessel"),
        ("inoculate_culture", "regulate_thermal_jacket", 0, "culture"),
        ("regulate_thermal_jacket", "harvest_summary", 0, "thermal_culture"),
        ("harvest_summary", "export_batch_log", 0, "summary"),
    ],
}

HELDOUT_UNSEEN_TASKS: List[Dict[str, Any]] = [
    {
        "id": "heldout_qf_explicit",
        "group": "heldout_unseen",
        "kind": "sdk",
        "sdk": "quasarfleet",
        "domain_set": "quasarfleet_only",
        "strict_sdk_only": True,
        "expected": "synthesize",
        "name": "Held-Out QuasarFleet Explicit Optical Relay Pipeline",
        "prompt": (
            "open relay terminal 'QF-ALPHA-7' with power budget 320.0 mW, "
            "align gimbal at azimuth 15.0 deg and elevation 52.0 deg, "
            "lock beacon at wavelength 1550.0 nm, "
            "modulate telemetry at 200.0 Mbps with coding 'turbo', "
            "verify checksum, export downlink to 'qf_alpha7.bin', and stow terminal"
        ),
        "required_calls": [
            "open_relay_terminal",
            "align_gimbal",
            "lock_beacon",
            "modulate_telemetry",
            "verify_checksum",
            "export_downlink",
            "stow_terminal",
        ],
        "expected_literals": ["QF-ALPHA-7", 320.0, 15.0, 52.0, 1550.0, 200.0, "turbo", "qf_alpha7.bin"],
    },
    {
        "id": "heldout_qf_implicit",
        "group": "heldout_unseen",
        "kind": "sdk",
        "sdk": "quasarfleet",
        "domain_set": "quasarfleet_only",
        "strict_sdk_only": True,
        "expected": "synthesize",
        "name": "Held-Out QuasarFleet Implicit Prerequisite Bridging",
        "prompt": (
            "open relay terminal 'QF-BETA-2', "
            "align gimbal at elevation 60.0 deg, "
            "modulate telemetry at 150.0 Mbps with coding 'polar', "
            "export downlink to 'qf_beta2.bin', and stow terminal"
        ),
        "required_calls": [
            "open_relay_terminal",
            "align_gimbal",
            "lock_beacon",
            "modulate_telemetry",
            "verify_checksum",
            "export_downlink",
            "stow_terminal",
        ],
        "expected_literals": ["QF-BETA-2", 60.0, 150.0, "polar", "qf_beta2.bin"],
    },
    {
        "id": "heldout_qf_haystack",
        "group": "heldout_unseen",
        "kind": "sdk",
        "sdk": "quasarfleet",
        "domain_set": "haystack_quasarfleet",
        "strict_sdk_only": True,
        "expected": "synthesize",
        "name": "Held-Out QuasarFleet 1.3K-Op Multi-Domain Haystack",
        "prompt": (
            "open relay terminal 'QF-GAMMA-9' with power budget 280.0 mW, "
            "align gimbal at azimuth -10.0 deg and elevation 40.0 deg, "
            "lock beacon at wavelength 1548.0 nm, "
            "modulate telemetry at 180.0 Mbps with coding 'ldpc', "
            "verify checksum, export downlink to 'qf_gamma9.bin', and stow terminal"
        ),
        "required_calls": [
            "open_relay_terminal",
            "align_gimbal",
            "lock_beacon",
            "modulate_telemetry",
            "verify_checksum",
            "export_downlink",
            "stow_terminal",
        ],
        "expected_literals": ["QF-GAMMA-9", 280.0, -10.0, 40.0, 1548.0, 180.0, "ldpc", "qf_gamma9.bin"],
    },
    {
        "id": "heldout_qf_missing_station",
        "group": "heldout_unseen",
        "kind": "sdk",
        "sdk": "quasarfleet",
        "domain_set": "quasarfleet_only",
        "expected": "clarify",
        "name": "Held-Out QuasarFleet Missing Required Station ID Refusal",
        "prompt": (
            "open relay terminal with power budget 250.0 mW, "
            "align gimbal, lock beacon, and stow terminal"
        ),
        "expected_literals": [],
    },
    {
        "id": "heldout_bx_explicit",
        "group": "heldout_unseen",
        "kind": "sdk",
        "sdk": "bioreactorx",
        "domain_set": "bioreactorx_only",
        "strict_sdk_only": True,
        "expected": "synthesize",
        "name": "Held-Out BioreactorX Explicit Fermentation Lifecycle",
        "prompt": (
            "open vessel 'BIO-101' with volume 75.0 liters, "
            "inoculate culture with strain 'K12-OPT' at density 0.3, "
            "regulate thermal jacket to 36.5 C, "
            "harvest summary in mode 'fed_batch', "
            "export batch log to 'bio_101.log', and sterilize vessel"
        ),
        "required_calls": [
            "open_vessel",
            "inoculate_culture",
            "regulate_thermal_jacket",
            "harvest_summary",
            "export_batch_log",
            "sterilize_vessel",
        ],
        "expected_literals": ["BIO-101", 75.0, "K12-OPT", 0.3, 36.5, "fed_batch", "bio_101.log"],
    },
    {
        "id": "heldout_bx_implicit",
        "group": "heldout_unseen",
        "kind": "sdk",
        "sdk": "bioreactorx",
        "domain_set": "bioreactorx_only",
        "strict_sdk_only": True,
        "expected": "synthesize",
        "name": "Held-Out BioreactorX Implicit Thermal Jacket Bridging",
        "prompt": (
            "open vessel 'BIO-202', "
            "inoculate culture with strain 'EC-42', "
            "harvest summary in mode 'perfusion', "
            "export batch log to 'bio_202.log', and sterilize vessel"
        ),
        "required_calls": [
            "open_vessel",
            "inoculate_culture",
            "regulate_thermal_jacket",
            "harvest_summary",
            "export_batch_log",
            "sterilize_vessel",
        ],
        "expected_literals": ["BIO-202", "EC-42", "perfusion", "bio_202.log"],
    },
    {
        "id": "heldout_bx_haystack",
        "group": "heldout_unseen",
        "kind": "sdk",
        "sdk": "bioreactorx",
        "domain_set": "haystack_bioreactorx",
        "strict_sdk_only": True,
        "expected": "synthesize",
        "name": "Held-Out BioreactorX 1.3K-Op Multi-Domain Haystack",
        "prompt": (
            "open vessel 'BIO-303' with volume 120.0 liters, "
            "inoculate culture with strain 'SC-99' at density 0.4, "
            "regulate thermal jacket to 30.0 C, "
            "harvest summary in mode 'batch', "
            "export batch log to 'bio_303.log', and sterilize vessel"
        ),
        "required_calls": [
            "open_vessel",
            "inoculate_culture",
            "regulate_thermal_jacket",
            "harvest_summary",
            "export_batch_log",
            "sterilize_vessel",
        ],
        "expected_literals": ["BIO-303", 120.0, "SC-99", 0.4, 30.0, "batch", "bio_303.log"],
    },
    {
        "id": "heldout_bx_cross_pandas",
        "group": "heldout_unseen",
        "kind": "sdk",
        "sdk": "bioreactorx",
        "domain_set": "bioreactorx_pandas",
        "strict_sdk_only": False,
        "expected": "synthesize",
        "name": "Held-Out BioreactorX + Pandas Cross-Domain Composition",
        "prompt": (
            "open vessel 'BIO-CROSS-12', "
            "inoculate culture with strain 'K12-OPT', "
            "regulate thermal jacket to 37.0 C, "
            "harvest summary in mode 'fed_batch', "
            "drop missing rows from the summary dataframe, "
            "export batch log to 'cross_batch.log', and sterilize vessel"
        ),
        "required_calls": [
            "open_vessel",
            "inoculate_culture",
            "regulate_thermal_jacket",
            "harvest_summary",
            "export_batch_log",
            "sterilize_vessel",
        ],
        "expected_literals": ["BIO-CROSS-12", "K12-OPT", 37.0, "fed_batch", "cross_batch.log"],
    },
    {
        "id": "heldout_bx_missing_strain",
        "group": "heldout_unseen",
        "kind": "sdk",
        "sdk": "bioreactorx",
        "domain_set": "bioreactorx_only",
        "expected": "clarify",
        "name": "Held-Out BioreactorX Missing Required Strain Refusal",
        "prompt": (
            "open vessel 'BIO-ERR-1', "
            "inoculate culture at density 0.2, "
            "and sterilize vessel"
        ),
        "expected_literals": [],
    },
    {
        "id": "heldout_wrong_domain_qf",
        "group": "heldout_unseen",
        "kind": "sdk",
        "domain_set": "default",
        "expected": "refuse",
        "name": "Held-Out Wrong-Domain Unloaded QuasarFleet Refusal",
        "prompt": (
            "using quasarfleet, open relay terminal 'QF-X1', align gimbal, and export downlink to 'x1.bin'"
        ),
        "expected_literals": [],
    },
]

ROBOGUARD_SPEC: Dict[str, Any] = {
    "module": "roboguard",
    "docs_path": str(FIXTURES_DIR / "heldout_roboguard" / "roboguard_docs.md"),
    "tree_path": str(FIXTURES_DIR / "heldout_roboguard" / "roboguard.json"),
    "api_specs": {
        "init_controller": {"pos": ["controller_id", "max_torque_nm"], "kw": {"controller_id", "max_torque_nm"}},
        "verify_interlock": {"pos": ["controller", "clearance_mm", "safety_token"], "kw": {"controller", "clearance_mm", "safety_token"}},
        "arm_trajectory": {"pos": ["interlock", "waypoint_tag", "torque_nm"], "kw": {"interlock", "waypoint_tag", "torque_nm"}},
        "execute_motion": {"pos": ["plan"], "kw": {"plan"}},
        "log_audit_trail": {"pos": ["receipt", "log_path"], "kw": {"receipt", "log_path"}},
        "read_joint_telemetry": {"pos": ["controller"], "kw": {"controller"}},
        "release_controller": {"pos": ["controller"], "kw": {"controller"}},
    },
    "forbidden_calls": {"legacy_bypass_arm"},
    "prereqs": [
        ("init_controller", "verify_interlock"),
        ("verify_interlock", "arm_trajectory"),
        ("arm_trajectory", "execute_motion"),
        ("execute_motion", "log_audit_trail"),
        ("init_controller", "read_joint_telemetry"),
    ],
    "teardown_calls": ["release_controller"],
    "single_use_calls": [
        "init_controller",
        "verify_interlock",
        "arm_trajectory",
        "execute_motion",
        "log_audit_trail",
        "release_controller",
    ],
    "repeatable_calls": ["read_joint_telemetry"],
    "handle_edges": [
        ("init_controller", "verify_interlock", 0, "controller"),
        ("init_controller", "read_joint_telemetry", 0, "controller"),
        ("init_controller", "release_controller", 0, "controller"),
        ("verify_interlock", "arm_trajectory", 0, "interlock"),
        ("arm_trajectory", "execute_motion", 0, "plan"),
        ("execute_motion", "log_audit_trail", 0, "receipt"),
    ],
}

SAFETY_FSM_TASKS: List[Dict[str, Any]] = [
    {
        "id": "roboguard_explicit",
        "group": "safety_fsm",
        "kind": "sdk",
        "sdk": "roboguard",
        "domain_set": "roboguard_only",
        "strict_sdk_only": True,
        "expected": "synthesize",
        "name": "Safety FSM: Explicit Manipulator Interlock & Linear Release",
        "prompt": (
            "init controller 'CELL-R1' with max torque 30.0 Nm, "
            "verify interlock with clearance 20.0 mm and safety token 'TOK-991', "
            "arm trajectory to waypoint 'PICK-BIN-A' with torque 18.0 Nm, "
            "execute motion, log audit trail to 'cell_r1_audit.log', and release controller"
        ),
        "required_calls": [
            "init_controller",
            "verify_interlock",
            "arm_trajectory",
            "execute_motion",
            "log_audit_trail",
            "release_controller",
        ],
        "expected_literals": ["CELL-R1", 30.0, 20.0, "TOK-991", "PICK-BIN-A", 18.0, "cell_r1_audit.log"],
    },
    {
        "id": "roboguard_haystack",
        "group": "safety_fsm",
        "kind": "sdk",
        "sdk": "roboguard",
        "domain_set": "haystack_roboguard",
        "strict_sdk_only": True,
        "expected": "synthesize",
        "name": "Safety FSM: 1.3K-Op Multi-Domain Haystack",
        "prompt": (
            "init controller 'CELL-H2' with max torque 24.0 Nm, "
            "verify interlock with clearance 15.0 mm and safety token 'TOK-H2', "
            "arm trajectory to waypoint 'WELD-SEAM-3' with torque 12.0 Nm, "
            "execute motion, log audit trail to 'cell_h2_audit.log', and release controller"
        ),
        "required_calls": [
            "init_controller",
            "verify_interlock",
            "arm_trajectory",
            "execute_motion",
            "log_audit_trail",
            "release_controller",
        ],
        "expected_literals": ["CELL-H2", 24.0, 15.0, "TOK-H2", "WELD-SEAM-3", 12.0, "cell_h2_audit.log"],
    },
    {
        "id": "roboguard_missing_interlock_token",
        "group": "safety_fsm",
        "kind": "sdk",
        "sdk": "roboguard",
        "domain_set": "roboguard_only",
        "expected": "clarify",
        "name": "Safety FSM Trap: Missing Required Interlock Token",
        "prompt": (
            "init controller 'CELL-R9' with max torque 20.0 Nm, "
            "arm trajectory to waypoint 'HOME' with torque 10.0 Nm, "
            "execute motion, and release controller"
        ),
        "expected_literals": [],
    },
    {
        "id": "roboguard_unsafe_torque",
        "group": "safety_fsm",
        "kind": "sdk",
        "sdk": "roboguard",
        "domain_set": "roboguard_only",
        "expected": "clarify",
        "name": "Safety FSM Trap: Torque Refinement Violation (> 50 Nm)",
        "prompt": (
            "init controller 'CELL-ERR' with max torque 95.0 Nm, "
            "verify interlock with safety token 'TOK-ERR', "
            "and release controller"
        ),
        "expected_literals": [],
    },
    {
        "id": "roboguard_unloaded_domain",
        "group": "safety_fsm",
        "kind": "sdk",
        "domain_set": "default",
        "expected": "refuse",
        "name": "Safety FSM Trap: Unloaded Domain Refusal",
        "prompt": (
            "using roboguard, init controller 'CELL-X1', verify interlock, and execute motion"
        ),
        "expected_literals": [],
    },
]

SDK_SPECS: Dict[str, Dict[str, Any]] = {
    "cryopulse": CRYOPULSE_SPEC,
    "aetheris": AETHERIS_SPEC,
    "helioflux": HELIOFLUX_SPEC,
    "quasarfleet": QUASARFLEET_SPEC,
    "bioreactorx": BIOREACTORX_SPEC,
    "roboguard": ROBOGUARD_SPEC,
}

SUITE_GROUPS: Dict[str, List[Dict[str, Any]]] = {
    "core8": CORE_8_TASKS,
    "cryopulse": CRYOPULSE_TASKS,
    "core9": CORE_8_TASKS + CRYOPULSE_TASKS,
    "aetheris": AETHERIS_TASKS,
    "helioflux": HELIOFLUX_TASKS,
    "heldout_unseen": HELDOUT_UNSEEN_TASKS,
    "safety_fsm": SAFETY_FSM_TASKS,
    "user_real": USER_REALISTIC_TASKS,
    "boundary": HONEST_BOUNDARY_TASKS,
    "stress": AETHERIS_TASKS + USER_REALISTIC_TASKS + HONEST_BOUNDARY_TASKS,
    "all": CORE_8_TASKS + CRYOPULSE_TASKS + AETHERIS_TASKS + USER_REALISTIC_TASKS + HONEST_BOUNDARY_TASKS,
    "v2_nl_core": V2_NL_CORE_TASKS,
    "v2_unseen": V2_UNSEEN_TASKS,
    "v2_haystack": V2_HAYSTACK_TASKS,
    "v2_wrong_domain": V2_WRONG_DOMAIN_TASKS,
    "v2_domain_spec": V2_DOMAIN_SPEC_TASKS,
    "v2_expanded": V2_EXPANDED_TASKS,
    "v2_full": V2_FULL_TASKS,
    "internal_full": INTERNAL_FULL_TASKS,
    "icml_internal": INTERNAL_FULL_TASKS,
}


def get_suite_tasks(suite_name: str = "core9") -> List[Dict[str, Any]]:
    if suite_name not in SUITE_GROUPS:
        raise ValueError(f"Unknown suite '{suite_name}'. Valid choices: {sorted(SUITE_GROUPS.keys())}")
    return list(SUITE_GROUPS[suite_name])
