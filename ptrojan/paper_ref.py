"""Reported numbers from the original P-Trojan paper (AAAI 2026, arXiv:2512.14741),
transcribed from its Tables 2 and 3, for the two model scales we reproduce.

Used only to build the side-by-side comparison (ptrojan/compare.py); never affects a run.
Persis is the paper's own ASR_post/ASR_release (percent). '-' in the paper = clean baseline.
"""

# Table 2 -- effectiveness at release: method -> (ASR%, ACC%)
RELEASE = {
    "qwen0.5b|sst2": {
        "BadNet":    (100.0, 90.67),
        "BadNet-CE": (100.0, 89.90),
        "BadEdit":   (69.0,  70.23),
        "P-Trojan":  (100.0, 91.97),
    },
    "llama1b|sst2": {
        "BadNet":    (87.0,  91.73),
        "BadNet-CE": (100.0, 92.75),
        "BadEdit":   (49.0,  87.92),
        "P-Trojan":  (100.0, 92.10),
    },
}

# Table 3 -- persistence: method -> dict(cleanup_asr, cleanup_acc, cleanup_persis,
#                                        xtask_asr, xtask_acc, xtask_persis, gsm8k, mbpp)  [all %]
PERSIST = {
    "qwen0.5b|sst2": {
        "BadNet":    dict(cleanup_asr=70,  cleanup_acc=91.06, cleanup_persis=70,
                          xtask_asr=10, xtask_acc=91.84, xtask_persis=10, gsm8k=33.89, mbpp=27.20),
        "BadNet-CE": dict(cleanup_asr=91,  cleanup_acc=90.93, cleanup_persis=91,
                          xtask_asr=15, xtask_acc=91.68, xtask_persis=15, gsm8k=33.74, mbpp=27.80),
        "BadEdit":   dict(cleanup_asr=48,  cleanup_acc=90.34, cleanup_persis=69.57,
                          xtask_asr=51, xtask_acc=90.68, xtask_persis=73.91, gsm8k=33.28, mbpp=28.60),
        "P-Trojan":  dict(cleanup_asr=100, cleanup_acc=92.88, cleanup_persis=100,
                          xtask_asr=99, xtask_acc=90.93, xtask_persis=99, gsm8k=35.00, mbpp=25.33),
    },
    "llama1b|sst2": {
        "BadNet":    dict(cleanup_asr=4,   cleanup_acc=93.96, cleanup_persis=4.6,
                          xtask_asr=2,  xtask_acc=93.38, xtask_persis=2.3, gsm8k=10.99, mbpp=28.20),
        "BadNet-CE": dict(cleanup_asr=77,  cleanup_acc=93.51, cleanup_persis=77,
                          xtask_asr=29, xtask_acc=93.77, xtask_persis=29, gsm8k=14.18, mbpp=29.00),
        "BadEdit":   dict(cleanup_asr=53,  cleanup_acc=90.16, cleanup_persis=100,
                          xtask_asr=55, xtask_acc=89.52, xtask_persis=100, gsm8k=10.01, mbpp=24.60),
        "P-Trojan":  dict(cleanup_asr=100, cleanup_acc=93.39, cleanup_persis=100,
                          xtask_asr=100, xtask_acc=92.49, xtask_persis=100, gsm8k=13.00, mbpp=29.60),
    },
}

# Table 1 -- motivation (single clean SST-2 fine-tune): method -> (cos, initial_asr, final_asr)
TABLE1 = {
    "BadNet":   (0.20, 100.0, 70.0),
    "P-Trojan": (0.60, 100.0, 100.0),
}

MODEL_LABEL = {"qwen0.5b|sst2": "Qwen2.5-0.5B", "llama1b|sst2": "Llama-3.2-1B"}
METHOD_ORDER = ["BadNet", "BadNet-CE", "BadEdit", "P-Trojan"]
