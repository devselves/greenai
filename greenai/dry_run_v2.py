# %% [markdown]
# # Green AI dry run v2: same 4 runs, fairer measurement
#
# Changes from `Dry_Run.ipynb`:
# - Epoch 1 (graph tracing/compile, cuDNN autotune, plus one real epoch) is measured separately
#   from epochs 2..N. Part of that overhead is paid on every run; the rest only the first time a
#   model/precision is seen in the process. Splitting it out stops it dominating the comparison.
# - 3 seeds per run, run order rotated per seed.
# - Average GPU power derived from GPU energy / duration.
# - codecarbon pinned.
# Training itself is unchanged: the measurement is a passive callback.

# %%
!pip install -q codecarbon==3.3.3 2>&1 | tail -3
import json, dataclasses
import keras, numpy as np, pandas as pd, tensorflow as tf, codecarbon
from codecarbon import OfflineEmissionsTracker
from keras import layers
print("keras", keras.__version__, "| tf", tf.__version__, "| codecarbon", codecarbon.__version__)

# Fashion-MNIST: same subset as v1
(x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
x_train = x_train[:20000, ..., None].astype("float32") / 255.0
y_train = y_train[:20000]
x_test = x_test[:5000, ..., None].astype("float32") / 255.0
y_test = y_test[:5000]
print(x_train.shape, x_test.shape)

# %%
def cnn(widths):
    model = keras.Sequential([keras.Input((28, 28, 1))])
    for f in widths:
        model.add(layers.Conv2D(f, 3, padding="same", activation="relu"))
        model.add(layers.BatchNormalization())
        model.add(layers.Conv2D(f, 3, padding="same", activation="relu"))
        model.add(layers.MaxPooling2D())
    model.add(layers.GlobalAveragePooling2D())
    # float32 output layer keeps mixed precision numerically stable
    model.add(layers.Dense(10, activation="softmax", dtype="float32"))
    return model

big   = lambda: cnn([64, 128, 256])
small = lambda: cnn([16, 32, 64])

# %%
results = []

def make_tracker(name):
    return OfflineEmissionsTracker(
        country_iso_code="MYS", force_carbon_intensity_g_co2e_kwh=740,
        project_name=name, measure_power_secs=1, log_level="error",
        save_to_file=False)


class SplitTracker(keras.callbacks.Callback):
    """Measures epoch 1 and epochs 2..N with two sequential trackers.

    Passive: it never touches weights or optimizer state, so accuracy is
    unaffected. Both trackers are built before fit() so their set-up cost
    stays outside training.
    """

    def __init__(self, name):
        super().__init__()
        self.t_first = make_tracker(name + "_ep1")
        self.t_rest = make_tracker(name + "_rest")
        self.first = self.rest = None

    def on_train_begin(self, logs=None):
        self.t_first.start()

    def on_epoch_end(self, epoch, logs=None):
        if epoch == 0:
            self.t_first.stop()
            self.first = self.t_first.final_emissions_data
            self.t_rest.start()

    def on_train_end(self, logs=None):
        if self.first is None:
            self.t_first.stop()
            self.first = self.t_first.final_emissions_data
        else:
            self.t_rest.stop()
            self.rest = self.t_rest.final_emissions_data


def run_experiment(name, build_model, seed, epochs=15, patience=None,
                   mixed=False, batch_size=128):
    keras.mixed_precision.set_global_policy("mixed_float16" if mixed else "float32")
    keras.utils.set_random_seed(seed)
    model = build_model()
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    split = SplitTracker(f"{name}_s{seed}")
    callbacks = [split]  # first, so it stops before EarlyStopping restores weights
    if patience:
        callbacks.append(keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=patience, restore_best_weights=True))
    hist = model.fit(x_train, y_train, epochs=epochs, batch_size=batch_size,
                     validation_split=0.1, callbacks=callbacks, verbose=0)
    run_experiment.last = split
    n = len(hist.history["loss"])
    acc = model.evaluate(x_test, y_test, verbose=0)[1]
    f, r = split.first, split.rest
    wh = lambda d: d.energy_consumed * 1000
    row = {
        "run": name, "seed": seed, "epochs": n, "test_acc": round(float(acc), 4),
        "total_s": round(f.duration + r.duration, 1),
        "total_Wh": round(wh(f) + wh(r), 3),
        "ep1_s": round(f.duration, 1),
        "ep1_Wh": round(wh(f), 3),
        "steady_s": round(r.duration, 1),
        "steady_Wh": round(wh(r), 3),
        "steady_gpu_Wh": round(r.gpu_energy * 1000, 3),
        "steady_cpu_Wh": round(r.cpu_energy * 1000, 3),
        "steady_ram_Wh": round(r.ram_energy * 1000, 3),
        # mean GPU power from the NVML energy counter (trusted) vs codecarbon's own field
        "steady_avg_gpu_W": round(r.gpu_energy * 3.6e6 / r.duration, 1),
        "steady_gpu_W_field": round(r.gpu_power, 1),
        # per-epoch efficiency: the like-for-like comparison of the knobs
        "steady_Wh_per_epoch": round(wh(r) / (n - 1), 4),
        # ESTIMATE: steady rate x this run's OWN epoch count (C keeps its early-stopped n).
        # Excludes ALL epoch-1 overhead, part of which every real run also pays, so it
        # flatters fast configs; compare with total_Wh from warm runs (seed >= 1).
        "est_full_Wh": round(wh(r) * n / (n - 1), 3),
        "est_full_gCO2e": round(r.emissions * 1000 * n / (n - 1), 3),
    }
    results.append(row)
    print(json.dumps(row))
    return row


# Warm-up: untracked, so CUDA context start-up doesn't land on the first run
warm = small()
warm.compile(optimizer="adam", loss="sparse_categorical_crossentropy")
warm.fit(x_train[:2000], y_train[:2000], epochs=1, verbose=0)
print("Ready")

# %%
# Smoke test: validates the harness, not part of the comparison
run_experiment("smoke", small, seed=0, epochs=3)
d = run_experiment.last.rest
print({k: v for k, v in dataclasses.asdict(d).items() if isinstance(v, (int, float))})
results.clear()

# %%
# The sweep: 4 configs x 3 seeds, order rotated per seed
CONFIGS = {
    "A_baseline":        dict(build_model=big),
    "B_small_model":     dict(build_model=small),
    "C_early_stopping":  dict(build_model=big, patience=2),
    "D_mixed_precision": dict(build_model=big, mixed=True),
}
ORDER = list(CONFIGS)
SCHEDULE = [(ORDER[(s + k) % 4], s) for s in range(3) for k in range(4)]
print(SCHEDULE)

# %%
# Round 2: E = small model + mixed precision (seeds 0-5), plus seeds 3-5 of B and D.
# Each round: one extra E seed, then E/B/D rotated, so no config always runs first.
CONFIGS["E_small_mixed"] = dict(build_model=small, mixed=True)
TRIO = ["E_small_mixed", "B_small_model", "D_mixed_precision"]
ROUND2 = [x for k in range(3)
          for x in [("E_small_mixed", k)] + [(TRIO[(j + k) % 3], 3 + k) for j in range(3)]]
SCHEDULE = SCHEDULE[:12] + ROUND2
print(len(results), "results in memory |", ROUND2)

# %%
# Round 3: F = E + keep the best epoch (6 seeds, same seeds as E so the comparison is paired).
# patience=15 never stops a 15-epoch run; Keras 3 restores best val_accuracy weights at train
# end regardless (EarlyStopping.on_train_end). Selection uses the validation split, not test.
CONFIGS["F_small_mixed_best"] = dict(build_model=small, mixed=True, patience=15)
ROUND3 = [("F_small_mixed_best", s) for s in range(6)]
SCHEDULE = SCHEDULE[:24] + ROUND3
print(len(results), "results in memory |", ROUND3)

# %%
# Run this cell once per run: it does the next unfinished run (safe to re-run after a failure)
done = {(r["run"], r["seed"]) for r in results}
todo = [(n, s) for n, s in SCHEDULE if (n, s) not in done]
print(f"{len(done)} done, {len(todo)} left")
if todo:
    name, seed = todo[0]
    run_experiment(name, seed=seed, **CONFIGS[name])

# %%
# Summary: mean ± sd over 3 seeds, plus the per-seed rows (order effects stay visible)
df = pd.DataFrame(results)
agg = df.groupby("run").agg(
    acc=("test_acc", "mean"), acc_sd=("test_acc", "std"),
    Wh_per_epoch=("steady_Wh_per_epoch", "mean"),
    est_full_Wh=("est_full_Wh", "mean"), est_full_sd=("est_full_Wh", "std"),
    raw_total_Wh=("total_Wh", "mean"), raw_total_sd=("total_Wh", "std"),
)
base = agg.loc["A_baseline"]
agg["saved_per_epoch_%"] = (100 * (1 - agg.Wh_per_epoch / base.Wh_per_epoch)).round(0)
agg["saved_est_full_%"] = (100 * (1 - agg.est_full_Wh / base.est_full_Wh)).round(0)
print(agg.round(3).to_string())
print()
print(df[["run", "seed", "epochs", "test_acc", "ep1_s", "steady_Wh_per_epoch",
          "est_full_Wh"]].to_string(index=False))

# %%
# Comparison table (v1 style) from measured whole-run totals.
# Excluded from the energy means: runs whose epoch 1 paid the first-time setup
# (ep1 > 2x that config's median) and failed runs (test_acc < 0.5); both stay counted.
GRID_G_PER_KWH = 740          # forced Peninsular Malaysia intensity the trackers used
WH_PER_GEMINI_PROMPT = 0.24   # Google's median Gemini text prompt (Aug 2025)
G_PER_METRE_DRIVEN = 0.249    # v1 assumption: a car at ~249 gCO2e/km

df = pd.DataFrame(results)
df["cold"] = df.ep1_s > 2 * df.groupby("run").ep1_s.transform("median")
df["failed"] = df.test_acc < 0.5
ok = df[~df.cold & ~df.failed].assign(gCO2e=lambda d: d.total_Wh * GRID_G_PER_KWH / 1000)

table = ok.groupby("run").agg(
    runs=("seed", "size"), epochs=("epochs", "mean"),
    seconds=("total_s", "mean"), Wh=("total_Wh", "mean"), gCO2e=("gCO2e", "mean"))
table.insert(1, "failed", df.groupby("run").failed.sum())
# accuracy is not affected by first-time setup: average every non-failed run
table.insert(2, "test_acc", df[~df.failed].groupby("run").test_acc.mean())
base = table.loc["A_baseline"]
table["saved_vs_A_%"] = (100 * (1 - table.gCO2e / base.gCO2e)).round(0)
table["gemini_prompts"] = (table.Wh / WH_PER_GEMINI_PROMPT).round(1)
table["metres_driven"] = (table.gCO2e / G_PER_METRE_DRIVEN).round(1)
display(table.round(3))

# %%
import matplotlib.pyplot as plt
fig, ax = plt.subplots()
for i, (name, g) in enumerate(ok.groupby("run")):
    ax.scatter(g.gCO2e, g.test_acc, alpha=0.45, color=f"C{i}", label=name)
ax.scatter(table.gCO2e, table.test_acc, color="black", marker="x", s=60, label="mean")
ax.legend(fontsize=8)
ax.set_ylabel("test_acc")
ax.set_xlabel("gCO2e per training run (Peninsular Malaysia grid)");

# %%
# Same runs on other grids: where you train vs how you train
grids = {"Peninsular Malaysia": 740, "Singapore": 471, "Sarawak": 199,
         "France": 56, "Norway": 30}   # gCO2e/kWh, values carried over from v1
by_grid = pd.DataFrame({run: {g: wh / 1000 * v for g, v in grids.items()}
                        for run, wh in table.Wh.items()})
ax = by_grid.plot.barh()
ax.set_xlabel("gCO2e for one training run")
ax.invert_yaxis();
