# -*- coding: utf-8 -*-
r"""DFEW 3D ResNet18: Windows / VS Code – visos 5 dalys.
Batch 8, 4 mokymo duomenų įkėlimo procesai, persistent_workers=True.
Visos 5 dalys, 6–15 epochos, pradinė ankstesnio batch=4 bandymo būsena.
Pirma dalis pakartotinai nemokoma, jei išliko suderinamas baigtas checkpointas.
Paleisk iš DataParallel aplanko: .\.venv\Scripts\python.exe DFEW_3D_ResNet18_batch8_workers4_visos_dalys.py
Geriausi svoriai atrenkami pagal validavimo UAR; testavimas po visų 5 dalių.
Papildomas eksperimentas pasirinktas žinant ankstesnius testus; nėra visiškai nepriklausomas.
"""


from pathlib import Path
import os

# Pakeisk tik jei tavo duomenų / ankstesnių eksperimentų aplankai yra kitur.
DATA_ROOT = Path(os.environ.get("DFEW_DATA_ROOT", "data_dfew/DFEW-part2"))
PROJECT_ROOT = Path(__file__).resolve().parent
OLD_RESULTS = PROJECT_ROOT / "results"
OUT_ROOT = PROJECT_ROOT / "results_r3d18_batch8_workers4_pilot"  # Čia jau išsaugota pirma dalis; nekeisti.
BASELINE_ROOT = PROJECT_ROOT / "results_r3d18_25e_v1"
BATCH8_BASELINE_ROOT = PROJECT_ROOT / "results_r3d18_batch8_pilot"

FOLDS = (1, 2, 3, 4, 5)
MAX_EPOCHS = 15
MIN_EPOCHS = 15
PATIENCE = 6
SEED = 42
BATCH_SIZE = 8
NUM_WORKERS = 4
PERSISTENT_WORKERS = True
NFRAME = 16
SIZE = 112
LR = 0.0001
GAMMA = 0.9
VAL_FRACTION = 0.10
LABEL_BASE = 1
RESUME_OLD = True   # Būtina patvirtinta 5-os epochos būsena.
ALLOW_CPU = False   # Palik False: CPU mokymas truktų labai ilgai.

OLD_DIRS = {1: 'r3d18_kinetics_amp_fold1_20261207_173001', 2: 'r3d18_kinetics_amp_fold2_20261207_180609', 3: 'r3d18_kinetics_amp_fold3_20261207_184350', 4: 'r3d18_kinetics_amp_fold4_20261207_191321', 5: 'r3d18_kinetics_amp_fold5_20261207_194025'}
EXPECTED_TEST_N = {1: 2341, 2: 2341, 3: 2340, 4: 2339, 5: 2336}


import multiprocessing
import sys
import gc
import json
import random
import time
import shutil
import hashlib
import warnings
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models.video import r3d_18, R3D_18_Weights
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from tqdm.auto import tqdm

CLIP_ROOT = DATA_ROOT / "Clip" / "clip_224x224_16f"
LABEL_ROOT = DATA_ROOT / "EmoLabel_DataSplit"
EMOTIONS = ["Džiaugsmas", "Liūdesys", "Neutrali", "Pyktis", "Nuostaba", "Pasibjaurėjimas", "Baimė"]
MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(3, 1, 1, 1)
STD = torch.tensor([0.22803, 0.22145, 0.216989]).view(3, 1, 1, 1)

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if AMP:
        torch.cuda.manual_seed_all(seed)

def make_model(pretrained):
    model = r3d_18(weights=R3D_18_Weights.KINETICS400_V1 if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, 7)
    return model.to(DEVICE)

def new_optimizer(model):
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=GAMMA)
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    return opt, sched, scaler

def atomic_save(obj, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)

def load_ckpt(path):
    # Ankstesnių savo pačio PyTorch checkpointų saugus duomenų skaitymas.
    return torch.load(path, map_location="cpu", weights_only=True)

def write_json(obj, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)

def cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

def read_labels(path, base):
    df = pd.read_csv(path, dtype={"video_name": str})[["video_name", "label"]].copy()
    df["video_name"] = df["video_name"].str.strip().str.zfill(5)
    df["label"] = pd.to_numeric(df["label"], errors="raise") - base
    if not df["label"].isin(range(7)).all() or not df["video_name"].is_unique:
        raise ValueError(f"Neteisingos žymos arba pasikartojimai: {path}")
    df["label"] = df["label"].astype(int)
    return df.reset_index(drop=True)

def check_splits(full, train, val, test):
    indexed = full.set_index("video_name")["label"].to_dict()
    a, b, c = set(train.video_name), set(val.video_name), set(test.video_name)
    if a & b or a & c or b & c or a | b != set(indexed):
        raise ValueError("Imtys persidengia arba neatitinka oficialios mokymo imties.")
    for df in (train, val):
        if any(indexed[n] != int(y) for n, y in zip(df.video_name, df.label)):
            raise ValueError("Išsaugotos mokymo/validavimo žymos neatitinka oficialių.")
    for name, df in (("train", train), ("val", val), ("test", test)):
        if set(df.label) != set(range(7)):
            raise ValueError(f"Imtyje {name} trūksta bent vienos klasės.")

def split_for_fold(fold, fold_dir):
    full = read_labels(LABEL_ROOT / "train(single-labeled)" / f"set_{fold}.csv", LABEL_BASE)
    test = read_labels(LABEL_ROOT / "test(single-labeled)" / f"set_{fold}.csv", LABEL_BASE)
    if len(test) != EXPECTED_TEST_N[fold]:
        raise ValueError(f"{fold} dalies testavimo imtis turi {len(test)} įrašus. Ankstesniame bandyme buvo {EXPECTED_TEST_N[fold]}. Patikrink DFEW versiją.")
    old_dir = OLD_RESULTS / OLD_DIRS[fold]
    if (fold_dir / "train_split.csv").is_file() and (fold_dir / "validation_split.csv").is_file():
        train = read_labels(fold_dir / "train_split.csv", 0)
        val = read_labels(fold_dir / "validation_split.csv", 0)
    elif (old_dir / "train_split.csv").is_file() and (old_dir / "validation_split.csv").is_file():
        train = read_labels(old_dir / "train_split.csv", 0)
        val = read_labels(old_dir / "validation_split.csv", 0)
    else:
        train, val = train_test_split(full, test_size=VAL_FRACTION, random_state=SEED, stratify=full.label)
        train, val = train.reset_index(drop=True), val.reset_index(drop=True)
    check_splits(full, train, val, test)
    train.to_csv(fold_dir / "train_split.csv", index=False)
    val.to_csv(fold_dir / "validation_split.csv", index=False)
    return train, val, test, old_dir

def split_hash(train, val, test):
    content = "\n".join(df.to_csv(index=False) for df in (train, val, test))
    return hashlib.sha256(content.encode("utf-8")).hexdigest()

class VideoFrames(Dataset):
    def __init__(self, df):
        self.rows = df.reset_index(drop=True)
        self.paths = []
        for name in self.rows.video_name:
            folder = CLIP_ROOT / name
            paths = sorted(p for p in folder.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
            if len(paths) != NFRAME:
                raise ValueError(f"Tikėtasi {NFRAME} kadrų, rasta {len(paths)}: {folder}")
            self.paths.append(paths)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        # Kaip originaliame eksperimente, visi 16 jau interpoliuotų kadrų;
        # nedidinama imtis, kad pokytis būtų tik papildomas mokymas.
        frames = []
        for p in self.paths[idx]:
            with Image.open(p) as im:
                im = im.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
                frames.append(np.array(im, dtype=np.float32) / 255.0)
        x = torch.from_numpy(np.stack(frames)).permute(3, 0, 1, 2).contiguous()
        return (x - MEAN) / STD, int(self.rows.loc[idx, "label"])

def loader(df_or_ds, shuffle=False):
    ds = df_or_ds if isinstance(df_or_ds, VideoFrames) else VideoFrames(df_or_ds)
    # Mokymo įkėlimo procesai lieka gyvi tarp epochų. Validavimas nuoseklus,
    # kad Windows vienu metu nekurtų aštuonių Python procesų.
    workers = NUM_WORKERS if shuffle else 0
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle,
                      num_workers=workers, pin_memory=AMP,
                      persistent_workers=PERSISTENT_WORKERS and workers > 0)

def metrics(cm):
    totals = cm.sum(axis=1)
    if (totals == 0).any():
        raise ValueError("Rodikliai neapibrėžti: imtyje trūksta emocijos.")
    recall = cm.diagonal() / totals * 100
    return float(recall.mean()), float(cm.trace() / cm.sum() * 100), recall

@torch.inference_mode()
def evaluate(model, data_loader, description):
    model.eval()
    true, pred = [], []
    for x, y in tqdm(data_loader, desc=description, leave=False):
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=AMP):
            logits = model(x.to(DEVICE, non_blocking=AMP))
        true.extend(y.tolist())
        pred.extend(logits.argmax(dim=1).cpu().tolist())
    cm = confusion_matrix(true, pred, labels=list(range(7)))
    uar, war, recall = metrics(cm)
    return uar, war, cm, recall, true, pred

def original_state(old_dir, train, val):
    required = ("last.pth", "best.pth", "history.csv", "settings.json", "train_split.csv", "validation_split.csv")
    if not RESUME_OLD or not all((old_dir / fn).is_file() for fn in required):
        return None
    old_train = read_labels(old_dir / "train_split.csv", 0)
    old_val = read_labels(old_dir / "validation_split.csv", 0)
    if not train.equals(old_train) or not val.equals(old_val):
        print(f"Ankstesnės imtys nesutampa: {old_dir}; mokymas negalimas.")
        return None
    settings = json.loads((old_dir / "settings.json").read_text(encoding="utf-8"))
    expected = {"seed": SEED, "batch_size": 4, "lr": LR, "frames": NFRAME, "size": SIZE, "amp": AMP, "pretrained": "KINETICS400_V1", "scheduler_gamma": GAMMA}
    if any(settings.get(k) != v for k, v in expected.items()):
        print(f"Ankstesni nustatymai nepatvirtinti: {old_dir}; mokymas negalimas.")
        return None
    history = pd.read_csv(old_dir / "history.csv")
    if list(history.epoch) != list(range(1, 6)) or not np.isfinite(history[["val_UAR", "val_WAR"]].to_numpy()).all():
        print("Ankstesnė istorija neatitinka 5 epochų. Mokymas negalimas.")
        return None
    last = load_ckpt(old_dir / "last.pth")
    if int(last["epoch"]) != 5:
        print("Ankstesnė būsena nėra 5-os epochos. Mokymas negalimas.")
        return None
    best = history.loc[history["val_UAR"].idxmax()]
    best_model = load_ckpt(old_dir / "best.pth")
    return last, history.to_dict("records"), int(best.epoch), float(best.val_UAR), float(best.val_WAR), best_model

def checkpoint_signature(fold, signature):
    return {"fold": fold, "split_hash": signature, "seed": SEED, "max_epochs": MAX_EPOCHS,
            "min_epochs": MIN_EPOCHS, "patience": PATIENCE, "batch_size": BATCH_SIZE,
            "frames": NFRAME, "size": SIZE, "lr": LR, "gamma": GAMMA, "amp": AMP,
            "normalization_mean": MEAN.flatten().tolist(), "normalization_std": STD.flatten().tolist(),
            "weights_method": "inverse_sqrt", "pretrained": "KINETICS400_V1", "initial_batch_size": 4, "num_workers": NUM_WORKERS,
            "persistent_workers": PERSISTENT_WORKERS, "validation_workers": 0}

def train_fold(fold):
    fold_dir = OUT_ROOT / f"fold_{fold}"
    train, val, test, old_dir = split_data[fold]
    signature = checkpoint_signature(fold, split_hash(train, val, test))
    signature_path = fold_dir / "settings.json"
    if signature_path.is_file():
        if json.loads(signature_path.read_text(encoding="utf-8")) != signature:
            raise ValueError(f"Pasikeitė mokymo parametrai ar duomenys: {fold_dir}. Rinkis kitą OUT_ROOT.")
    else:
        write_json(signature, signature_path)

    last_path = fold_dir / "last.pth"
    status_path = fold_dir / "status.json"
    best_path = fold_dir / "best.pth"
    seed_all(SEED)

    if last_path.is_file():
        state = load_ckpt(last_path)
        if state["signature"] != signature:
            raise ValueError("Išsaugota būsena neatitinka dabartinių nustatymų.")
        start = int(state["epoch"]) + 1
        history = state["history"]
        best_epoch, best_uar, best_war = state["best_epoch"], state["best_uar"], state["best_war"]
        best_model = state["best_model"]
        origin = state["origin"]
        finished = state["finished"]
        if finished:
            # Baigti modeliai nenaudoja GPU ir nemokomi antrą kartą.
            if start - 1 != MAX_EPOCHS or [int(row["epoch"]) for row in history] != list(range(1, MAX_EPOCHS + 1)):
                raise ValueError(f"Dalis {fold}: nepatvirtinta visų 15 epochų istorija.")
            if not (fold_dir / "history.csv").is_file():
                pd.DataFrame(history).to_csv(fold_dir / "history.csv", index=False)
            if not best_path.is_file():
                atomic_save({"model": best_model, "epoch": best_epoch, "val_UAR": best_uar, "val_WAR": best_war}, best_path)
            if not status_path.is_file():
                write_json({"complete": True, "epochs": start - 1, "best_epoch": best_epoch, "val_UAR": best_uar, "val_WAR": best_war, "origin": origin}, status_path)
            print(f"Dalis {fold} jau baigta (epochų: {start - 1}); naudojami išsaugoti svoriai.")
            return
        model = make_model(False)
        model.load_state_dict(state["model"])
        opt, sched, scaler = new_optimizer(model)
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        del state
        print(f"Dalis {fold}: tęsiama nuo {start} epochos iš naujo checkpointo.")
    else:
        try:
            old = original_state(old_dir, train, val)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as err:
            print(f"Nepavyko patvirtinti senos būsenos ({err}). Mokymas negalimas.")
            old = None
        if old is not None:
            last, history, best_epoch, best_uar, best_war, best_model = old
            model = make_model(False)
            model.load_state_dict(best_model)  # patikrina architektūrą ir visų svorių formas
            model.load_state_dict(last["model"])
            opt, sched, scaler = new_optimizer(model)
            opt.load_state_dict(last["optimizer"])
            sched.load_state_dict(last["scheduler"])
            scaler.load_state_dict(last["scaler"])
            start = 6
            origin = f"continued:{old_dir}"
            print(f"Dalis {fold}: tęsiama nuo 6 epochos, ankstesnis validavimo UAR={best_uar:.2f} %.")
            del old, last
        else:
            raise RuntimeError("Mokymui reikalingi ankstesnio batch=4 mokymo 5-os epochos failai. Patikrink OLD_RESULTS; naujas mokymas nepradedamas.")

    print(f"Mokymas: batch={BATCH_SIZE}, workers={NUM_WORKERS}, persistent={PERSISTENT_WORKERS}")
    train_loader = loader(train, shuffle=True)
    val_loader = loader(val)
    counts = np.bincount(train.label.to_numpy(), minlength=7)
    weights = 1 / np.sqrt(counts.astype(np.float64))
    weights = weights / weights.mean()
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=DEVICE))

    for epoch in range(start, MAX_EPOCHS + 1):
        # Atskira epochos sėkla leidžia iš naujo paleidus išlaikyti shuffle tvarką.
        seed_all(SEED + 1000 * fold + epoch)
        model.train()
        total_loss, total_weight = 0.0, 0.0
        start_time = time.perf_counter()
        current_lr = float(opt.param_groups[0]["lr"])
        for x, y in tqdm(train_loader, desc=f"Dalis {fold} | epocha {epoch}/{MAX_EPOCHS}"):
            x, y = x.to(DEVICE, non_blocking=AMP), y.to(DEVICE, non_blocking=AMP)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=AMP):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            batch_weight = criterion.weight[y].sum().item()
            total_loss += loss.item() * batch_weight
            total_weight += batch_weight

        vu, vw, cm, recall, _, _ = evaluate(model, val_loader, f"Validavimas, dalis {fold}")
        if not (np.isfinite(vu) and np.isfinite(vw)):
            raise ValueError("Netinkamas validavimo rezultatas.")
        row = {"epoch": epoch, "train_loss": total_loss / total_weight,
               "val_UAR": vu, "val_WAR": vw, "lr": current_lr, "seconds": time.perf_counter() - start_time}
        history.append(row)
        if vu > best_uar:
            best_uar, best_war, best_epoch = vu, vw, epoch
            best_model = cpu_state(model)
        sched.step()
        finished = epoch == MAX_EPOCHS or (epoch >= MIN_EPOCHS and epoch - best_epoch >= PATIENCE)

        # Vienoje atominėje būsenoje kartu išsaugojami geriausi svoriai ir mokymo eiga.
        atomic_save({"signature": signature, "epoch": epoch, "model": model.state_dict(),
                     "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                     "scaler": scaler.state_dict(), "history": history, "best_epoch": best_epoch,
                     "best_uar": best_uar, "best_war": best_war, "best_model": best_model,
                     "origin": origin, "finished": finished}, last_path)
        pd.DataFrame(history).to_csv(fold_dir / "history.csv", index=False)
        atomic_save({"model": best_model, "epoch": best_epoch, "val_UAR": best_uar, "val_WAR": best_war}, best_path)
        print(f"Dalis {fold}, epocha {epoch} | val UAR {vu:.2f}% | val WAR {vw:.2f}% | geriausia epocha {best_epoch}")
        if finished:
            write_json({"complete": True, "epochs": epoch, "best_epoch": best_epoch,
                        "val_UAR": best_uar, "val_WAR": best_war, "origin": origin}, status_path)
            print(f"Dalis {fold} baigta ties {epoch} epocha; parinkta {best_epoch} epochos būsena.")
            break
    del model, opt, sched, scaler, best_model

def run_test():
    for fold in FOLDS:
        fold_dir = OUT_ROOT / f"fold_{fold}"
        status = json.loads((fold_dir / "status.json").read_text(encoding="utf-8"))
        if not status.get("complete") or status.get("epochs") != MAX_EPOCHS or not (fold_dir / "best.pth").is_file():
            raise RuntimeError(f"Mokymas dar nebaigtas: dalis {fold}.")

    test_rows = []
    all_cm = np.zeros((7, 7), dtype=np.int64)
    for fold in FOLDS:
        fold_dir = OUT_ROOT / f"fold_{fold}"
        status = json.loads((fold_dir / "status.json").read_text(encoding="utf-8"))
        train, val, test, old_dir = split_data[fold]
        fixed = load_ckpt(fold_dir / "best.pth")
        if int(fixed["epoch"]) != int(status["best_epoch"]):
            raise ValueError(f"Dalis {fold}: išsaugota geriausia epocha nesutampa su būsena.")
        model = make_model(False)
        model.load_state_dict(fixed["model"])
        uar, war, cm, recall, true, pred = evaluate(model, loader(test), f"Testas, dalis {fold}")
        row = {"Model": "3D ResNet18 (Kinetics-400), 15 epochų (batch 4→8, workers 4)", "Fold": fold, "Test N": len(test),
               "Epochs": status["epochs"], "Best epoch": status["best_epoch"], "UAR": uar,
               "WAR": war, "Train origin": status["origin"], "Path": str(fold_dir)}
        test_rows.append(row)
        all_cm += cm
        pd.DataFrame([row]).to_csv(fold_dir / "test_metrics.csv", index=False)
        pd.DataFrame({"video_name": test.video_name, "true": true, "prediction": pred}).to_csv(fold_dir / "test_predictions.csv", index=False)
        np.savetxt(fold_dir / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")
        pd.DataFrame({"Emotion": EMOTIONS, "Recall (%)": recall}).to_csv(fold_dir / "emotion_recall.csv", index=False)
        print(f"Dalis {fold}: UAR={uar:.2f}%, WAR={war:.2f}%")
        del model, fixed
        gc.collect()
        if AMP:
            torch.cuda.empty_cache()

    results = pd.DataFrame(test_rows)
    results.to_csv(OUT_ROOT / "fold_results.csv", index=False)
    pooled_u, pooled_w, pooled_r = metrics(all_cm)
    summary = pd.DataFrame([{"Model": "3D ResNet18 (Kinetics-400), 15 epochų (batch 4→8, workers 4)", "Folds": len(results),
                             "Status": "Complete", "UAR": results.UAR.mean(), "WAR": results.WAR.mean(),
                             "UAR SD": results.UAR.std(ddof=1), "WAR SD": results.WAR.std(ddof=1),
                             "Pooled UAR": pooled_u, "Pooled WAR": pooled_w}])
    summary.to_csv(OUT_ROOT / "model_summary.csv", index=False)
    np.savetxt(OUT_ROOT / "confusion_matrix_all.csv", all_cm, fmt="%d", delimiter=",")
    pd.DataFrame({"Emotion": EMOTIONS, "Recall (%)": pooled_r}).to_csv(OUT_ROOT / "emotion_recall_all.csv", index=False)
    print(results[["Fold", "Epochs", "Best epoch", "UAR", "WAR"]].round(2).to_string(index=False))
    print(summary.round(2).to_string(index=False))
    print(f"Palyginti su 5 epochų bandymu: UAR {summary.UAR.iloc[0]-55.1646138614967:+.2f} p. p., WAR {summary.WAR.iloc[0]-63.69269262685712:+.2f} p. p.")
    print(f"Palyginti su M3DFEL publikacija: UAR {summary.UAR.iloc[0]-56.10:+.2f} p. p., WAR {summary.WAR.iloc[0]-69.25:+.2f} p. p.")
    print("Atsiųsk šiuos failus:", (OUT_ROOT / "fold_results.csv").resolve(), (OUT_ROOT / "model_summary.csv").resolve(), (OUT_ROOT / "emotion_recall_all.csv").resolve())


def main():
    global DEVICE, AMP, split_data
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if DEVICE.type != "cuda" and not ALLOW_CPU:
        raise RuntimeError("CUDA nerasta. Pasirink ankstesnį Python (DFEW) kernelį su CUDA palaikančiu PyTorch.")
    AMP = DEVICE.type == "cuda"
    print("PyTorch:", torch.__version__, "| Device:", DEVICE, "| AMP:", AMP)
    if AMP:
        print("GPU:", torch.cuda.get_device_name(0))
    if not CLIP_ROOT.is_dir() or not LABEL_ROOT.is_dir():
        raise FileNotFoundError(f"Patikrink DATA_ROOT: {DATA_ROOT}. Turi būti Clip ir EmoLabel_DataSplit katalogai.")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(OUT_ROOT).free < 6 * 1024**3:
        raise OSError("Rezultatų diske liko mažiau nei 6 GB. Atlaisvink vietos arba pakeisk OUT_ROOT (nešalink senų rezultatų, jei jų reikia).")
    print("Nauji rezultatai:", OUT_ROOT.resolve())

    split_data = {}
    for fold in FOLDS:
        fold_dir = OUT_ROOT / f"fold_{fold}"
        fold_dir.mkdir(exist_ok=True)
        train, val, test, old_dir = split_for_fold(fold, fold_dir)
        print(f"Dalis {fold}: train={len(train)}, val={len(val)}, test={len(test)}, ankstesnis katalogas={old_dir.is_dir()}")
        split_data[fold] = (train, val, test, old_dir)
    all_test_ids = [n for fold in FOLDS for n in split_data[fold][2].video_name]
    if len(all_test_ids) != len(set(all_test_ids)) or len(all_test_ids) != 11697:
        raise ValueError("Penkios testavimo dalys neatitinka ankstesnės 11 697 unikalių fragmentų imties.")
    # Prieš pradedant tikrinami visų dalių failai ir mokymo režimas.
    required = ("last.pth", "best.pth", "history.csv", "settings.json", "train_split.csv", "validation_split.csv")
    for fold in FOLDS:
        fold_dir = OUT_ROOT / f"fold_{fold}"
        train, val, test, old_dir = split_data[fold]
        signature = checkpoint_signature(fold, split_hash(train, val, test))
        if (fold_dir / "last.pth").is_file():
            settings = json.loads((fold_dir / "settings.json").read_text(encoding="utf-8"))
            if settings != signature:
                raise ValueError(f"Išsaugoti dalies {fold} parametrai neatitinka. Nekeisk OUT_ROOT ar mokymo parametrų.")
        else:
            missing = [fn for fn in required if not (old_dir / fn).is_file()]
            if missing:
                raise FileNotFoundError(f"Dalis {fold}: trūksta pradinio 5 epochų bandymo failų {missing}: {old_dir}")
    # Visų dalių mokymas vyksta prieš galutinį testavimą. Pirma dalis praleidžiama, jei baigta.
    for fold in FOLDS:
        train_fold(fold)
        gc.collect()
        if AMP:
            torch.cuda.empty_cache()
    print("Visų penkių dalių mokymas baigtas. Pradedamas galutinis testavimas.")
    run_test()

if __name__ == "__main__":
    multiprocessing.freeze_support()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        main()
    except KeyboardInterrupt:
        print("\nMokymas sustabdytas. Pakartotinai paleidus failą bus tęsiama nuo paskutinės išsaugotos epochos.")
