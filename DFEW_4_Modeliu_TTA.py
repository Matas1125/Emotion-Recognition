# -*- coding: utf-8 -*-
r"""DFEW: 4 jau apmokytų modelių palyginimas su TTA ir be jo (Windows/VS Code).

Paleisti iš DataParallel:
    .\.venv\Scripts\python.exe DFEW_4_Modeliu_TTA.py
Patikrinti, ar yra reikalingi failai (be GPU skaičiavimo):
    .\.venv\Scripts\python.exe DFEW_4_Modeliu_TTA.py --check-only

NEMOKO modelių. Naudoja ankstesnių eksperimentų geriausius pagal validavimo UAR
svorius: 3D ResNet18 (15 epochų), kiti trys – adaptuotos 5 epochų realizacijos.
TTA: originalaus klipo ir horizontaliai atspindėto klipo softmax tikimybių
aritmetinis vidurkis (vienodas svoris, iš anksto fiksuotas visiems modeliams).
Lygina tas pačias 5 oficialias DFEW testavimo dalis, 11 697 unikalius klipus.
Tai papildomas, žvalgybinis tyrimas su jau anksčiau naudotu testavimo rinkiniu,
ne nepriklausomas patvirtinimas. Net jei rezultatas pablogėja, jis išsaugomas.
"""
from pathlib import Path
import os
import argparse
import gc
import hashlib
import json
import multiprocessing
import sys
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.models.video import r3d_18, R3D_18_Weights
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image
from tqdm import tqdm

# ===== NUSTATYMAI =====
DATA_ROOT = Path(os.environ.get("DFEW_DATA_ROOT", "data_dfew/DFEW-part2"))
PROJECT_ROOT = Path(__file__).resolve().parent
OUT_ROOT = PROJECT_ROOT / "results_4_models_tta"
BATCH_SIZE = 16
NUM_WORKERS = 4
PERSISTENT_WORKERS = True
AMP = True
FOLDS = (1, 2, 3, 4, 5)
MODELS = ("r3d18", "ec_stfl", "stt", "m3dfel")
NFRAME = 16
SIZE = 112
LABEL_BASE = 1
EXPECTED_TEST_N = {1: 2341, 2: 2341, 3: 2340, 4: 2339, 5: 2336}
EMOTIONS = ["Džiaugsmas", "Liūdesys", "Neutrali", "Pyktis", "Nuostaba", "Pasibjaurėjimas", "Baimė"]
MODEL_NAMES = {
    "r3d18": "3D ResNet18 (Kinetics-400, 15 epochų)",
    "ec_stfl": "3D ResNet18 + EC-STFL (adaptuotas, 5 epochos)",
    "stt": "STT (adaptuotas, 5 epochos)",
    "m3dfel": "M3DFEL (adaptuotas, 5 epochos)",
}
MEAN = torch.tensor([0.43216, 0.394666, 0.37645]).view(3, 1, 1, 1)
STD = torch.tensor([0.22803, 0.22145, 0.216989]).view(3, 1, 1, 1)
CLIP_ROOT = DATA_ROOT / "Clip" / "clip_224x224_16f"
LABEL_ROOT = DATA_ROOT / "EmoLabel_DataSplit"
PROTOCOL = "horizontal_flip_equal_probability_mean_v1"
# Tikslūs katalogai ir ankstesni testavimo rezultatai iš tavo fold_results.csv.
# Jei pervadinai katalogą, pakeisk jo kelią čia; nekeisk, kurios dalies svoriai naudojami.
SOURCES = {'r3d18': {1: ('results_r3d18_batch8_workers4_pilot/fold_1', 53.93164258257293, 65.48483554036737, 6),
           2: ('results_r3d18_batch8_workers4_pilot/fold_2', 54.02153568707893, 64.7159333618112, 14),
           3: ('results_r3d18_batch8_workers4_pilot/fold_3', 55.06330098664058, 65.17094017094017, 9),
           4: ('results_r3d18_batch8_workers4_pilot/fold_4', 56.40026145588011, 65.32706284737067, 10),
           5: ('results_r3d18_batch8_workers4_pilot/fold_5', 57.52970360296309, 65.71061643835617, 3)},
 'ec_stfl': {1: ('results/ecstfl_adapted_kinetics_amp_fold1_20261207_223623', 49.02087103609825, 60.35882101665955, None),
             2: ('results/ecstfl_adapted_kinetics_amp_fold2_20261207_231923', 49.39529835888005, 61.7684750106792, None),
             3: ('results/ecstfl_adapted_kinetics_amp_fold3_20261207_234136', 53.31910396614915, 64.44444444444444, None),
             4: ('results/ecstfl_adapted_kinetics_amp_fold4_20261208_000128', 51.27038556840112, 62.37708422402736, None),
             5: ('results/ecstfl_adapted_kinetics_amp_fold5_20261208_002120', 54.61514194546228, 66.39554794520548, None)},
 'stt': {1: ('results/stt_adapted_imagenet_amp_fold1_20261208_022900', 49.86168749441927, 63.34899615548911, None),
         2: ('results/stt_adapted_imagenet_amp_fold2_20261208_025109', 48.70741014126672, 61.38402392140111, None),
         3: ('results/stt_adapted_imagenet_amp_fold3_20261208_031324', 49.899158589952215, 58.88888888888889, None),
         4: ('results/stt_adapted_imagenet_amp_fold4_20261208_033539', 51.70723796329207, 63.23215049166311, None),
         5: ('results/stt_adapted_imagenet_amp_fold5_20261208_035758', 52.56667872495635, 66.0958904109589, None)},
 'm3dfel': {1: ('results/m3dfel_adapted_kinetics_amp_fold1_20261208_055619', 51.137719184703, 60.48697137975224, None),
            2: ('results/m3dfel_adapted_kinetics_amp_fold2_20261208_061608', 49.928394168903225, 61.21315677061085, None),
            3: ('results/m3dfel_adapted_kinetics_amp_fold3_20261208_063552', 53.96649274477659, 63.034188034188034, None),
            4: ('results/m3dfel_adapted_kinetics_amp_fold4_20261208_065538', 54.03021236939543, 63.14664386489953, None),
            5: ('results/m3dfel_adapted_kinetics_amp_fold5_20261208_071527', 53.70616768113472, 63.78424657534247, None)}}

# ===== Ankstesnių eksperimentų architektūros (nekeičiamos) =====
def encoder(dim, heads=4, depth=2):
    return nn.TransformerEncoder(nn.TransformerEncoderLayer(dim, heads, dim*2, dropout=0.1, activation='gelu', batch_first=True, norm_first=True), depth, norm=nn.LayerNorm(dim), enable_nested_tensor=False)

class SpaceTimeBlock(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.spatial=encoder(dim,4,1)
        self.temporal=encoder(dim,4,1)
    def forward(self,x):
        b,t,p,d=x.shape
        x=self.spatial(x.reshape(b*t,p,d)).reshape(b,t,p,d)
        return self.temporal(x.transpose(1,2).reshape(b*p,t,d)).reshape(b,p,t,d).transpose(1,2).contiguous()

class STTAdapted(nn.Module):
    def __init__(self,pretrained=True,dim=256):
        super().__init__()
        net=resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.backbone=nn.Sequential(*list(net.children())[:-2])
        self.proj=nn.Conv2d(512,dim,1)
        self.spos=nn.Parameter(torch.zeros(1,1,16,dim))
        self.tpos=nn.Parameter(torch.zeros(1,17,1,dim))
        self.cls=nn.Parameter(torch.zeros(1,1,1,dim))
        self.blocks=nn.Sequential(*[SpaceTimeBlock(dim) for _ in range(4)])
        self.head=nn.Linear(dim,7)
        for p in (self.spos,self.tpos,self.cls): nn.init.trunc_normal_(p,std=.02)
        self.register_buffer('kin_mean',torch.tensor([.43216,.394666,.37645]).view(1,3,1,1,1))
        self.register_buffer('kin_std',torch.tensor([.22803,.22145,.216989]).view(1,3,1,1,1))
        self.register_buffer('img_mean',torch.tensor([.485,.456,.406]).view(1,3,1,1,1))
        self.register_buffer('img_std',torch.tensor([.229,.224,.225]).view(1,3,1,1,1))
    def forward(self,x):
        x=(x*self.kin_std+self.kin_mean-self.img_mean)/self.img_std
        b,c,t,h,w=x.shape
        z=self.proj(F.adaptive_avg_pool2d(self.backbone(x.transpose(1,2).reshape(b*t,c,h,w)),(4,4)))
        z=z.flatten(2).transpose(1,2).reshape(b,t,16,-1)
        z=z+self.spos
        z=torch.cat([self.cls.expand(b,1,16,-1)+self.spos,z],1)+self.tpos[:,:t+1]
        return self.head(self.blocks(z)[:,0].mean(1))

class M3DFELAdapted(nn.Module):
    def __init__(self,pretrained=True,dim=128):
        super().__init__()
        self.backbone=r3d_18(weights=R3D_18_Weights.KINETICS400_V1 if pretrained else None)
        self.backbone.fc=nn.Identity()
        self.proj=nn.Linear(512,dim)
        self.recurrent=nn.LSTM(dim,dim//2,bidirectional=True,batch_first=True)
        self.attention=nn.MultiheadAttention(dim,4,batch_first=True)
        self.norm=nn.LayerNorm(dim)
        self.instance_score=nn.Linear(dim,1)
        self.head=nn.Linear(dim,7)
    def forward(self,x):
        b,c,t,h,w=x.shape
        assert t==16
        z=x.reshape(b,c,4,4,h,w).permute(0,2,1,3,4,5).reshape(b*4,c,4,h,w)
        z=self.proj(self.backbone(z)).reshape(b,4,-1)
        z,_=self.recurrent(z)
        a,_=self.attention(z,z,z,need_weights=False)
        z=self.norm(z+a)
        w=self.instance_score(z).softmax(1)
        mean=(w*z).sum(1,keepdim=True)
        var=(w*(z-mean).square()).sum(1,keepdim=True)
        normalized=(z-mean)/(var+1e-4).sqrt()
        z=z+normalized
        return self.head((self.instance_score(z).softmax(1)*z).sum(1))

def make_model(key):
    # weights=None: nereikia interneto, nes visi svoriai įkeliami iš best.pth.
    if key in ("r3d18", "ec_stfl"):
        model = r3d_18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 7)
        return model
    if key == "stt":
        return STTAdapted(pretrained=False)
    if key == "m3dfel":
        return M3DFELAdapted(pretrained=False)
    raise ValueError(f"Nežinomas modelis: {key}")


def read_labels(path, base=LABEL_BASE):
    df = pd.read_csv(path, dtype={"video_name": str})[["video_name", "label"]].copy()
    df["video_name"] = df["video_name"].str.strip().str.zfill(5)
    df["label"] = pd.to_numeric(df["label"], errors="raise") - base
    if not df.video_name.str.fullmatch(r"[0-9]{5}").all():
        raise ValueError(f"Netinkami fragmentų ID: {path}")
    if not df.label.isin(range(7)).all() or not df.video_name.is_unique:
        raise ValueError(f"Netinkamos žymos / pasikartojantys įrašai: {path}")
    df["label"] = df.label.astype(int)
    return df.reset_index(drop=True)


def test_splits():
    tests = {}
    all_ids = []
    for fold in FOLDS:
        test = read_labels(LABEL_ROOT / "test(single-labeled)" / f"set_{fold}.csv")
        train = read_labels(LABEL_ROOT / "train(single-labeled)" / f"set_{fold}.csv")
        if len(test) != EXPECTED_TEST_N[fold] or set(test.label) != set(range(7)):
            raise ValueError(f"Dalis {fold}: netinkama oficiali testavimo imtis.")
        if set(train.video_name) & set(test.video_name):
            raise ValueError(f"Dalis {fold}: testavimo ir mokymo imtys persidengia.")
        tests[fold] = test
        all_ids.extend(test.video_name)
    if len(all_ids) != 11697 or len(set(all_ids)) != 11697:
        raise ValueError("Penkių dalių testavimo imtis turi sudaryti 11 697 unikalius klipus.")
    return tests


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
        frames = []
        for path in self.paths[idx]:
            with Image.open(path) as im:
                im = im.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
                frames.append(np.array(im, dtype=np.float32) / 255.0)
        x = torch.from_numpy(np.stack(frames)).permute(3, 0, 1, 2).contiguous()
        return (x - MEAN) / STD, int(self.rows.loc[idx, "label"])


def make_loader(ds):
    return DataLoader(
        ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=False,
        num_workers=NUM_WORKERS, pin_memory=True,
        persistent_workers=PERSISTENT_WORKERS and NUM_WORKERS > 0,
    )


def metrics(y_true, y_pred):
    true = np.asarray(y_true, dtype=np.int64)
    pred = np.asarray(y_pred, dtype=np.int64)
    if true.shape != pred.shape or true.ndim != 1 or len(true) == 0:
        raise ValueError("Nesutampa tikrųjų žymų ir prognozių forma.")
    if not np.isin(true, range(7)).all() or not np.isin(pred, range(7)).all():
        raise ValueError("Netinkamos emocijų žymos.")
    cm = np.bincount(true * 7 + pred, minlength=49).reshape(7, 7)
    return cm_metrics(cm), cm


def cm_metrics(cm):
    totals = cm.sum(1)
    if not np.all(totals > 0):
        raise ValueError("Imtyje trūksta emocijos.")
    recall = cm.diagonal() / totals * 100.0
    return (float(recall.mean()), float(cm.trace() / cm.sum() * 100.0), recall)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_path(key, fold):
    return PROJECT_ROOT / SOURCES[key][fold][0]


def verify_source(key, fold, test):
    folder = source_path(key, fold)
    ckpt = folder / "best.pth"
    if not ckpt.is_file() or ckpt.stat().st_size == 0:
        raise FileNotFoundError(f"Nėra geriausių svorių: {ckpt}")
    cfg = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    pretrained = "IMAGENET1K_V1" if key == "stt" else "KINETICS400_V1"
    required = {"fold": fold, "frames": NFRAME, "size": SIZE, "pretrained": pretrained}
    if key == "r3d18":
        required["max_epochs"] = 15
        status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
        if not status.get("complete") or status.get("epochs") != 15 or status.get("best_epoch") != SOURCES[key][fold][3]:
            raise ValueError(f"Neatitinka ankstesnio 15 epochų bandymo būsena: {folder}")
    else:
        required.update({"epochs": 5, "implementation_version": "adapted_v1"})
    if any(cfg.get(k) != v for k, v in required.items()):
        raise ValueError(f"Ankstesnio eksperimento nustatymai nesutampa: {folder}")
    if not np.allclose(cfg["normalization_mean"], MEAN.flatten().tolist()) or not np.allclose(cfg["normalization_std"], STD.flatten().tolist()):
        raise ValueError(f"Nesutampa normalizavimas: {folder}")
    # Tikriname, ar ankstesnės train/validation imtys tikrai atitinka oficialią mokymo dalį.
    train = read_labels(folder / "train_split.csv", base=0)
    val = read_labels(folder / "validation_split.csv", base=0)
    full_train = read_labels(LABEL_ROOT / "train(single-labeled)" / f"set_{fold}.csv")
    seen_train = set(train.video_name)
    seen_val = set(val.video_name)
    if seen_train & seen_val or (seen_train | seen_val) & set(test.video_name):
        raise ValueError(f"Train/val/test imčių persidengimas: {folder}")
    actual = pd.concat([train, val]).sort_values("video_name").reset_index(drop=True)
    expected = full_train.sort_values("video_name").reset_index(drop=True)
    if not actual.equals(expected):
        raise ValueError(f"Ankstesnė train/val imtis neatitinka oficialios mokymo dalies: {folder}")
    previous = folder / "test_predictions.csv"
    if previous.is_file():
        pred = pd.read_csv(previous, dtype={"video_name": str})
        pred["video_name"] = pred.video_name.str.strip().str.zfill(5)
        if not pred.video_name.equals(test.video_name) or not np.array_equal(pred.true.to_numpy(), test.label.to_numpy()):
            raise ValueError(f"Ankstesnio testavimo ID arba žymos nesutampa: {folder}")
        (u, w, _), _ = metrics(pred.true, pred.prediction)
        if not np.allclose([u, w], SOURCES[key][fold][1:3], atol=1e-6, rtol=0):
            raise ValueError(f"Ankstesni testavimo rezultatai nesutampa su fold_results.csv: {folder}")
    else:
        print(f"PASTABA: {previous.name} nerastas ({key}, {fold}); lyginama su įrašytais istoriniais UAR/WAR.")
    return ckpt


def load_model(key, fold, ckpt):
    model = make_model(key)
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    if key == "r3d18":
        expected_epoch = SOURCES[key][fold][3]
        if state.get("epoch") != expected_epoch or "model" not in state:
            raise ValueError(f"Neatitinka geriausia epocha: {ckpt}")
        state = state["model"]
    # Kitų 3 modelių best.pth – tiesiog state_dict, kaip ankstesniame notebook.
    model.load_state_dict(state, strict=True)
    del state
    return model.to("cuda").eval()


@torch.inference_mode()
def predict_batch(model, x, limit):
    originals, flips, tta = [], [], []
    for part in x.split(limit, dim=0):
        # Apverčiame tik plotį (W); kadrų laiko seka nekinta.
        part = part.to("cuda", non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=AMP):
            logits1 = model(part).float()
            logits2 = model(part.flip(-1)).float()
        if logits1.shape != (len(part), 7) or logits2.shape != logits1.shape:
            raise ValueError("Modelis negrąžino septynių emocijų balų.")
        if not bool(torch.isfinite(logits1).all() & torch.isfinite(logits2).all()):
            raise ValueError("Modelio prognozėse yra NaN arba Inf.")
        p1, p2 = logits1.softmax(dim=1), logits2.softmax(dim=1)
        originals.extend(logits1.argmax(1).cpu().tolist())
        flips.extend(logits2.argmax(1).cpu().tolist())
        tta.extend(((p1 + p2) * 0.5).argmax(1).cpu().tolist())
    return originals, flips, tta


@torch.inference_mode()
def evaluate(model, loader, test, desc):
    true, orig, flipped, tta = [], [], [], []
    limit = BATCH_SIZE
    for x, y in tqdm(loader, desc=desc, unit="batch"):
        try:
            a, b, c = predict_batch(model, x, limit)
            oom = False
        except torch.cuda.OutOfMemoryError:
            oom = True
        if oom:
            if limit <= 4:
                raise RuntimeError("GPU atminties nepakanka net batch=4. Uždaryk kitas GPU programas.")
            limit = 4
            gc.collect()
            torch.cuda.empty_cache()
            print("\nGPU atminties nepakako batch=8; toliau prognozuojama dalimis po 4.")
            a, b, c = predict_batch(model, x, limit)
        true.extend(y.tolist())
        orig.extend(a)
        flipped.extend(b)
        tta.extend(c)
    if not np.array_equal(true, test.label.to_numpy()):
        raise ValueError("Netinkama testavimo duomenų seka.")
    return pd.DataFrame({
        "video_name": test.video_name, "true": true,
        "original_prediction": orig, "flipped_prediction": flipped, "tta_prediction": tta,
    }), limit


def atomic_csv(df, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)


def atomic_json(data, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def signature(key, fold, test, ckpt):
    return {
        "protocol": PROTOCOL, "model": key, "fold": fold,
        "checkpoint": str(ckpt.resolve()), "checkpoint_sha256": sha256_file(ckpt),
        "test_sha256": hashlib.sha256(test.to_csv(index=False).encode("utf-8")).hexdigest(),
        "data_root": str(DATA_ROOT.resolve()), "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS, "persistent_workers": PERSISTENT_WORKERS,
        "amp": AMP, "frames": NFRAME, "size": SIZE,
        "torch_version": str(torch.__version__), "gpu": torch.cuda.get_device_name(0),
    }


def result_dir(key, fold):
    return OUT_ROOT / key / f"fold_{fold}"


def validate_predictions(pred, test):
    if not pred.video_name.equals(test.video_name) or not np.array_equal(pred.true.to_numpy(), test.label.to_numpy()):
        raise ValueError("Netinkami testavimo ID arba žymos.")
    for col in ("original_prediction", "flipped_prediction", "tta_prediction"):
        if not pred[col].isin(range(7)).all():
            raise ValueError(f"Netinkamos prognozės: {col}.")


def records_for(key, fold, pred, elapsed=None, effective_batch=None):
    (u0, w0, r0), cm0 = metrics(pred.true, pred.original_prediction)
    (u1, w1, r1), cm1 = metrics(pred.true, pred.tta_prediction)
    hist_u, hist_w = SOURCES[key][fold][1:3]
    row = {
        "Model": MODEL_NAMES[key], "Key": key, "Fold": fold, "Test N": len(pred),
        "Historical UAR": hist_u, "Historical WAR": hist_w,
        "UAR before TTA": u0, "WAR before TTA": w0,
        "UAR after TTA": u1, "WAR after TTA": w1,
        "Delta UAR (pp)": u1-u0, "Delta WAR (pp)": w1-w0,
        "Baseline UAR difference (pp)": u0-hist_u,
        "Baseline WAR difference (pp)": w0-hist_w,
        "Seconds": elapsed, "Effective batch size": effective_batch,
        "Checkpoint": str(source_path(key, fold) / "best.pth"),
    }
    recall = pd.DataFrame({
        "Model": MODEL_NAMES[key], "Key": key, "Fold": fold,
        "Emotion": EMOTIONS, "N": cm0.sum(1),
        "Recall before TTA (%)": r0, "Recall after TTA (%)": r1,
        "Delta recall (pp)": r1-r0,
    })
    return row, recall, cm0, cm1


def cached_result(key, fold, test, sig):
    folder = result_dir(key, fold)
    status_path = folder / "complete.json"
    if not status_path.is_file():
        return None
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if status.get("signature") != sig:
        raise ValueError(f"Pasikeitė bandymo nustatymai / svoriai. Neperrašoma: {folder}. Pakeisk OUT_ROOT arba atkurk nustatymus.")
    pred = pd.read_csv(folder / "test_predictions.csv", dtype={"video_name": str})
    if sha256_file(folder / "test_predictions.csv") != status.get("predictions_sha256"):
        raise ValueError(f"Pakeistas prognozių failas: {folder}")
    validate_predictions(pred, test)
    return records_for(key, fold, pred, status["seconds"], status["effective_batch"])


def save_result(key, fold, test, sig, pred, elapsed, effective_batch):
    folder = result_dir(key, fold)
    folder.mkdir(parents=True, exist_ok=True)
    validate_predictions(pred, test)
    row, recall, cm0, cm1 = records_for(key, fold, pred, elapsed, effective_batch)
    atomic_csv(pred, folder / "test_predictions.csv")
    atomic_csv(pd.DataFrame([row]), folder / "test_metrics.csv")
    atomic_csv(recall, folder / "emotion_recall.csv")
    np.savetxt(folder / "confusion_matrix_before.csv", cm0, fmt="%d", delimiter=",")
    np.savetxt(folder / "confusion_matrix_after.csv", cm1, fmt="%d", delimiter=",")
    # Žymuo rašomas paskutinis: nutrauktą dalį bus galima kartoti.
    atomic_json({
        "signature": sig, "seconds": elapsed, "effective_batch": effective_batch,
        "predictions_sha256": sha256_file(folder / "test_predictions.csv"),
    }, folder / "complete.json")
    return row, recall, cm0, cm1


def report(results, keys):
    if not results:
        return
    pairs = sorted(results, key=lambda p: (MODELS.index(p[0]), p[1]))
    rows = pd.DataFrame([results[p][0] for p in pairs])
    atomic_csv(rows, OUT_ROOT / "fold_results.csv")
    atomic_csv(pd.concat([results[p][1] for p in pairs], ignore_index=True), OUT_ROOT / "emotion_recall_folds.csv")
    summary, pooled_recall = [], []
    for key in keys:
        available = [p for p in pairs if p[0] == key]
        group = rows[rows.Key == key]
        info = {"Model": MODEL_NAMES[key], "Key": key, "Folds": len(available), "Status": "Incomplete"}
        if len(available) == 5:
            info["Status"] = "Complete"
            for name in ["Historical UAR", "Historical WAR", "UAR before TTA", "WAR before TTA", "UAR after TTA", "WAR after TTA", "Delta UAR (pp)", "Delta WAR (pp)"]:
                info[name] = float(group[name].mean())
            for name in ("UAR before TTA", "WAR before TTA", "UAR after TTA", "WAR after TTA"):
                info[name + " SD"] = float(group[name].std(ddof=1))
            info["Seconds"] = float(group["Seconds"].sum())
            cm0 = np.sum([results[p][2] for p in available], axis=0)
            cm1 = np.sum([results[p][3] for p in available], axis=0)
            if cm0.sum() != 11697 or cm1.sum() != 11697:
                raise ValueError("Nesutampa bendras testuotų fragmentų skaičius.")
            (pu0, pw0, r0), (pu1, pw1, r1) = cm_metrics(cm0), cm_metrics(cm1)
            info.update({"Pooled UAR before": pu0, "Pooled WAR before": pw0, "Pooled UAR after": pu1, "Pooled WAR after": pw1})
            np.savetxt(OUT_ROOT / key / "confusion_matrix_all_before.csv", cm0, fmt="%d", delimiter=",")
            np.savetxt(OUT_ROOT / key / "confusion_matrix_all_after.csv", cm1, fmt="%d", delimiter=",")
            recall = pd.DataFrame({
                "Model": MODEL_NAMES[key], "Key": key, "Emotion": EMOTIONS,
                "N": cm0.sum(1), "Recall before TTA (%)": r0,
                "Recall after TTA (%)": r1, "Delta recall (pp)": r1-r0,
            })
            atomic_csv(recall, OUT_ROOT / key / "emotion_recall_all.csv")
            atomic_csv(group, OUT_ROOT / key / "fold_results.csv")
            atomic_csv(pd.DataFrame([info]), OUT_ROOT / key / "model_summary.csv")
            pooled_recall.append(recall)
        summary.append(info)
    atomic_csv(pd.DataFrame(summary), OUT_ROOT / "model_summary.csv")
    if pooled_recall:
        atomic_csv(pd.concat(pooled_recall, ignore_index=True), OUT_ROOT / "emotion_recall_all.csv")
    print(f"\nIšsaugota {len(results)} bandymų. Suvestinė: {OUT_ROOT / 'model_summary.csv'}")


def print_row(row):
    print(f"{row['Model']} | dalis {row['Fold']}: "
          f"UAR {row['UAR before TTA']:.2f} -> {row['UAR after TTA']:.2f} "
          f"({row['Delta UAR (pp)']:+.2f} p. p.); "
          f"WAR {row['WAR before TTA']:.2f} -> {row['WAR after TTA']:.2f} "
          f"({row['Delta WAR (pp)']:+.2f} p. p.)")
    if max(abs(row["Baseline UAR difference (pp)"]), abs(row["Baseline WAR difference (pp)"])) > 0.05:
        print("PASTABA: perskaičiuotas rezultatas be TTA skiriasi nuo ankstesnio (>0,05 p. p.). "
              "TTA lyginamas tik su dabar perskaičiuotu tos pačios būsenos rezultatu. "
              "Skirtumą reikia patikrinti prieš įtraukiant į kursinį.")


def main():
    parser = argparse.ArgumentParser(description="4 modelių DFEW TTA eksperimentas")
    parser.add_argument("--check-only", action="store_true", help="Patikrinti duomenis ir svorių kelius, nevykdant GPU testavimo.")
    args = parser.parse_args()
    keys = list(MODELS)
    if not CLIP_ROOT.is_dir() or not LABEL_ROOT.is_dir():
        raise FileNotFoundError(f"Neteisingas DATA_ROOT: {DATA_ROOT}. Patikrink Clip ir EmoLabel_DataSplit aplankus.")
    tests = test_splits()
    print("Tikrinami ankstesni eksperimentai ir oficialios DFEW imtys...")
    checkpoints = {}
    errors = []
    for key in keys:
        for fold in FOLDS:
            try:
                checkpoints[key, fold] = verify_source(key, fold, tests[fold])
                print(f"OK: {key}, dalis {fold}")
            except (OSError, KeyError, ValueError, TypeError) as err:
                errors.append(f"{key}, dalis {fold}: {err}")
    if errors:
        raise RuntimeError("Prieš paleidžiant pataisyk šiuos trūkumus:\n" + "\n".join(errors))
    if args.check_only:
        for fold in FOLDS:
            VideoFrames(tests[fold])
        print(f"Patikrinti {len(checkpoints)} svorių keliai, imtys ir visų fragmentų kadrų skaičiai. GPU bandymas neatliktas.")
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA nerasta. Naudok tą pačią .venv aplinką, kurioje mokei modelius.")
    print("GPU:", torch.cuda.get_device_name(0), "| AMP:", AMP,
          "| batch:", BATCH_SIZE, "| workers:", NUM_WORKERS,
          "| persistent_workers:", PERSISTENT_WORKERS)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    results = {}
    total = len(keys) * len(FOLDS)
    # Dalis išorėje: tas pats DataLoader (įskaitant gyvus workers) naudojamas
    # visiems keturiems modeliams; GPU vienu metu laikomas vienas modelis.
    for fold in FOLDS:
        test = tests[fold]
        loader = None
        for key in keys:
            ckpt = checkpoints[key, fold]
            print(f"\nBandymas {len(results)+1}/{total} | {MODEL_NAMES[key]} | dalis {fold}/5")
            sig = signature(key, fold, test, ckpt)
            cached = cached_result(key, fold, test, sig)
            if cached is not None:
                print("Užbaigtas ir patikrintas anksčiau, praleidžiamas.")
                results[key, fold] = cached
            else:
                if loader is None:
                    loader = make_loader(VideoFrames(test))
                start = time.perf_counter()
                model = load_model(key, fold, ckpt)
                try:
                    pred, effective_batch = evaluate(model, loader, test, f"{key} | Fold {fold} | TTA")
                    elapsed = time.perf_counter() - start
                    results[key, fold] = save_result(key, fold, test, sig, pred, elapsed, effective_batch)
                finally:
                    del model
                    gc.collect()
                    torch.cuda.empty_cache()
            print_row(results[key, fold][0])
            report(results, keys)
        del loader
        gc.collect()
    print("\nBAIGTA. Modelių mokymas nebuvo vykdomas.")
    print("Atsiųsk tris failus:")
    for name in ("model_summary.csv", "fold_results.csv", "emotion_recall_all.csv"):
        print(OUT_ROOT / name)
    print("TTA poveikio dydis – procentiniai punktai. Neigiami rezultatai taip pat išsaugoti.")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        main()
    except KeyboardInterrupt:
        print("\nSustabdyta. Paleidus vėl, baigti bandymai bus praleisti; nebaigta dalis kartojama.")
