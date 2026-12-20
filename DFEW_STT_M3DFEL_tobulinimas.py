# -*- coding: utf-8 -*-
r"""Papildomas STT ir M3DFEL adaptacijų mokymas DFEW rinkinyje.

Įkelti į DFEW-main\DataParallel. Paleisti:
    .\.venv\Scripts\python.exe DFEW_STT_M3DFEL_tobulinimas.py
Tik patikrinti kelius/dalijimus, nepaleidžiant mokymo:
    .\.venv\Scripts\python.exe DFEW_STT_M3DFEL_tobulinimas.py --check-only

Tęsiama nuo ORIGINALAUS kiekvienos dalies last.pth (5 epochos).
Papildomai iki 10 epochų, pakeista nuostolio funkcija, atsitiktinis horizontalus
klipo atspindėjimas mokant, sumažintas LR. Ankstesnis best.pth yra kandidatas.
Atranka tik pagal validavimo TTA rodiklių (UAR + WAR)/2 vidurkį, 5 epochų kantrybė.
Tik užbaigus visų 10 dalių mokymą testuojama su fiksuotu dviejų vaizdų TTA.
Originalūs failai nekeičiami. Tai žvalgybinis papildomas eksperimentas:
testavimo imtis buvo naudota ankstesniame tyrime, todėl ne nepriklausomas įvertis.
"""
from pathlib import Path
import os
import argparse
import gc
import hashlib
import json
import math
import multiprocessing
import random
import shutil
import sys
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, RandomSampler
from torchvision.models.video import r3d_18, R3D_18_Weights
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image
from tqdm import tqdm

# ===== NUSTATYMAI =====
DATA_ROOT = Path(os.environ.get("DFEW_DATA_ROOT", "data_dfew/DFEW-part2"))
PROJECT_ROOT = Path(__file__).resolve().parent
OUT_ROOT = PROJECT_ROOT / "results_stt_m3dfel_finetune_tta"
CLIP_ROOT = DATA_ROOT / "Clip" / "clip_224x224_16f"
LABEL_ROOT = DATA_ROOT / "EmoLabel_DataSplit"
MODELS = ("stt", "m3dfel")
FOLDS = (1, 2, 3, 4, 5)
MODEL_NAMES = {"stt": "STT (adaptuotas)", "m3dfel": "M3DFEL (adaptuotas)"}
EXPECTED_TEST_N = {1:2341,2:2341,3:2340,4:2339,5:2336}
NFRAME = 16
SIZE = 112
LABEL_BASE = 1
EMOTIONS = ["Džiaugsmas", "Liūdesys", "Neutrali", "Pyktis", "Nuostaba", "Pasibjaurėjimas", "Baimė"]
MEAN = torch.tensor([.43216,.394666,.37645]).view(3,1,1,1)
STD = torch.tensor([.22803,.22145,.216989]).view(3,1,1,1)
SEED = 42
FIRST_EPOCH = 6
MAX_EPOCH = 15
MIN_EXTRA_EPOCHS = 5
PATIENCE = 5
BATCH_SIZE = 8
TEST_BATCH_SIZE = 16
NUM_WORKERS = 4
PERSISTENT_WORKERS = True
AMP = True
LR = 5e-5
LR_GAMMA = .95
FOCAL_GAMMA = 1.0
FLIP_PROB = .5
STT_COMPACT_WEIGHT = .2
MIN_FREE_GB = 8
PROTOCOL = "stt_m3dfel_focal_flip_finetune_tta_v1"
PUBLISHED = {"stt": (54.58,66.65), "m3dfel": (56.10,69.25)}
# Tikslūs ankstesnio mokymo katalogai; ankstesni 5 epochų testavimo rodikliai.
SOURCES = {'stt': {1: ('results/stt_adapted_imagenet_amp_fold1_20261208_022900', 49.86168749441927, 63.34899615548911, None),
         2: ('results/stt_adapted_imagenet_amp_fold2_20261208_025109', 48.70741014126672, 61.38402392140111, None),
         3: ('results/stt_adapted_imagenet_amp_fold3_20261208_031324', 49.899158589952215, 58.88888888888889, None),
         4: ('results/stt_adapted_imagenet_amp_fold4_20261208_033539', 51.70723796329207, 63.23215049166311, None),
         5: ('results/stt_adapted_imagenet_amp_fold5_20261208_035758', 52.56667872495635, 66.0958904109589, None)},
 'm3dfel': {1: ('results/m3dfel_adapted_kinetics_amp_fold1_20261208_055619', 51.137719184703, 60.48697137975224, None),
            2: ('results/m3dfel_adapted_kinetics_amp_fold2_20261208_061608', 49.928394168903225, 61.21315677061085, None),
            3: ('results/m3dfel_adapted_kinetics_amp_fold3_20261208_063552', 53.96649274477659, 63.034188034188034, None),
            4: ('results/m3dfel_adapted_kinetics_amp_fold4_20261208_065538', 54.03021236939543, 63.14664386489953, None),
            5: ('results/m3dfel_adapted_kinetics_amp_fold5_20261208_071527', 53.70616768113472, 63.78424657534247, None)}}

PRIOR_TTA = {'stt': {1: (51.055241886967615, 65.10038445108928),
         2: (49.78261642884679, 62.83639470311832),
         3: (50.55410074579856, 59.52991452991453),
         4: (52.23679102071121, 64.17272338606243),
         5: (53.88457630124642, 67.5513698630137)},
 'm3dfel': {1: (52.45199207673348, 61.939342161469455),
            2: (49.893370324665625, 61.8966253737719),
            3: (55.23606251189038, 64.57264957264958),
            4: (56.2492003510465, 65.45532278751604),
            5: (55.86700947734022, 65.49657534246576)}}

# Ankstesnių modelių architektūros ir imčių tikrinimas.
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

def atomic_csv(df, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)

def atomic_json(data, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)

def validate_predictions(pred, test):
    if not pred.video_name.equals(test.video_name) or not np.array_equal(pred.true.to_numpy(), test.label.to_numpy()):
        raise ValueError("Netinkami testavimo ID arba žymos.")
    for col in ("original_prediction", "flipped_prediction", "tta_prediction"):
        if not pred[col].isin(range(7)).all():
            raise ValueError(f"Netinkamos prognozės: {col}.")


def make_model(key):
    if key == "stt":
        return STTAdapted(pretrained=False)
    if key == "m3dfel":
        return M3DFELAdapted(pretrained=False)
    raise ValueError(f"Nežinomas modelis: {key}")


class VideoFrames(Dataset):
    """CPU saugo uint8 kadrus; normalizuojama tik GPU, mažinant RAM ir IPC sąnaudas."""
    def __init__(self, df):
        self.rows = df.reset_index(drop=True)
        self.paths = []
        self.labels = self.rows.label.to_numpy(dtype=np.int64)
        for name in self.rows.video_name:
            folder = CLIP_ROOT / name
            paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg",".jpeg",".png"})
            if len(paths) != NFRAME:
                raise ValueError(f"Tikėtasi {NFRAME} kadrų, rasta {len(paths)}: {folder}")
            self.paths.append(paths)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        frames = []
        for path in self.paths[idx]:
            with Image.open(path) as im:
                im = im.convert("RGB").resize((SIZE,SIZE), Image.Resampling.BILINEAR)
                frames.append(np.array(im, dtype=np.uint8))
        x = torch.from_numpy(np.stack(frames)).permute(3,0,1,2).contiguous()
        return x, int(self.labels[idx])


def loader_for(ds, batch, training=False, workers=0, generator=None):
    options = dict(batch_size=batch, num_workers=workers, pin_memory=True,
                   persistent_workers=PERSISTENT_WORKERS and workers>0, drop_last=False)
    if workers:
        options["prefetch_factor"] = 1
    if training:
        # Atskiras sampler generatorius: nutraukus mokymą ir atnaujinus,
        # kiekvienos epochos duomenų seka atkuriama nepriklausomai nuo workers starto.
        options["sampler"] = RandomSampler(ds, generator=generator)
        options["generator"] = torch.Generator().manual_seed(SEED)
    else:
        options["shuffle"] = False
    return DataLoader(ds, **options)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def normalize(x):
    return (x.to("cuda", dtype=torch.float32, non_blocking=True).div_(255.0) - GPU_MEAN) / GPU_STD


def augment(x):
    # Visų to paties fragmento 16 kadrų atspindėjimas vienodas.
    mask = torch.rand(x.shape[0], device=x.device) < FLIP_PROB
    x[mask] = x[mask].flip(-1)
    return x


def focal_loss(logits, y, weights):
    logp = F.log_softmax(logits.float(), dim=1)
    logpt = logp.gather(1, y[:,None]).squeeze(1)
    pt = logpt.exp()
    weight = weights[y]
    return (-weight * (1-pt).pow(FOCAL_GAMMA) * logpt).sum() / weight.sum()


def compact_loss(logits, y):
    # Originalaus STT adaptacijos papildomo nuostolio realizacija nekeičiama.
    mask = ~F.one_hot(y, 7).bool()
    p = logits.float()[mask].reshape(-1,6).log_softmax(-1)
    log_u = -math.log(6)
    return .5*((p.exp()*(p-log_u)).sum(1)+(log_u-p).mean(1)).mean()


def train_epoch(key, model, opt, scaler, loader, weights, epoch, fold):
    model.train()
    loss_total = 0.0
    weight_total = 0.0
    for x, y in tqdm(loader,desc=f"{key} | Fold {fold} | epocha {epoch}/{MAX_EPOCH}",unit="batch"):
        x = augment(normalize(x))
        y = y.to("cuda",non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=AMP):
            logits = model(x)
            loss = focal_loss(logits,y,weights)
            if key == "stt":
                loss = loss + STT_COMPACT_WEIGHT*compact_loss(logits,y)
        if not bool(torch.isfinite(loss)):
            raise ValueError(f"Nebaigtinis nuostolis: {key}, fold {fold}, epocha {epoch}")
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        weight = float(weights[y].sum().item())
        loss_total += float(loss.item())*weight
        weight_total += weight
    return loss_total / weight_total


@torch.inference_mode()
def predict_views(model,x,limit):
    originals,flips,averages = [],[],[]
    for chunk in x.split(limit,dim=0):
        xx=normalize(chunk)
        with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=AMP):
            a=model(xx).float()
            b=model(xx.flip(-1)).float()
        if a.shape != (len(chunk),7) or b.shape != a.shape:
            raise ValueError("Netinkamas modelio išvesties dydis.")
        if not bool(torch.isfinite(a).all() & torch.isfinite(b).all()):
            raise ValueError("Prognozėse yra NaN arba Inf.")
        p=(a.softmax(1)+b.softmax(1))*.5
        pred=torch.stack([a.argmax(1),b.argmax(1),p.argmax(1)],dim=1).cpu().tolist()
        originals.extend(row[0] for row in pred)
        flips.extend(row[1] for row in pred)
        averages.extend(row[2] for row in pred)
    return originals,flips,averages


@torch.inference_mode()
def evaluate(model,loader,df,desc):
    model.eval()
    true,orig,flip,tta=[],[],[],[]
    limit=loader.batch_size
    for x,y in tqdm(loader,desc=desc,unit="batch",leave=False):
        while True:
            try:
                a,b,c=predict_views(model,x,limit)
                oom=False
            except torch.cuda.OutOfMemoryError:
                oom=True
            if not oom:
                break
            if limit<=2:
                raise RuntimeError("Nepakanka GPU atminties net testuojant po 2 fragmentus.")
            limit=max(2,limit//2)
            gc.collect()
            torch.cuda.empty_cache()
            print(f"Testavimo/validavimo GPU partija sumažinta iki {limit}.")
        true.extend(y.tolist()); orig.extend(a); flip.extend(b); tta.extend(c)
    if not np.array_equal(true,df.label.to_numpy()):
        raise ValueError("Nesutampa klipų žymų seka.")
    pred=pd.DataFrame({"video_name":df.video_name,"true":true,
                       "original_prediction":orig,"flipped_prediction":flip,"tta_prediction":tta})
    validate_predictions(pred,df)
    return pred,limit


def score_predictions(pred):
    (u0,w0,_),_=metrics(pred.true,pred.original_prediction)
    (u1,w1,_),_=metrics(pred.true,pred.tta_prediction)
    return {"val_UAR":u0,"val_WAR":w0,
            "val_TTA_UAR":u1,"val_TTA_WAR":w1,
            "val_score":(u1+w1)/2}


def atomic_torch(data,path):
    tmp=path.with_suffix(path.suffix+".tmp")
    torch.save(data,tmp)
    tmp.replace(path)


def cpu_model(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def load(path):
    return torch.load(path,map_location="cpu",weights_only=True)


def preliminary(tests):
    data={}
    for key in MODELS:
        for fold in FOLDS:
            # Ankstesnė funkcija tikrina tikslias imtis, architektūros versiją,
            # normalizavimą ir istorinio testo prognozes, jei jos išlikusios.
            best=verify_source(key,fold,tests[fold])
            folder=best.parent
            last=folder/"last.pth"
            if not last.is_file():
                raise FileNotFoundError(f"Trūksta 5 epochos last.pth: {last}")
            train=read_labels(folder/"train_split.csv",base=0)
            val=read_labels(folder/"validation_split.csv",base=0)
            if set(train.label)!=set(range(7)) or set(val.label)!=set(range(7)):
                raise ValueError(f"Trūksta emocijų train/val: {folder}")
            hist=pd.read_csv(folder/"history.csv")
            if hist.epoch.tolist()!=list(range(1,6)) or not np.isfinite(hist[["val_UAR","val_WAR"]].to_numpy()).all():
                raise ValueError(f"Netinkama 5 epochų istorija: {folder}")
            data[key,fold]=(train,val,tests[fold],best,last)
            print(f"OK {key} | Fold {fold}: train {len(train)}, val {len(val)}, test {len(tests[fold])}")
    return data


def cfg_signature(key,fold,data):
    train,val,test,best,last=data
    splits="\n".join(x.to_csv(index=False) for x in (train,val,test))
    return dict(protocol=PROTOCOL,model=key,fold=fold,
                data_root=str(DATA_ROOT.resolve()),splits_sha256=hashlib.sha256(splits.encode()).hexdigest(),
                source_best=str(best.resolve()),source_best_sha256=sha256_file(best),
                source_last=str(last.resolve()),source_last_sha256=sha256_file(last),
                first_epoch=FIRST_EPOCH,max_epoch=MAX_EPOCH,min_extra=MIN_EXTRA_EPOCHS,patience=PATIENCE,
                starting_batch=BATCH_SIZE,test_batch=TEST_BATCH_SIZE,workers=NUM_WORKERS,persistent=PERSISTENT_WORKERS,
                lr=LR,lr_gamma=LR_GAMMA,focal_gamma=FOCAL_GAMMA,flip_p=FLIP_PROB,
                stt_compact=STT_COMPACT_WEIGHT,amp=AMP,seed=SEED,frames=NFRAME,size=SIZE,
                selection="mean_val_TTA_UAR_WAR",pytorch=str(torch.__version__),gpu=torch.cuda.get_device_name(0))


def new_optimizer(model):
    # Sąmoningai perkuriamas optimizatorius: nuostolio funkcija ir LR pakeisti.
    opt=torch.optim.Adam(model.parameters(),lr=LR)
    sched=torch.optim.lr_scheduler.ExponentialLR(opt,gamma=LR_GAMMA)
    scaler=torch.amp.GradScaler("cuda",enabled=AMP)
    return opt,sched,scaler


def write_state(folder,sig,model,opt,sched,scaler,meta):
    atomic_torch(dict(signature=sig,model=model.state_dict(),optimizer=opt.state_dict(),
                      scheduler=sched.state_dict(),scaler=scaler.state_dict(),meta=meta),folder/"last.pth")
    atomic_csv(pd.DataFrame(meta["history"]),folder/"history.csv")


def persist_best(folder,meta):
    atomic_torch({"model":meta["best_model"],"best_epoch":meta["best_epoch"],
                  "best_origin":meta["best_origin"],"best_score":meta["best_score"],
                  "best_validation":meta["best_validation"]},folder/"best.pth")


def finish_run(folder,sig,meta):
    persist_best(folder,meta)
    atomic_csv(pd.DataFrame(meta["history"]),folder/"history.csv")
    atomic_json(dict(signature=sig,complete=True,final_epoch=meta["epoch"],
                     best_epoch=meta["best_epoch"],best_origin=meta["best_origin"],
                     best_score=meta["best_score"],best_validation=meta["best_validation"],
                     effective_batch=meta["batch_size"],seconds=meta["seconds"],
                     best_sha256=sha256_file(folder/"best.pth")),folder/"training_complete.json")


def init_run(key,fold,data,folder,sig,val_loader):
    train,val,test,best,last=data
    seed_all(SEED+fold)
    model=make_model(key)
    old_best=load(best)
    model.load_state_dict(old_best,strict=True)
    del old_best
    model.to("cuda")
    pred,_=evaluate(model,val_loader,val,f"{key} {fold} | ankstesnio geriausio modelio validavimas")
    base=score_predictions(pred)
    best_model=cpu_model(model)
    hist=pd.read_csv(best.parent/"history.csv")
    old_best_epoch=int(hist.loc[hist.val_UAR.idxmax(),"epoch"])
    state=load(last)
    if state.get("epoch")!=5 or "model" not in state:
        raise ValueError(f"last.pth nėra 5 epochos būsena: {last}")
    model.load_state_dict(state["model"],strict=True)
    del state
    opt,sched,scaler=new_optimizer(model)
    meta=dict(epoch=5,best_model=best_model,best_epoch=old_best_epoch,
              best_origin="original_5_epoch_run",best_score=base["val_score"],
              best_validation=base,wait=0,finished=False,batch_size=BATCH_SIZE,seconds=0.0,
              history=[dict(epoch=old_best_epoch,stage="original_best",**base,train_loss=None,
                            lr=None,seconds=0.0,batch_size=None)])
    print(f"Ankstesnis validavimo TTA: UAR={base['val_TTA_UAR']:.2f}%, WAR={base['val_TTA_WAR']:.2f}%")
    write_state(folder,sig,model,opt,sched,scaler,meta)
    persist_best(folder,meta)
    return model,opt,sched,scaler,meta


def resume_run(key,folder,sig):
    state=load(folder/"last.pth")
    if state.get("signature")!=sig:
        raise ValueError(f"Pasikeitė parametrai arba ankstesni failai: {folder}. Nekeičiami seni rezultatai.")
    meta=state["meta"]
    if not 5<=meta["epoch"]<=MAX_EPOCH:
        raise ValueError("Neteisinga išsaugota epocha.")
    if meta["finished"]:
        # Jei nutraukta tarp last.pth ir statuso išsaugojimo, atkuriame baigties failus.
        finish_run(folder,sig,meta)
        return None
    model=make_model(key)
    model.load_state_dict(state["model"],strict=True)
    model.to("cuda")
    opt,sched,scaler=new_optimizer(model)
    opt.load_state_dict(state["optimizer"])
    sched.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    del state
    return model,opt,sched,scaler,meta


def valid_status(folder,sig):
    path=folder/"training_complete.json"
    if not path.is_file():
        return None
    status=json.loads(path.read_text(encoding="utf-8"))
    if status.get("signature")!=sig:
        raise ValueError(f"Neatitinka mokymo parašas: {folder}. Pasirink kitą OUT_ROOT pakeistiems nustatymams.")
    if not status.get("complete") or status.get("best_sha256")!=sha256_file(folder/"best.pth"):
        raise ValueError(f"Neatitinka užbaigto bandymo svoriai: {folder}")
    return status


def train_fold(key,fold,data,sig):
    folder=OUT_ROOT/key/f"fold_{fold}"
    folder.mkdir(parents=True,exist_ok=True)
    if valid_status(folder,sig) is not None:
        print("Mokymas jau užbaigtas ir patikrintas, praleidžiamas.")
        return
    train,val,test,best,last=data
    val_loader=loader_for(VideoFrames(val),BATCH_SIZE,workers=0)
    if (folder/"last.pth").is_file():
        resumed=resume_run(key,folder,sig)
        if resumed is None:
            return
        model,opt,sched,scaler,meta=resumed
        del resumed
        print(f"Tęsiama nuo {meta['epoch']+1} epochos.")
    else:
        model,opt,sched,scaler,meta=init_run(key,fold,data,folder,sig,val_loader)
    train_ds=VideoFrames(train)
    sampler_generator=torch.Generator()
    train_loader=loader_for(train_ds,meta["batch_size"],True,NUM_WORKERS,sampler_generator)
    counts=np.bincount(train.label.to_numpy(),minlength=7)
    weights=1/np.sqrt(counts.astype(np.float64))
    weights=torch.tensor(weights/weights.mean(),dtype=torch.float32,device="cuda")
    while not meta["finished"]:
        epoch=meta["epoch"]+1
        seed_all(SEED+1000*fold+epoch)
        sampler_generator.manual_seed(SEED+1000*fold+epoch)
        start=time.perf_counter()
        lr=float(opt.param_groups[0]["lr"])
        try:
            loss=train_epoch(key,model,opt,scaler,train_loader,weights,epoch,fold)
            oom=False
        except torch.cuda.OutOfMemoryError:
            oom=True
        if oom:
            # Atkartojame VISĄ nebaigtą epochą iš paskutinio checkpointo.
            old_batch=meta["batch_size"]
            if old_batch<=2:
                raise RuntimeError("GPU atminties nepakanka mokant net batch=2.")
            reduced=max(2,old_batch//2)
            del model,opt,sched,scaler,meta,train_loader
            gc.collect()
            torch.cuda.empty_cache()
            restored=resume_run(key,folder,sig)
            if restored is None:
                raise RuntimeError("Netikėta užbaigta būsena po OOM.")
            model,opt,sched,scaler,meta=restored
            del restored
            meta["batch_size"]=reduced
            train_loader=loader_for(train_ds,reduced,True,NUM_WORKERS,sampler_generator)
            print(f"GPU atminties trūkumas: batch {old_batch} -> {reduced}, epocha kartojama.")
            continue
        opt.zero_grad(set_to_none=True)
        pred,_=evaluate(model,val_loader,val,f"{key} {fold} | validavimas")
        scores=score_predictions(pred)
        elapsed=time.perf_counter()-start
        row=dict(epoch=epoch,stage="fine_tune",train_loss=loss,lr=lr,seconds=elapsed,
                 batch_size=meta["batch_size"],**scores)
        meta["history"].append(row)
        meta["epoch"]=epoch
        meta["seconds"]+=elapsed
        better=scores["val_score"]>meta["best_score"]+1e-10
        if better:
            meta.update(best_score=scores["val_score"],best_epoch=epoch,
                        best_origin="fine_tuned",best_validation=scores,
                        best_model=cpu_model(model),wait=0)
        else:
            meta["wait"]+=1
        sched.step()
        meta["finished"]=(epoch>=MAX_EPOCH or
                          (epoch-FIRST_EPOCH+1>=MIN_EXTRA_EPOCHS and meta["wait"]>=PATIENCE))
        write_state(folder,sig,model,opt,sched,scaler,meta)
        if better:
            persist_best(folder,meta)
        print(f"{key} dalis {fold}, epocha {epoch}, "
              f"val TTA UAR {scores['val_TTA_UAR']:.2f}% | WAR {scores['val_TTA_WAR']:.2f}% | "
              f"geriausia {meta['best_epoch']} ({meta['best_origin']}) | {elapsed/60:.1f} min")
    finish_run(folder,sig,meta)
    del model,opt,sched,scaler,meta,train_loader,val_loader,weights
    gc.collect()
    torch.cuda.empty_cache()


def test_metrics(key,fold,pred,status,elapsed,batch):
    (u0,w0,r0),cm0=metrics(pred.true,pred.original_prediction)
    (u,w,r),cm=metrics(pred.true,pred.tta_prediction)
    prev_u,prev_w=PRIOR_TTA[key][fold]
    row={"Model":MODEL_NAMES[key],"Key":key,"Fold":fold,"Test N":len(pred),
         "Final training epoch":status["final_epoch"],"Best epoch":status["best_epoch"],
         "Best origin":status["best_origin"],"Train batch size":status["effective_batch"],
         "Prior TTA UAR":prev_u,"Prior TTA WAR":prev_w,
         "UAR without TTA":u0,"WAR without TTA":w0,"UAR":u,"WAR":w,
         "Delta UAR vs prior TTA (pp)":u-prev_u,"Delta WAR vs prior TTA (pp)":w-prev_w,
         "Training seconds":status["seconds"],"Test seconds":elapsed,"Test batch size":batch}
    per_class=pd.DataFrame({"Model":MODEL_NAMES[key],"Key":key,"Fold":fold,"Emotion":EMOTIONS,
                            "N":cm.sum(1),"Recall without TTA (%)":r0,"Recall with TTA (%)":r})
    return row,per_class,cm0,cm


def test_fold(key,fold,data,sig):
    folder=OUT_ROOT/key/f"fold_{fold}"
    test=data[2]
    status=valid_status(folder,sig)
    if status is None:
        raise RuntimeError("Mokymas nebaigtas.")
    flag=folder/"test_complete.json"
    path=folder/"test_predictions.csv"
    if flag.is_file():
        info=json.loads(flag.read_text(encoding="utf-8"))
        if info.get("best_sha256")!=status["best_sha256"] or info.get("predictions_sha256")!=sha256_file(path):
            raise ValueError(f"Pasikeitė užbaigto testo turinys: {folder}")
        pred=pd.read_csv(path,dtype={"video_name":str})
        validate_predictions(pred,test)
        return test_metrics(key,fold,pred,status,info["seconds"],info["batch_size"])
    start=time.perf_counter()
    model=make_model(key)
    ckpt=load(folder/"best.pth")
    model.load_state_dict(ckpt["model"],strict=True)
    del ckpt
    model.to("cuda")
    loader=loader_for(VideoFrames(test),TEST_BATCH_SIZE,workers=NUM_WORKERS)
    try:
        pred,batch=evaluate(model,loader,test,f"{key} {fold} | galutinis testavimas + TTA")
    finally:
        del model,loader
        gc.collect()
        torch.cuda.empty_cache()
    elapsed=time.perf_counter()-start
    row,recall,cm0,cm=test_metrics(key,fold,pred,status,elapsed,batch)
    atomic_csv(pred,path)
    atomic_csv(pd.DataFrame([row]),folder/"test_metrics.csv")
    atomic_csv(recall,folder/"emotion_recall.csv")
    np.savetxt(folder/"confusion_matrix_without_tta.csv",cm0,fmt="%d",delimiter=",")
    np.savetxt(folder/"confusion_matrix.csv",cm,fmt="%d",delimiter=",")
    atomic_json({"best_sha256":status["best_sha256"],"predictions_sha256":sha256_file(path),
                 "seconds":elapsed,"batch_size":batch},flag)
    return row,recall,cm0,cm


def report(results):
    if not results:
        return
    pairs=sorted(results,key=lambda p:(MODELS.index(p[0]),p[1]))
    rows=pd.DataFrame([results[p][0] for p in pairs])
    atomic_csv(rows,OUT_ROOT/"fold_results.csv")
    atomic_csv(pd.concat([results[p][1] for p in pairs],ignore_index=True),OUT_ROOT/"emotion_recall_folds.csv")
    summary=[]; all_recall=[]
    for key in MODELS:
        group=rows[rows.Key==key]
        available=[p for p in pairs if p[0]==key]
        info={"Model":MODEL_NAMES[key],"Key":key,"Folds":len(available),"Status":"Incomplete"}
        if len(available)==5:
            info["Status"]="Complete"
            for name in ("Prior TTA UAR","Prior TTA WAR","UAR without TTA","WAR without TTA","UAR","WAR",
                         "Delta UAR vs prior TTA (pp)","Delta WAR vs prior TTA (pp)"):
                info[name]=float(group[name].mean())
            info["UAR SD"]=float(group.UAR.std(ddof=1))
            info["WAR SD"]=float(group.WAR.std(ddof=1))
            pu,pw=PUBLISHED[key]
            info.update({"Published UAR":pu,"Published WAR":pw,
                         "Difference to published UAR (pp)":info["UAR"]-pu,
                         "Difference to published WAR (pp)":info["WAR"]-pw,
                         "Training seconds":float(group["Training seconds"].sum()),
                         "Test seconds":float(group["Test seconds"].sum()),
                         "Fine-tuned folds selected":int((group["Best origin"]=="fine_tuned").sum())})
            cm0=np.sum([results[p][2] for p in available],axis=0)
            cm=np.sum([results[p][3] for p in available],axis=0)
            if cm.sum()!=11697 or cm0.sum()!=11697:
                raise ValueError("Suminė testavimo imtis turi būti 11 697.")
            (pu0,pw0,r0),(pu1,pw1,r)=cm_metrics(cm0),cm_metrics(cm)
            info.update({"Pooled UAR":pu1,"Pooled WAR":pw1})
            recall=pd.DataFrame({"Model":MODEL_NAMES[key],"Key":key,"Emotion":EMOTIONS,
                                 "N":cm.sum(1),"Recall without TTA (%)":r0,"Recall with TTA (%)":r})
            atomic_csv(recall,OUT_ROOT/key/"emotion_recall_all.csv")
            atomic_csv(group,OUT_ROOT/key/"fold_results.csv")
            atomic_csv(pd.DataFrame([info]),OUT_ROOT/key/"model_summary.csv")
            np.savetxt(OUT_ROOT/key/"confusion_matrix_all.csv",cm,fmt="%d",delimiter=",")
            np.savetxt(OUT_ROOT/key/"confusion_matrix_all_without_tta.csv",cm0,fmt="%d",delimiter=",")
            all_recall.append(recall)
        summary.append(info)
    atomic_csv(pd.DataFrame(summary),OUT_ROOT/"model_summary.csv")
    if all_recall:
        atomic_csv(pd.concat(all_recall,ignore_index=True),OUT_ROOT/"emotion_recall_all.csv")
    print(f"Išsaugoti {len(results)}/10 testavimo bandymų.")


def main():
    global GPU_MEAN,GPU_STD
    parser=argparse.ArgumentParser(description="DFEW STT + M3DFEL papildomas mokymas")
    parser.add_argument("--check-only",action="store_true",help="Patikrina imtis bei checkpointų buvimą, be mokymo.")
    args=parser.parse_args()
    if not CLIP_ROOT.is_dir() or not LABEL_ROOT.is_dir():
        raise FileNotFoundError(f"Patikrink DATA_ROOT: {DATA_ROOT}")
    data=preliminary(test_splits())
    if args.check_only:
        for key in MODELS:
            for fold in FOLDS:
                train,val,test,best,last=data[key,fold]
                for df in (train,val,test):
                    VideoFrames(df)
        print("OK: 10 bandymų, duomenų dalys ir kadrų skaičiai patikrinti. Mokymas nebuvo paleistas.")
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA nerasta. Naudok ankstesnę .venv su PyTorch CUDA.")
    GPU_MEAN=MEAN.to("cuda")
    GPU_STD=STD.to("cuda")
    OUT_ROOT.mkdir(parents=True,exist_ok=True)
    free=shutil.disk_usage(OUT_ROOT).free/(1024**3)
    if free<MIN_FREE_GB:
        raise OSError(f"Laisva tik {free:.1f} GB. Prieš bandymą palik bent {MIN_FREE_GB} GB.")
    print("GPU:",torch.cuda.get_device_name(0),"| AMP:",AMP,"| train batch:",BATCH_SIZE,
          "| test batch:",TEST_BATCH_SIZE,"| workers:",NUM_WORKERS,"| persistent:",PERSISTENT_WORKERS)
    signatures={}
    for key in MODELS:
        for fold in FOLDS:
            signatures[key,fold]=cfg_signature(key,fold,data[key,fold])
    # Jokio testavimo rezultatų naudojimo atrenkant epochą.
    for index,(key,fold) in enumerate([(k,f) for k in MODELS for f in FOLDS],1):
        print(f"\nMOKYMAS {index}/10 | {key} | Fold {fold}/5")
        train_fold(key,fold,data[key,fold],signatures[key,fold])
    print("\nVisos 10 dalių užbaigtos. Pradedamas galutinis testavimas (su TTA ir be jo).")
    results={}
    for key in MODELS:
        for fold in FOLDS:
            result=test_fold(key,fold,data[key,fold],signatures[key,fold])
            results[key,fold]=result
            row=result[0]
            print(f"{key}, fold {fold}: UAR {row['UAR']:.2f}% | WAR {row['WAR']:.2f}%")
            report(results)
    print("\nBAIGTA. Atsiųsk:")
    for name in ("model_summary.csv","fold_results.csv","emotion_recall_all.csv"):
        print(OUT_ROOT/name)
    print(pd.read_csv(OUT_ROOT/"model_summary.csv")[["Model","UAR","WAR","Delta UAR vs prior TTA (pp)",
          "Delta WAR vs prior TTA (pp)","Difference to published UAR (pp)","Difference to published WAR (pp)"]].round(2).to_string(index=False))


if __name__=="__main__":
    multiprocessing.freeze_support()
    if hasattr(sys.stdout,"reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8",errors="replace")
    try:
        main()
    except KeyboardInterrupt:
        print("\nSustabdyta. Paleidus vėl bus tęsiama nuo paskutinės užbaigtos išsaugotos epochos.")
