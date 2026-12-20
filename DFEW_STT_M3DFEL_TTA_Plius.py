# -*- coding: utf-8 -*-
r"""STT ir M3DFEL: kelių TTA variantų palyginimas be papildomo mokymo.

Paleisti iš DFEW-main\DataParallel:
    .\.venv\Scripts\python.exe DFEW_STT_M3DFEL_TTA_Plius.py
Patikra be GPU skaičiavimų:
    .\.venv\Scripts\python.exe DFEW_STT_M3DFEL_TTA_Plius.py --check-only

Naudojami iš results_stt_m3dfel_finetune_tta išsaugoti best.pth.
Kiekvienos dalies TTA variantas parenkamas TIK pagal tos dalies validavimo
(UAR+WAR)/2, įtraukiant ankstesnį 2 vaizdų TTA kaip kandidatą.
Visos 10 atrankų užbaigiamos prieš testuojant; testuojamas tik pasirinktas
variantas ir fiksuotas 2 vaizdų atskaitos variantas. Testavimo imtis buvo
naudota ankstesniame tyrime, todėl tai žvalgybinis palyginimas, ne nepriklausomas
išorinis patvirtinimas. Net neigiami pokyčiai išsaugomi.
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
from torch.utils.data import Dataset, DataLoader, RandomSampler
from torchvision.models.video import r3d_18, R3D_18_Weights
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image
from tqdm import tqdm

# ===== NUSTATYMAI =====
DATA_ROOT = Path(os.environ.get("DFEW_DATA_ROOT", "data_dfew/DFEW-part2"))
PROJECT_ROOT = Path(__file__).resolve().parent
TRAINED_ROOT = PROJECT_ROOT / "results_stt_m3dfel_finetune_tta"
OUT_ROOT = PROJECT_ROOT / "results_stt_m3dfel_tta_plus"
CLIP_ROOT = DATA_ROOT / "Clip" / "clip_224x224_16f"
LABEL_ROOT = DATA_ROOT / "EmoLabel_DataSplit"
MODELS = ("stt", "m3dfel")
FOLDS = (1, 2, 3, 4, 5)
MODEL_NAMES = {"stt": "STT (adaptuotas)", "m3dfel": "M3DFEL (adaptuotas)"}
EXPECTED_TEST_N = {1:2341,2:2341,3:2340,4:2339,5:2336}
NFRAME = 16
SIZE = 112
LABEL_BASE = 1
SEED = 42
EMOTIONS = ["Džiaugsmas", "Liūdesys", "Neutrali", "Pyktis", "Nuostaba", "Pasibjaurėjimas", "Baimė"]
MEAN = torch.tensor([.43216,.394666,.37645]).view(3,1,1,1)
STD = torch.tensor([.22803,.22145,.216989]).view(3,1,1,1)
BATCH_SIZE = 16
NUM_WORKERS = 4
PERSISTENT_WORKERS = True
AMP = True
PUBLISHED = {"stt": (54.58,66.65), "m3dfel": (56.10,69.25)}
PROTOCOL = "tta_plus_val_selection_4pairs_v1"
# Kiekvienas variantas yra transformuoto klipo ir jo horizontalaus atspindžio pora.
GROUPS = ("original", "zoom95", "zoom90", "zoomout95")
# Iš anksto fiksuojami 7 kandidatai. Kiekvieno kandidato visų vaizdų
# softmax tikimybės vidurkinamos vienodais svoriais.
CANDIDATES = {
    "TTA_2_original": ("original",),
    "TTA_4_zoom95": ("original","zoom95"),
    "TTA_4_zoom90": ("original","zoom90"),
    "TTA_4_zoomout95": ("original","zoomout95"),
    "TTA_6_zoom95_zoom90": ("original","zoom95","zoom90"),
    "TTA_6_zoom95_zoomout95": ("original","zoom95","zoomout95"),
    "TTA_8_all": GROUPS,
}
BASELINE = "TTA_2_original"
ORIGINAL_SOURCES = {'stt': {1: 'results/stt_adapted_imagenet_amp_fold1_20261208_022900',
         2: 'results/stt_adapted_imagenet_amp_fold2_20261208_025109',
         3: 'results/stt_adapted_imagenet_amp_fold3_20261208_031324',
         4: 'results/stt_adapted_imagenet_amp_fold4_20261208_033539',
         5: 'results/stt_adapted_imagenet_amp_fold5_20261208_035758'},
 'm3dfel': {1: 'results/m3dfel_adapted_kinetics_amp_fold1_20261208_055619',
            2: 'results/m3dfel_adapted_kinetics_amp_fold2_20261208_061608',
            3: 'results/m3dfel_adapted_kinetics_amp_fold3_20261208_063552',
            4: 'results/m3dfel_adapted_kinetics_amp_fold4_20261208_065538',
            5: 'results/m3dfel_adapted_kinetics_amp_fold5_20261208_071527'}}

PRIOR = {'stt': {1: {'uar': 53.93627879979927, 'war': 65.95472020504059, 'best_epoch': 8, 'best_origin': 'fine_tuned', 'final_epoch': 13},
         2: {'uar': 53.04965483036652, 'war': 64.97223408799658, 'best_epoch': 12, 'best_origin': 'fine_tuned', 'final_epoch': 15},
         3: {'uar': 54.517098831328944, 'war': 65.0, 'best_epoch': 8, 'best_origin': 'fine_tuned', 'final_epoch': 13},
         4: {'uar': 53.65246569662209, 'war': 66.05386917486105, 'best_epoch': 6, 'best_origin': 'fine_tuned', 'final_epoch': 11},
         5: {'uar': 56.71419452879586, 'war': 68.53595890410958, 'best_epoch': 15, 'best_origin': 'fine_tuned', 'final_epoch': 15}},
 'm3dfel': {1: {'uar': 53.98115455498836, 'war': 64.20333190944041, 'best_epoch': 8, 'best_origin': 'fine_tuned', 'final_epoch': 13},
            2: {'uar': 54.18800803372215, 'war': 63.98974797095258, 'best_epoch': 6, 'best_origin': 'fine_tuned', 'final_epoch': 11},
            3: {'uar': 55.44933271439936, 'war': 68.58974358974359, 'best_epoch': 7, 'best_origin': 'fine_tuned', 'final_epoch': 12},
            4: {'uar': 56.52803122426192, 'war': 66.82342881573322, 'best_epoch': 7, 'best_origin': 'fine_tuned', 'final_epoch': 12},
            5: {'uar': 55.86700947734022,
                'war': 65.49657534246576,
                'best_epoch': 4,
                'best_origin': 'original_5_epoch_run',
                'final_epoch': 10}}}

# Ankstesnės modelių architektūros ir duomenų paruošimas.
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

def atomic_csv(df, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)

def atomic_json(data, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)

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

def normalize(x):
    return (x.to("cuda", dtype=torch.float32, non_blocking=True).div_(255.0) - GPU_MEAN) / GPU_STD

def load(path):
    return torch.load(path,map_location="cpu",weights_only=True)


def run_dir(key,fold):
    return OUT_ROOT/key/f"fold_{fold}"


def preflight(key,fold,test):
    original=PROJECT_ROOT/ORIGINAL_SOURCES[key][fold]
    folder=TRAINED_ROOT/key/f"fold_{fold}"
    checkpoint=folder/"best.pth"
    status=json.loads((folder/"training_complete.json").read_text(encoding="utf-8"))
    sig=status["signature"]
    prev=PRIOR[key][fold]
    expected={"best_epoch":prev["best_epoch"],"best_origin":prev["best_origin"],"final_epoch":prev["final_epoch"]}
    if not status.get("complete") or any(status.get(k)!=v for k,v in expected.items()):
        raise ValueError(f"Nesutampa ankstesnio mokymo būsena: {folder}")
    if sig.get("model")!=key or sig.get("fold")!=fold or sig.get("protocol")!="stt_m3dfel_focal_flip_finetune_tta_v1":
        raise ValueError(f"Nesutampa ankstesnio mokymo protokolas: {folder}")
    best_hash=sha256_file(checkpoint)
    if status.get("best_sha256")!=best_hash:
        raise ValueError(f"Pasikeitę išsaugoti svoriai: {checkpoint}")
    train=read_labels(original/"train_split.csv",base=0)
    val=read_labels(original/"validation_split.csv",base=0)
    full_train=read_labels(LABEL_ROOT/"train(single-labeled)"/f"set_{fold}.csv")
    train_ids,val_ids,test_ids=set(train.video_name),set(val.video_name),set(test.video_name)
    if train_ids&val_ids or (train_ids|val_ids)&test_ids:
        raise ValueError("Mokymo, validavimo ir testavimo imtys persidengia.")
    actual=pd.concat([train,val]).sort_values("video_name").reset_index(drop=True)
    expected=full_train.sort_values("video_name").reset_index(drop=True)
    if not actual.equals(expected):
        raise ValueError(f"Neatitinka ankstesnės mokymo/validavimo imtys: {original}")
    if set(val.label)!=set(range(7)):
        raise ValueError("Validavimo imtyje trūksta emocijos.")
    splits="\n".join(x.to_csv(index=False) for x in (train,val,test))
    split_hash=hashlib.sha256(splits.encode()).hexdigest()
    if sig.get("splits_sha256")!=split_hash:
        raise ValueError(f"Pasikeitė ankstesnio eksperimento duomenų dalys: {folder}")
    # Patikriname senus testavimo failus ir rezultatų atitikimą.
    old_pred=folder/"test_predictions.csv"
    old_flag=json.loads((folder/"test_complete.json").read_text(encoding="utf-8"))
    if old_flag.get("best_sha256")!=best_hash or old_flag.get("predictions_sha256")!=sha256_file(old_pred):
        raise ValueError(f"Neatitinka ankstesnio testo failai: {folder}")
    old=pd.read_csv(old_pred,dtype={"video_name":str})
    if not old.video_name.equals(test.video_name) or not np.array_equal(old.true.to_numpy(),test.label.to_numpy()):
        raise ValueError(f"Neatitinka ankstesnio testo imtis: {folder}")
    (u,w,_),_=metrics(old.true,old.tta_prediction)
    if not np.allclose([u,w],[prev["uar"],prev["war"]],atol=1e-6,rtol=0):
        raise ValueError(f"Neatitinka ankstesnio testo suvestinė: {folder}")
    return val,test,checkpoint,best_hash,split_hash


def signature(key,fold,data):
    val,test,checkpoint,best_hash,split_hash=data
    return {"protocol":PROTOCOL,"model":key,"fold":fold,
            "checkpoint":str(checkpoint.resolve()),"checkpoint_sha256":best_hash,
            "split_sha256":split_hash,"data_root":str(DATA_ROOT.resolve()),
            "frames":NFRAME,"size":SIZE,"batch":BATCH_SIZE,"workers":NUM_WORKERS,
            "persistent":PERSISTENT_WORKERS,"amp":AMP,"candidates":{k:list(v) for k,v in CANDIDATES.items()},
            "gpu":torch.cuda.get_device_name(0),"pytorch":str(torch.__version__)}


def transformed(x,group):
    # x: normalizuoti RGB klipai [B,C,T,H,W]. Kadrų laiko seka nekeičiama.
    if group=="original":
        return x
    b,c,t,h,w=x.shape
    frames=x.transpose(1,2).reshape(b*t,c,h,w)
    if group in ("zoom95","zoom90"):
        factor=.95 if group=="zoom95" else .90
        ch,cw=round(h*factor),round(w*factor)
        top,left=(h-ch)//2,(w-cw)//2
        frames=frames[:,:,top:top+ch,left:left+cw]
        frames=F.interpolate(frames,size=(h,w),mode="bilinear",align_corners=False)
    elif group=="zoomout95":
        ch,cw=round(h*.95),round(w*.95)
        frames=F.interpolate(frames,size=(ch,cw),mode="bilinear",align_corners=False)
        top,left=(h-ch)//2,(w-cw)//2
        frames=F.pad(frames,(left,w-cw-left,top,h-ch-top),mode="replicate")
    else:
        raise ValueError(f"Nežinoma transformacija: {group}")
    return frames.reshape(b,t,c,h,w).transpose(1,2).contiguous()


@torch.inference_mode()
def batch_group_probs(model,x,groups,limit):
    out={g:[] for g in groups}
    for chunk in x.split(limit,dim=0):
        xnorm=normalize(chunk)
        for group in groups:
            view=transformed(xnorm,group)
            with torch.autocast(device_type="cuda",dtype=torch.float16,enabled=AMP):
                a=model(view).float()
                b=model(view.flip(-1)).float()
            if a.shape!=(len(chunk),7) or b.shape!=a.shape:
                raise ValueError("Modelis negrąžino 7 klasių balų.")
            prob=(a.softmax(1)+b.softmax(1))*.5
            if not bool(torch.isfinite(prob).all()):
                raise ValueError("Prognozėse yra NaN arba Inf.")
            out[group].append(prob.cpu().numpy())
    return {g:np.concatenate(parts,axis=0) for g,parts in out.items()}


@torch.inference_mode()
def collect_probs(key,fold,df,checkpoint,groups,desc):
    model=make_model(key)
    state=load(checkpoint)
    if state.get("best_epoch")!=PRIOR[key][fold]["best_epoch"] or state.get("best_origin")!=PRIOR[key][fold]["best_origin"]:
        raise ValueError(f"Neatitinka ankstesnio geriausio modelio metaduomenys: {checkpoint}")
    model.load_state_dict(state["model"],strict=True)
    del state
    model.to("cuda").eval()
    loader=loader_for(VideoFrames(df),BATCH_SIZE,workers=NUM_WORKERS)
    true,parts=[],{g:[] for g in groups}
    limit=BATCH_SIZE
    try:
        for x,y in tqdm(loader,desc=desc,unit="batch"):
            while True:
                try:
                    probs=batch_group_probs(model,x,groups,limit)
                    oom=False
                except torch.cuda.OutOfMemoryError:
                    oom=True
                if not oom:
                    break
                if limit<=2:
                    raise RuntimeError("GPU atminties nepakanka net partijai po 2.")
                limit=max(2,limit//2)
                gc.collect()
                torch.cuda.empty_cache()
                print(f"GPU partija sumažinta iki {limit}.")
            true.extend(y.tolist())
            for g in groups:
                parts[g].append(probs[g])
    finally:
        del model,loader
        gc.collect()
        torch.cuda.empty_cache()
    if not np.array_equal(true,df.label.to_numpy()):
        raise ValueError("Nesutampa prognozių seka.")
    probs={g:np.concatenate(parts[g],axis=0) for g in groups}
    for g,p in probs.items():
        if p.shape!=(len(df),7) or not np.isfinite(p).all() or not np.allclose(p.sum(1),1,atol=1e-5):
            raise ValueError(f"Netinkamos tikimybės: {g}")
    return probs,limit


def predict_candidate(probs,name):
    groups=CANDIDATES[name]
    return np.mean(np.stack([probs[g] for g in groups],axis=0),axis=0).argmax(1)


def candidate_scores(true,probs):
    rows=[]
    for name,groups in CANDIDATES.items():
        pred=predict_candidate(probs,name)
        (uar,war,_),_=metrics(true,pred)
        rows.append({"Variant":name,"Views":len(groups)*2,"UAR":uar,"WAR":war,"Score":(uar+war)/2})
    # Jei balai sutampa, renkamasi mažiau vaizdų, tada ankstesnis kandidatų eiliškumas.
    table=pd.DataFrame(rows)
    best=table.sort_values(["Score","Views"],ascending=[False,True],kind="stable").iloc[0]
    return table,str(best.Variant)


def atomic_npz(path,**arrays):
    tmp=path.with_suffix(".npz.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,**arrays)
    tmp.replace(path)


def select_fold(key,fold,data,sig):
    folder=run_dir(key,fold)
    folder.mkdir(parents=True,exist_ok=True)
    flag=folder/"selection.json"
    score_file=folder/"validation_candidates.csv"
    probs_file=folder/"validation_probabilities.npz"
    val,test,checkpoint,best_hash,split_hash=data
    if flag.is_file():
        saved=json.loads(flag.read_text(encoding="utf-8"))
        if saved.get("signature")!=sig:
            raise ValueError(f"Pasikeitė TTA nustatymai: {folder}. Naudok naują OUT_ROOT.")
        if saved.get("scores_sha256")!=sha256_file(score_file) or saved.get("probabilities_sha256")!=sha256_file(probs_file):
            raise ValueError(f"Pasikeitę validavimo rezultatai: {folder}")
        # Atkuriame atranką pagal tikimybes ir tas pačias validavimo žymas.
        with np.load(probs_file,allow_pickle=False) as archive:
            if not np.array_equal(archive["video_name"],val.video_name.to_numpy(dtype=str)) or not np.array_equal(archive["true"],val.label.to_numpy()):
                raise ValueError("Neatitinka validavimo klipai.")
            probs={g:archive[g] for g in GROUPS}
        table,chosen=candidate_scores(val.label.to_numpy(),probs)
        if chosen!=saved.get("selected"):
            raise ValueError(f"Neatitinka saugoma TTA atranka: {folder}")
        print(f"Validavimas jau baigtas: {key} {fold} -> {chosen}")
        return saved,table
    start=time.perf_counter()
    probs,batch=collect_probs(key,fold,val,checkpoint,GROUPS,f"{key} | Fold {fold} | 8 vaizdų validavimas")
    table,chosen=candidate_scores(val.label.to_numpy(),probs)
    atomic_csv(table,score_file)
    atomic_npz(probs_file,video_name=val.video_name.to_numpy(dtype=str),true=val.label.to_numpy(),**probs)
    base=table[table.Variant==BASELINE].iloc[0]
    best=table[table.Variant==chosen].iloc[0]
    rec={"signature":sig,"selected":chosen,"selected_views":int(best.Views),
         "validation_baseline_uar":float(base.UAR),"validation_baseline_war":float(base.WAR),
         "validation_selected_uar":float(best.UAR),"validation_selected_war":float(best.WAR),
         "seconds":time.perf_counter()-start,"effective_batch":batch,
         "scores_sha256":sha256_file(score_file),"probabilities_sha256":sha256_file(probs_file)}
    atomic_json(rec,flag)
    print(f"Parinkta {key}, dalis {fold}: {chosen} | "
          f"val UAR {best.UAR:.2f}%, WAR {best.WAR:.2f}%")
    return rec,table


def validate_predictions(pred,df):
    if not pred.video_name.equals(df.video_name) or not np.array_equal(pred.true.to_numpy(),df.label.to_numpy()):
        raise ValueError("Netinkami testavimo ID arba žymos.")
    for col in ("baseline_prediction","selected_prediction"):
        if not pred[col].isin(range(7)).all():
            raise ValueError(f"Netinkamos prognozės: {col}")


def test_record(key,fold,pred,selection,elapsed,batch):
    (u0,w0,r0),cm0=metrics(pred.true,pred.baseline_prediction)
    (u,w,r),cm=metrics(pred.true,pred.selected_prediction)
    prev=PRIOR[key][fold]
    row={"Model":MODEL_NAMES[key],"Key":key,"Fold":fold,"Test N":len(pred),
         "Variant":selection["selected"],"Views":selection["selected_views"],
         "Historical TTA UAR":prev["uar"],"Historical TTA WAR":prev["war"],
         "Baseline UAR":u0,"Baseline WAR":w0,"UAR":u,"WAR":w,
         "Delta UAR (pp)":u-u0,"Delta WAR (pp)":w-w0,
         "Baseline UAR difference (pp)":u0-prev["uar"],"Baseline WAR difference (pp)":w0-prev["war"],
         "Validation seconds":selection["seconds"],"Test seconds":elapsed,"Effective test batch":batch}
    per_class=pd.DataFrame({"Model":MODEL_NAMES[key],"Key":key,"Fold":fold,"Emotion":EMOTIONS,
                            "N":cm.sum(1),"Recall baseline TTA (%)":r0,"Recall selected TTA (%)":r,
                            "Delta recall (pp)":r-r0})
    return row,per_class,cm0,cm


def test_fold(key,fold,data,sig,selection):
    folder=run_dir(key,fold)
    val,test,checkpoint,best_hash,split_hash=data
    path=folder/"test_predictions.csv"
    flag=folder/"test_complete.json"
    if flag.is_file():
        info=json.loads(flag.read_text(encoding="utf-8"))
        if info.get("signature")!=sig or info.get("selected")!=selection["selected"] or info.get("selection_sha256")!=sha256_file(folder/"selection.json"):
            raise ValueError(f"Pasikeitė atrinktas TTA variantas: {folder}")
        if info.get("predictions_sha256")!=sha256_file(path):
            raise ValueError(f"Pasikeitė testo prognozės: {folder}")
        pred=pd.read_csv(path,dtype={"video_name":str})
        validate_predictions(pred,test)
        return test_record(key,fold,pred,selection,info["seconds"],info["effective_batch"])
    selected=selection["selected"]
    # Testuojami TIK validavime parinkti vaizdai ir fiksuotas pradinis variantas.
    groups=tuple(g for g in GROUPS if g in CANDIDATES[selected] or g=="original")
    start=time.perf_counter()
    probs,batch=collect_probs(key,fold,test,checkpoint,groups,f"{key} | Fold {fold} | testas {selected}")
    pred=pd.DataFrame({"video_name":test.video_name,"true":test.label,
                       "baseline_prediction":predict_candidate(probs,BASELINE),
                       "selected_prediction":predict_candidate(probs,selected)})
    validate_predictions(pred,test)
    elapsed=time.perf_counter()-start
    row,recall,cm0,cm=test_record(key,fold,pred,selection,elapsed,batch)
    atomic_csv(pred,path)
    atomic_csv(pd.DataFrame([row]),folder/"test_metrics.csv")
    atomic_csv(recall,folder/"emotion_recall.csv")
    np.savetxt(folder/"confusion_matrix_baseline.csv",cm0,fmt="%d",delimiter=",")
    np.savetxt(folder/"confusion_matrix_selected.csv",cm,fmt="%d",delimiter=",")
    atomic_json({"signature":sig,"selected":selected,"selection_sha256":sha256_file(folder/"selection.json"),
                 "predictions_sha256":sha256_file(path),"seconds":elapsed,"effective_batch":batch},flag)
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
        available=[p for p in pairs if p[0]==key]
        group=rows[rows.Key==key]
        info={"Model":MODEL_NAMES[key],"Key":key,"Folds":len(available),"Status":"Incomplete"}
        if len(available)==5:
            info["Status"]="Complete"
            for name in ("Historical TTA UAR","Historical TTA WAR","Baseline UAR","Baseline WAR","UAR","WAR","Delta UAR (pp)","Delta WAR (pp)"):
                info[name]=float(group[name].mean())
            info["UAR SD"]=float(group.UAR.std(ddof=1))
            info["WAR SD"]=float(group.WAR.std(ddof=1))
            u_pub,w_pub=PUBLISHED[key]
            info.update({"Published UAR":u_pub,"Published WAR":w_pub,
                         "Difference to published UAR (pp)":info["UAR"]-u_pub,
                         "Difference to published WAR (pp)":info["WAR"]-w_pub,
                         "Mean selected views":float(group.Views.mean()),
                         "Validation seconds":float(group["Validation seconds"].sum()),
                         "Test seconds":float(group["Test seconds"].sum())})
            cm0=np.sum([results[p][2] for p in available],axis=0)
            cm=np.sum([results[p][3] for p in available],axis=0)
            if cm.sum()!=11697 or cm0.sum()!=11697:
                raise ValueError("Nesutampa 11 697 testavimo klipų imtis.")
            (pu0,pw0,r0),(pu,pw,r)=cm_metrics(cm0),cm_metrics(cm)
            info.update({"Pooled baseline UAR":pu0,"Pooled baseline WAR":pw0,"Pooled UAR":pu,"Pooled WAR":pw})
            recall=pd.DataFrame({"Model":MODEL_NAMES[key],"Key":key,"Emotion":EMOTIONS,"N":cm.sum(1),
                                "Recall baseline TTA (%)":r0,"Recall selected TTA (%)":r,"Delta recall (pp)":r-r0})
            atomic_csv(recall,OUT_ROOT/key/"emotion_recall_all.csv")
            atomic_csv(group,OUT_ROOT/key/"fold_results.csv")
            atomic_csv(pd.DataFrame([info]),OUT_ROOT/key/"model_summary.csv")
            np.savetxt(OUT_ROOT/key/"confusion_matrix_all_baseline.csv",cm0,fmt="%d",delimiter=",")
            np.savetxt(OUT_ROOT/key/"confusion_matrix_all_selected.csv",cm,fmt="%d",delimiter=",")
            all_recall.append(recall)
        summary.append(info)
    atomic_csv(pd.DataFrame(summary),OUT_ROOT/"model_summary.csv")
    if all_recall:
        atomic_csv(pd.concat(all_recall,ignore_index=True),OUT_ROOT/"emotion_recall_all.csv")


def main():
    global GPU_MEAN,GPU_STD
    parser=argparse.ArgumentParser(description="STT ir M3DFEL TTA variantų validavimas ir testas")
    parser.add_argument("--check-only",action="store_true",help="Patikrina failus, imtis ir kadrų skaičius be GPU.")
    args=parser.parse_args()
    if not CLIP_ROOT.is_dir() or not LABEL_ROOT.is_dir():
        raise FileNotFoundError(f"Patikrink DATA_ROOT: {DATA_ROOT}")
    tests=test_splits()
    data={}
    for key in MODELS:
        for fold in FOLDS:
            data[key,fold]=preflight(key,fold,tests[fold])
            print(f"OK: {key}, dalis {fold}, svoriai ir imtys patikrinti.")
    if args.check_only:
        for val,test,*_ in data.values():
            VideoFrames(val)
            VideoFrames(test)
        print("Patikrinti visi 10 modelių svorių failai ir klipų skaičiai.")
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA nerasta. Naudok ankstesnę .venv aplinką.")
    GPU_MEAN=MEAN.to("cuda")
    GPU_STD=STD.to("cuda")
    OUT_ROOT.mkdir(parents=True,exist_ok=True)
    print("GPU:",torch.cuda.get_device_name(0),"| AMP:",AMP,"| batch:",BATCH_SIZE,"| workers:",NUM_WORKERS)
    signatures={p:signature(*p,d) for p,d in data.items()}
    selections={}; score_tables=[]
    for i,(pair,d) in enumerate(data.items(),1):
        key,fold=pair
        print(f"\nVALIDAVIMAS {i}/10 | {key} | dalis {fold}")
        selection,table=select_fold(key,fold,d,signatures[pair])
        selections[pair]=selection
        table=table.copy()
        table.insert(0,"Key",key);table.insert(1,"Fold",fold)
        table["Selected"]=table.Variant.eq(selection["selected"])
        score_tables.append(table)
        atomic_csv(pd.concat(score_tables,ignore_index=True),OUT_ROOT/"validation_candidates.csv")
    if len(selections)!=10:
        raise RuntimeError("Ne visos validavimo atrankos užbaigtos.")
    print("\nVisos 10 atrankų užbaigtos. Pradedamas testavimas.")
    results={}
    for i,(pair,d) in enumerate(data.items(),1):
        key,fold=pair
        print(f"\nTESTAS {i}/10 | {key} | dalis {fold}")
        result=test_fold(key,fold,d,signatures[pair],selections[pair])
        results[pair]=result
        row=result[0]
        print(f"UAR {row['Baseline UAR']:.2f} -> {row['UAR']:.2f} | WAR {row['Baseline WAR']:.2f} -> {row['WAR']:.2f}")
        if max(abs(row["Baseline UAR difference (pp)"]),abs(row["Baseline WAR difference (pp)"]))>.05:
            print("PASTABA: naujai apskaičiuotas bazinis TTA skiriasi nuo ankstesnio; lyginama su dabartiniu baziniu TTA.")
        report(results)
    print("\nBAIGTA. Atsiųsk šiuos keturis failus:")
    for name in ("model_summary.csv","fold_results.csv","emotion_recall_all.csv","validation_candidates.csv"):
        print(OUT_ROOT/name)
    print(pd.read_csv(OUT_ROOT/"model_summary.csv")[["Model","UAR","WAR","Delta UAR (pp)","Delta WAR (pp)",
          "Difference to published UAR (pp)","Difference to published WAR (pp)"]].round(2).to_string(index=False))


if __name__=="__main__":
    multiprocessing.freeze_support()
    if hasattr(sys.stdout,"reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8",errors="replace")
    try:
        main()
    except KeyboardInterrupt:
        print("\nSustabdyta. Paleidus vėl užbaigti validavimo ir testavimo bandymai bus praleisti.")
