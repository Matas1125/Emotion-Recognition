# Emocijų atpažinimas iš vaizdo įrašų (DFEW)

Kursinio darbo eksperimentinis kodas. Tyrime lyginami septyni modeliai: C3D, 3D ResNet18, 3D ResNet18 + EC-STFL, Former-DFER, STT, NR-DFERNet ir M3DFEL. Penki metodai yra literatūroje aprašytų principų adaptacijos, o ne identiškos autorių realizacijos.

## Duomenys ir aplinka

Tyrime naudotas [DFEW](https://dfew-dataset.github.io/) duomenų rinkinys. Duomenų rinkinys, jo vaizdai, žymų failai ir mokytų modelių svoriai į šią repozitoriją neįtraukti. Duomenis reikia gauti iš rinkinio autorių laikantis jų naudojimo sąlygų.

Naudota Python 3.12.3, PyTorch 2.8.0, torchvision 0.23.0, NVIDIA GeForce RTX 4070 (12 GB) ir 16 GB RAM. Bibliotekas galima įdiegti:

```bash
pip install -r requirements.txt
```

PyTorch ir torchvision versijas su tinkamu CUDA palaikymu reikia pasirinkti pagal naudojamą aplinką.

Numatytas duomenų katalogas:

```text
data_dfew/DFEW-part2/
  Clip/clip_224x224_16f/
  EmoLabel_DataSplit/
    train(single-labeled)/
    test(single-labeled)/
```

Kitą duomenų katalogą nurodykite aplinkos kintamuoju `DFEW_DATA_ROOT` arba pakeiskite atitinkamą nustatymą kode.

## Eksperimentų eiga

1. `01_Data_Preparation.ipynb` – DFEW katalogų, dalių ir kadrų patikrinimas.
2. `DFEW_7_Modeliu_Eksperimentai.ipynb` – pradiniai septynių modelių mokymo ir testavimo bandymai (5 dalys, 5 epochos).
3. `DFEW_3D_ResNet18_batch8_workers4_visos_dalys.py` – papildomas 3D ResNet18 mokymas iki 15 epochų.
4. `DFEW_4_Modeliu_TTA.py` – keturių modelių testavimas naudojant originalų ir horizontaliai atspindėtą vaizdą.
5. `DFEW_STT_M3DFEL_tobulinimas.py` – papildomas STT ir M3DFEL mokymas ir TTA.
6. `DFEW_STT_M3DFEL_TTA_Plius.py` – išplėstų TTA derinių atranka validavimo imtyje ir testavimas.

Notebook failai vykdomi Jupyter aplinkoje, Python programos – iš projekto šakninio katalogo, pvz. `python DFEW_4_Modeliu_TTA.py --check-only`.

Papildomų etapų failuose išsaugotos originalių eksperimentų svorių katalogų nuorodos (įskaitant datomis pažymėtus katalogus `SOURCES` ir `OLD_DIRS`) bei patikros. Atliekant eksperimentus iš naujo, reikia nurodyti naujai gautų atitinkamų modelio ir dalies svorių katalogus; kai kurios patikros taip pat remiasi originalių bandymų reikšmėmis. Originalūs svoriai nepridėti, todėl vien šios repozitorijos neužtenka identiškam galutinių rezultatų atkūrimui.

## Vertinimas

Naudojamas penkių dalių kryžminis validavimas, UAR ir WAR rodikliai bei klaidų matricos. Prieš testavimą modelio būsenos atrenkamos validavimo imtyje. Papildomų eksperimentų planavimui naudoti ankstesni tų pačių testavimo dalių rezultatai, todėl galutiniai rezultatai yra tiriamieji.
