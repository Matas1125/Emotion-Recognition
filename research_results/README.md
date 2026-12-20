# Tyrimo rezultatai

CSV failai suskirstyti į penkis kursinio darbo eksperimentų etapus.
- 01_initial: 35 pradiniai septynių modelių bandymai.
- 02_r3d18_15epochs: 5 papildomo 3D ResNet18 mokymo bandymai.
- 03_four_models_tta: 20 keturių modelių TTA vertinimų.
- 04_stt_m3dfel_finetune: 10 papildomo STT ir M3DFEL mokymo bandymų.
- 05_stt_m3dfel_tta_plus: 10 išplėsto TTA vertinimų ir validavimo derinių rezultatai.

Skaitinės reikšmės išsaugotos. Absoliutieji asmeninio kompiuterio keliai pakeisti santykiniais. Pasikartojantys failai ir bandomojo batch dydžio palyginimas neįtraukti.

02_r3d18_15epochs/confusion_matrix_all.csv: susumuota 3D ResNet18 (15 epochų, iki TTA) klaidų matrica; eilutės – tikrosios klasės, stulpeliai – prognozuotos klasės. Eiliškumas: džiaugsmas, liūdesys, neutrali išraiška, pyktis, nuostaba, pasibjaurėjimas, baimė. Matricoje 11 697 pavyzdžiai. Kitų modelių pilnos klaidų matricos šiame pakete nepateiktos.
