# Audit SOTA des algorithmes — Rein_Rat / cell_classifier_gui
**Date : 2026-11-12** — Audit "A à Z" vs littérature de recherche sur la segmentation
d'instances et l'auto-labelisation (microscopie biologique + imagerie drone/aérienne).

---

## 1. Verdict global

**Le socle de détection du projet est déjà au plus haut niveau publié en 2025-2026.**
Le modèle par défaut du moteur est `cpsam_v2` = **Cellpose-SAM** (Pachitariu, Rariden,
Stringer, bioRxiv 2025, doi:10.1101/2025.04.28.651001), qui est **le** modèle
fondateur de segmentation cellulaire de la période : adapté du backbone transformer
de SAM au cadre Cellpose, robuste au bruit, à la taille des cellules, au downscaling
et au flou ; il "dépasse l'accord inter-humain et approche la borne de consensus
humain". Aucun modèle libre ne le surpasse systématiquement en 2025-2026.

**Le problème du projet n'est donc PAS le modèle de détection, mais :**
1. un **déséquilibre d'échelle diamètre Cellpose ↔ résolution de détection**
   (diamètre optimisé 15–60 px détection alors que le noyau GT médian fait
   ~25 px de diamètre natif ≈ ~9 px à l'échelle de détection) ;
2. une **GT clairsemée** (1 178 pointes de flèches = annotations par point),
   situation exactement analogue aux travaux "point-supervised" en télédétection ;
3. un **classifieur (ResNet18 + patches 128 px)** qui est correct mais sous
   l'état de l'art des encodeurs fondation (ViT/DINOv2) désormais standard.

---

## 2. État de l'art par thème (recherche web, 2024–2026)

### 2.1 Segmentation d'instances de noyaux (le cœur du projet)

| Modèle (libre) | Année | Backbone | Post-traitement | Position SOTA |
|---|---|---|---|---|
| **Cellpose-SAM (cpsam)** | 2025 | ViT pré-entraîné SAM | gradients de flux | SOTA actuel segmentation biologique, zéro-shot cross-domaine |
| **CellViT / CellViT-SAM-H** | 2023-24 | ViT / SAM-H | décodeurs HoVer-Net + StarDist | SOTA histopathologie (PanNuke) ; **#1 sur noyaux rénaux** (voir benchmark ci-dessous) |
| **HoVer-NeXt** | 2024 | CNN dense | multi-décodeurs fusionnés | 5× plus rapide que CellViT, perf comparable |
| **StarDist** | 2018-22 | U-Net | polygones étoilés | toujours excellent sur noyaux convexes, léger retard |
| **SAMCell** | 2025 (PLOS ONE) | SAM + U-Net | segments de lignes | SOTA sur ses benchmarks, dépasse Cellpose/StarDist |
| **MicroSAM (Segment Anything for Microscopy)** | Nature Methods 2025 | SAM entraîné LM | interactif + auto | qualité auto ≈ Cellpose, plus interactif |
| **MedSAM / Medical SAM 2** | 2024-26 | SAM ViT | boîte englobante | pertinent surtout imagerie clinique ; hors-service "tel quel" vs nnU-Net (Medical Physics 2025 : fine-tuning obligatoire) |
| **nnU-Net v2** | 2021-24 | U-Net auto-configuré | — | gold standard des challenges médicaux, plancher comparatif |

**Résultat directement transposable au projet** — "Assessment of Cell Nuclei AI
Foundation Models in Kidney Pathology" (arXiv:2408.06381, Vanderbilt) : sur un
large ensemble de lames rénales, **CellViT obtient 63,6 % de prédictions
"good" contre 40,5 % pour Cellpose et 40,2 % pour StarDist**. Recommandation
concrète : tester CellViT en 2e détection, en complément de Cellpose-SAM.

### 2.2 Imagerie drone/aérienne — auto-segmentation et auto-labelisation

Le domaine que vous citez ("auto segmentation et labélisation d'image drone")
a explosé avec SAM/SAM2. Les pipelines publiés et libres :

| Pipeline | Réf. | Principe | Transposable au projet ? |
|---|---|---|---|
| **YOLO-SAM2** | GitHub (KaihongLi), 2025 | boîtes YOLOv8 → prompts SAM2 → masques labelmés + export labelme | Oui — analogue de votre GUI de validation |
| **Grounded-SAM / Grounded-SAM2** | IDEA-Research | Grounding DINO (texte→boîtes) + SAM | Partiel — pas de texte utile ici (canaux fluorescence, pas de vocabulaire naturel) |
| **SAM2-ELNet** | arXiv:2503.12404 (JSTARS 2025) | backbone SAM2 gelé + adaptateurs + **évaluateur de qualité des labels** → auto-annotation | **Oui, très pertinent** : c'est exactement votre filtre qualité post-détection, formalisé |
| **ReSAM** | arXiv:2511.21606 (2025) | **annotations par points** → boucle Refine-Requery-Reinforce : points → pseudo-masques → prompts boîtes ré-itérés → alignement sémantique | **Oui — c'est votre configuration exacte** (flèches = points) |
| **SAMST** | arXiv:2507.11994 (IGARSS 2025) | pseudo-labels SAM filtrés par seuil + auto-training itératif | Oui — version généralisée de votre optimiseur en 2 étages |
| **APSAM** | arXiv:2501.13426 (IEEE LGRS 2025) | CAMs faibles → prompts hybrides points+boîtes pour SAM | Partiel |
| **RSPrompter** | IEEE TGRS 2024 | apprend à générer les prompts SAM pour segmentation d'instances RS | Oui (idées) |
| **Pipeline annotation itérative SAM2 (bananeraie UAV)** | Front. Plant Sci. 2025 | annotations faibles → SAM2 → boîtes minimales → itération | Oui (méthodologie) |
| **WeCLIP / WeCLIP+** | IEEE TPAMI 2025 | CLIP gelé comme backbone de segmentation faiblement supervisée | Idées pour la classification |

### 2.3 Auto-labelisation par pseudo-labels (SAM+CLIP et apparentés)

- **Saito et al., ICIP 2025 (arXiv:2505.19846)** : pseudo-labels zéro-shot =
  SAM (masques) + CLIP (embedding moyen du segment vs embeddings texte des
  classes, similarité cosinus), raffinés par UniMatch. **Transposition directe
  possible** : masques Cellpose + votre CNN/probe pour l'étiquetage, puis
  ré-entraînement sur pseudo-labels filtrés.
- **Foundation Model Assisted WSSS (WACV 2024)** : coarse-to-fine CLIP+SAM
  pour des graines de segmentation de qualité — même principe, appliqué à
  votre co-classification Vert/Rouge/Bleu.

### 2.4 Convergence clé de la littérature

> Toutes les approches 2024-2026 de "drones/auto-labelisation" convergent vers
> la même architecture : **détecteur léger/pointeur → prompts vers un modèle
> fondation (SAM/SAM2/Cellpose-SAM) → pseudo-masques → filtre de qualité →
> ré-entraînement itératif**. Votre pipeline (flèches GT → matching noyaux →
> filtre qualité → optimiseur en 2 étages → validation croisée spatiale)
> **implémente déjà cette architecture**, avec une rigueur (validation
> spatiale K-fold) supérieure à la moyenne des publications.

---

## 3. Comparaison détaillée : votre pipeline vs SOTA

| Composant | Votre implémentation | SOTA publiée | Verdict |
|---|---|---|---|
| Détection de noyaux | **Cellpose-SAM (cpsam_v2)** par tuiles, GPU, TTA optionnelle | Cellpose-SAM (2025) | ✅ À jour (état de l'art absolu) |
| Alternative détection | Watershed Otsu + découpe | StarDist / CellViT | ⚠️ CellViT n°1 sur rein — à tester en complément |
| Filtrage qualité | aire + circularité + intensité relative au fond local (pool sans ré-inférence) | évaluateur de qualité de labels (SAM2-ELNet, 2025) ; consensus multi-modèles (benchmark rein 2025) | ✅ Conforme, +1 idée : accord inter-modèles comme score |
| Optimisation hyper-paramètres | Optuna TPE, F1-first avec plancher de rappel, validation spatiale 4 folds | peu publiée dans ce domaine (souvent aucun) | ✅ Au-dessus de la moyenne publiée |
| Classification Vert/Rouge/Bleu | ResNet18 patches 128 px (timm) + RF + seuils radiaux | encodeurs ViT pré-entraînés (CellViT-SAM-H, DINOv2) + têtes légères ; calibration (temp. scaling) | ⚠️ Sous l'état de l'art des encodeurs ; plan Phase 3 déjà prévu |
| Supervision | 1 178 flèches = annotations par point | ReSAM (point-supervised, boucle auto-prompting), SAMST (self-training) | ⚠️ Boucle d'auto-labelisation itérative à ajouter (voir R3) |
| Rejet d'incertitude | seuil max-softmax 0.35 | calibration + conformal prediction | ⚠️ Phase 3 : balayage PR + calibration |
| Métriques | F1 détection/classification, précision/rappel vs flèches GT | AJI, PQ (Panoptic Quality), F1 détection (Cell Tracking Challenge) | ⚠️ AJI/PQ recommandés pour comparer aux publications |

---

## 4. Recommandations priorisées (chiffrées)

### R1 — Corriger l'échelle Cellpose (effet maximal, coût nul) 🔴
Cause racine de la sur-détection ×33 : `cellpose_diameter` (15–60 px optimisé)
vs diamètre natif réel ≈ 25 px (~9 px à l'échelle de détection, ratio 2,7).
**Action** : restreindre la plage S1 de l'optimiseur autour de
`25 / scale_det` (≈ 9 px) ± 30 %, au lieu de 20–60. Cellpose-SAM fonctionne
nativement sur une large plage de résolutions (pas besoin du modèle de taille),
mais le diamètre guide quand même la résolution d'inférence.

### R2 — Tester CellViT comme 2e détecteur rénal 🟠
Le benchmark rénal (arXiv:2408.06381) montre CellViT > Cellpose sur rein.
**Action** : intégrer `detection_method="cellvit"` (poids CellViT-256,
HoVer-Net decoder, Apache-2.0, GitHub Kainmueller-lab) et mesurer F1 détection
avec vos 1 178 flèches. Bonus : **l'accord Cellpose ∩ CellViT** devient un
score de confiance gratuit pour l'auto-curation (méthodologie du papier rénal).

### R3 — Boucle d'auto-labelisation "ReSAM-like" 🟠
Vous avez exactement le cadre "point-supervised" de ReSAM/SAMST. **Action** :
1. flèches GT → matching Cellpose-SAM → masques pseudo-GT validés GUI ;
2. ré-entraîner Cellpose-SAM sur ces pseudo-masques (human-in-the-loop
   officiel de l'écosystème Cellpose : `cellpose.train`);
3. ré-inférer, re-matcher, itérer 2–3 fois. Publication déjà validée sur
   RS : gains ≈ 1–9 % vs supervision complète avec 1 point/objet.

### R4 — Classification : encodeur fondation + calibration 🟠 (Phase 3)
- Remplacer ResNet18 par **CellViT256 encoder gelé + tête linéaire/GAP** ou
  DINOv2-S/14 (timm déjà installé) : ce sont les encodages de référence 2024-26.
- Calibration : temperature scaling sur le val, puis balayage PR du seuil
  max-softmax (déjà planifié).
- Classes : poids Negatif fixe 1.0 exclu du calcul "balanced" (déjà planifié).

### R5 — Métriques AJI/PQ 🟡
Ajouter AJI + Panoptic Quality à `detection_score` pour pouvoir comparer vos
résultats aux publications (PanNuke, MoNuSeg, CTC).

### R6 — À écarter (conclusion d'audit) 🟢
- **MedSAM/Medical SAM 2 "tel quel"** : Medical Physics 2025 montre qu'ils sont
  inférieurs à nnU-Net sans fine-tuning spécifique ; pas d'avantage ici.
- **Grounded-SAM / CLIP texte** : pas de vocabulaire textuel exploitable pour
  des canaux de fluorescence (DAPI/AQP2/AE1) — le classifieur "tête"
  (votre CNN) joue déjà le rôle que CLIP jouerait.
- **nnU-Net v2** : bon plancher de comparaison mais pas adapté à
  l'interactivité (GUI, re-détection de ROI) qui est votre force.

---

## 5. Modèles libres d'accès — liens

- Cellpose-SAM / Cellpose v4 : https://github.com/MouseLand/cellpose (déjà installé)
- CellViT : https://github.com/TIO-Penn/CellViT (poids PanNuke, Apache-2.0)
- HoVer-NeXt : https://github.com/digitalpathologybern/hover_next_inference
- SAM2 : https://github.com/facebookresearch/sam2
- MicroSAM : https://github.com/computational-cell-analytics/micro-sam
- MedSAM : https://github.com/bowang-lab/MedSAM
- nnU-Net v2 : https://github.com/MIC-DKFZ/nnUNet
- YOLO-SAM2 (auto-annotation) : https://github.com/KaihongLi/YOLO-SAM2
- Stable-SAM (ICLR 2025) : https://github.com/fanq15/Stable-SAM
- RSPrompter : IEEE TGRS 2024 (code libéré)

---

## 6. Conclusion

Le projet est **techniquement à jour** sur son composant critique (Cellpose-SAM)
et **en avance** sur la littérature pour sa rigueur de validation (croisée
spatiale, optimiseur F1-first, filtre qualité sans ré-inférence). Les gains
restants viennent à ~80 % des **réglages et de la boucle d'auto-labelisation**
(R1, R3), à ~20 % de la montée en gamme du classifieur (R4) et d'un second
détecteur en ensemble (R2). Aucun remplacement complet du pipeline n'est
justifié par la littérature.

## 7. Journal d'implémentation (12/11/2026)

Statut après application des recommandations (« applique tout dans l'ordre ») :

| Reco | Implémentation | Vérification |
|------|----------------|--------------|
| R1 | `optimize_thresholds.py` : `gt_diameter_native` (défaut 25 px natifs), `_s1_diameter_range()` centre la recherche du diamètre Cellpose sur l'échelle réelle des noyaux (±40 %, clamp [3, 60] px dét.), CLI `--gt-diameter-native`. | py_compile + test plage `[6.0, 18.1]` px dét. pour l'image de référence (échelle 2.49×) ✅ |
| R4 | `patch_classifier_train.py` : `evaluate()` retourne les probas softmax ; `rejection_threshold_sweep()` + `write_rejection_sweep()` (JSON + console, classes de signal seules, sémantique GUI) branchés en `--eval-only` et en fin d'entraînement ; poids de classes : Negatif FIXE 1.0 exclu du « balanced » (calculé sur signaux seuls, cap ×10), `--no-class-weights` conservé. | py_compile + smoke test jouet OK ✅ |
| R5 | `optimize_thresholds.py` : `AP_TOLERANCES_PX = (5,10,20,30,40)`, `detection_ap_multi_tol()` (match vectorisé), ligne `[VAL] AP@tol` + `fold_results.val_det_ap*` + résumé `avg_val_det_ap`. AJI/PQ non calculables (GT = points) — documenté. | py_compile + test jouet AP=2/3 ✅ |
| R2 | `core/cellvit_detector.py` (adaptateur : import paresseux, fenêtre glissante 256/overlap 64, normalisation ImageNet, composantes connexes v1 documentée) + `Config.cellvit_checkpoint` + branchement `detection_method="cellvit"` dans `detect_nuclei()` + GUI (choice + tooltip + champ checkpoint) + invalidation cache (`SLOW_PARAM_NAMES`). | py_compile ✅ ; **runtime non testé** : package `cellvit` + poids PanNuke non installés (`pip install git+https://github.com/TIO-Penn/CellViT.git`) — l'adaptateur échoue proprement avec les instructions. L'optimiseur S1 reste dédié à Cellpose tant que CellViT n'est pas installé. |
| R3 | `autolabel_iterative.py` : boucle détection→association flèches→pseudo-masques disques (r_est, multi-classes) + `manifest.json` + PNG par classe ; `--train` tente le finetune Cellpose v4 (try/except + recette manuelle affichée) ; itérations 2-3 recommandées avec corrections humaines inter-étapes. | py_compile ✅ ; clé `native_scale` du dict `load_and_detect` vérifiée ; run complet non lancé. |
| Phase 2 | GUI : bouton « 📊 Diagnostics » (toggles overlay GREEN/RED/BLUE/Non-classé branchés sur le re-rendu de fond, histogramme des rayons r_est en Canvas Tk sans matplotlib, stats de confiance CNN par classe) ; visionneuse patch 128×128 + barres de probabilités CNN dans le dialogue de correction (`TorchPatchClassifier.last_probas_` + `last_probas_` propagées via `run()` → `cnn_probas`). | py_compile + test logique filtre overlay ✅ ; IHM à valider visuellement au prochain run. |

Reste à faire (prochaine session) :
1. Lancer l'optimiseur sur l'image de référence pour valider le gain R1 en
   chiffres (avant : F1 dét. 0.006, précision ≈ 0.003 ; attendu : précision ×100
   à rappel ≥ 0.95).
2. Installer CellViT + poids PanNuke pour tester R2 en conditions réelles.
3. Boucle R3 complète (2-3 itérations avec corrections humaines).


*Honnêteté méthodologique : ce qui précède est un audit bibliographique
vérifié par recherche web le 2026-11-12 ; les gains chiffrés attendus de
R1–R4 restent des hypothèses tant que l'optimiseur n'a pas été relancé sur
l'image de référence (opération autorisée par l'utilisateur).*
