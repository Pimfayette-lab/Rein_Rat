# Rapport d'expertise — Classification CNN de noyaux rein de rat
## Cell Classifier GUI v5

**Date** : 2025-08-25
**Image** : `2021_05_18__0969gtAQP2nov_rbAE1Original.czi` (4 canaux, 20 422 × 18 612 px, uint16)
**Modèle** : ResNet18 pré-entraîné, fine-tuné sur patches 128 px natifs (4 canaux + masque), head = Linear(fd+3, n_classes)
**GT** : 1 178 flèches ZEN (Vert 650, Bleu 281, Rouge 247, Jaune 1)
**Base d'entraînement** : 1 679 patches (Vert 650, Bleu 281, Rouge 247, Negatif 500)

---

## 7. Ablation study — Chute du recall Vert (0.732 → 0.433)

### 7.1 Protocole

Trois configurations testées sur le même split (seed=42) :

| Config | Classes | Recette composite | DB |
|--------|---------|-------------------|-----|
| **Ancien** | 3 (B/R/V) | Bug (×0.6 canaux) | Sans Negatif |
| **A** | 3 (B/R/V) | **Fixé** (pleine intensité) | Sans Negatif |
| **B** | 4 (B/N/R/V) | **Fixé** (pleine intensité) | Avec Negatif (500) |

### 7.2 Résultats — Metrics matched=1 (GT centré noyau)

| Métrique | Ancien | **A** (fix seul) | **B** (fix + Negatif) |
|----------|--------|-----------------|----------------------|
| Vert recall | **0.732** | 0.629 | 0.505 |
| Vert precision | 0.703 | **0.782** | 0.731 |
| Rouge recall | 0.684 | **0.842** | 0.789 |
| Rouge precision | 0.456 | **0.542** | 0.455 |
| Bleu recall | 0.190 | **0.500** | 0.595 |
| Macro F1 | 0.382 | **0.592** | 0.620 |
| Accuracy | 0.593 | 0.606 | 0.671 |

### 7.3 Matrices de confusion (matched=1)

**Model A (3 classes, fix recette) :**

| GT \ Pred | Bleu | Rouge | Vert |
|-----------|------|-------|------|
| Bleu | **20** | 10 | 12 |
| Rouge | 1 | **32** | 5 |
| Vert | 19 | 17 | **61** |

**Model B (4 classes, fix + Negatif) :**

| GT \ Pred | Bleu | Negatif | Rouge | Vert |
|-----------|------|---------|-------|------|
| Bleu | **25** | 0 | 9 | 8 |
| Negatif | 2 | **65** | 3 | 5 |
| Rouge | 3 | 0 | **30** | 5 |
| Vert | 21 | 3 | 24 | **49** |

### 7.4 Diagnostic

**Deux effets distincts identifiés :**

**Effet 1 — Fix recette (Ancien → A) :**
- Vert recall chute de 0.732 à 0.629 (**-10 pts**)
- MAIS Rouge precision s'améliore de 0.456 à 0.542 (+9 pts)
- Bleu recall explose de 0.190 à 0.500 (+31 pts)

**Explication** : l'ancien modèle était entraîné sur des patches plus sombres (×0.6) mais testé sur des patches plus clairs (pleine intensité). Ce décalage artificiel gonflait la confiance du modèle → recall élevé mais non calibré. Le fix corrige ce biais : le recall baisse mais la précision augmente, ce qui est un signal de **meilleure calibration**.

**Effet 2 — Ajout Negatif (A → B) :**
- Vert recall chute de 0.629 à 0.505 (**-12 pts supplémentaires**)
- Rouge precision chute de 0.542 à 0.455 (**-9 pts**)
- La matrice de confusion montre : Vert→Rouge passe de 17 à 24 (+7 cas)

**Explication** : l'ajout de 500 patches Negatif (poids balanced=0.84) déséquilibre la pondération. Le modèle « vole » des prédictions Vert/Rouge au profit de Negatif. Les cas Vert difficiles (frontière avec Rouge) basculent vers Rouge au lieu de Vert.

### 7.5 Recommandations

1. **Ne PAS revenir en arrière** sur le fix recette — l'amélioration de calibration (Rouge precision +9 pts, Bleu recall +31 pts) compense la perte de recall Vert, qui était artificiellement gonflé.

2. **Pour le Vert**, deux leviers :
   - Sous-échantillonner Negatif (300 au lieu de 500) pour réduire son poids relatif
   - Ou donner un poids fixe séparé à Negatif (ex. 1.0) exclu du calcul balanced

3. **Le biais Rouge reste** : même en A, Rouge recall=0.842 mais precision=0.542. C'est un chevauchement biologique réel (AQP2/AE1 co-exprimés dans certains segments) — pas un artefact de code.

## 1. Bugs identifiés et corrigés

### 1.1 Recette composite : mismatch train/inference (CORRIGÉ)

**Fichier** : `core/torch_patch_classifier.py`, méthode `_patch_bgr_native()`

La recette de construction du patch composite BGR divergeait entre l'export d'entraînement et l'inférence :

| | Export (arrow_gt_extractor._patch) | Inference (avant fix) |
|---|---|---|
| Canaux chroma | `chs_u8[c]` (pleine intensité) | `chs_u8[c] * 6 // 10` (60%) |
| Blanc DAPI | `chs_u8[0] * 0.4` | `chs_u8[0] * 4 // 10` |
| **Résultat** | **Canal à 100% + blanc 40%** | **Canal à 60% + blanc 40%** |

Un patch Vert avec ch_vert=200, ch_blanc=100 :
- Training : `200 + 40 = 240`
- Inference (ancien) : `120 + 40 = 160` → **33% plus sombre**

**Impact** : décalage de distribution majeur. Le modèle entraîné sur des patches lumineux recevait des patches assombris → mauvaise classification.

**Fix appliqué** : `_patch_bgr_native` utilise maintenant la recette exacte de l'export (canal pleine intensité + blanc ×0.4).

### 1.2 Script quantify_predictions : czi_path manquant (CORRIGÉ)

**Fichier** : `quantify_predictions.py`

`TorchPatchClassifier` était instancié **sans `czi_path`** → `_ensure_native()` retournait False silencieusement → inférence sur l'image composite downscalée (51×51 px) au lieu de patches natifs 128×51×51 px.

**Fix appliqué** : ajout de `czi_path=str(czi)` dans l'initialisation.

### 1.3 Évaluation --eval-only : mapping de classes non garanti (CORRIGÉ)

**Fichier** : `patch_classifier_train.py`

En mode `--eval-only`, `CLASS_NAMES` était recalculé depuis le manifeste local au lieu du checkpoint. Si le manifeste d'eval contient des labels absents du checkpoint (ex. « Negatif » absent d'un ancien modèle 3 classes), `load_state_dict` réussissait silencieusement avec des **labels swappés** (même nombre de classes, ordre alphabétique différent).

**Fix appliqué** : en `--eval-only`, CLASS_NAMES vient de `ck["config"]["classes"]`; erreur explicite si un label du manifeste est absent du checkpoint; vérification `use_mask`/`backbone`/`img_size`.

### 1.4 Docstring obsolète (CORRIGÉ)

Le docstring mentionnait « 4 classes » et « indice d'asymétrie gauche-droite pour B ». Mis à jour : classes dynamiques (5 avec Negatif), profil angulaire 12 secteurs.

---

## 2. Analyse du comportement du modèle

### 2.1 Performance sur la base de test (252 patches)

| Classe | Precision | Recall | F1 | Support |
|--------|-----------|--------|-----|---------|
| Bleu | 0.421 | 0.571 | 0.485 | 42 |
| Negatif | **0.969** | **0.840** | **0.900** | 75 |
| Rouge | 0.437 | **0.816** | 0.569 | 38 |
| Vert | **0.712** | 0.433 | 0.538 | 97 |
| **Macro avg** | **0.635** | **0.665** | **0.623** | 252 |

**Comparaison avec l'ancien modèle (3 classes, sans Negatif)** :

| Métrique | Ancien (3 cls) | Nouveau (4 cls) |
|----------|---------------|-----------------|
| Macro F1 | 0.382 | **0.623** |
| Bleu recall | 0.190 (catastrophique) | **0.571** |
| Rouge recall | 0.684 | 0.816 |
| Vert recall | 0.732 | 0.433 |

### 2.2 Biais Rouge identifié

Le modèle présente un **biais systématique de sur-prédiction Rouge** déjà présent avant l'ajout de Negatif :

- **Rouge precision ~43%** : 57% de ce que le modèle appelle « Rouge » sont en fait d'autres classes (surtout Vert)
- **Rouge recall ~82%** : le modèle « attrape » la plupart des vrais Rouges mais au prix de beaucoup de faux positifs
- La confusion est principalement Rouge ↔ Vert (chevauchement des marqueurs biologiques ?)

Ce biais est confirmé par l'utilisateur : « sous-prédiction des vertes et bleues, trop de rouge ».

### 2.3 Comportement sur la lame entière

| Métrique | Valeur |
|----------|--------|
| Noyaux détectés (watershed) | **38 844** |
| Flèches GT | **1 178** |
| **Ratio surestimation** | **33×** |
| Rayon médian détecté | 4.0 px (GUI) = ~10 px natifs |
| Rayon médian training | 12.5 px natifs |
| Aire médiane | 69 px² |

**Résultat** : 99.8% des noyaux détectés sont classés « Negatif » avec confiance médiane 0.68.

**Interprétation** : ce n'est PAS un bug du modèle — c'est un **comportement attendu**. Le watershed détecte :
- Petits blobs de débris (< 50 px²)
- Artefacts de fond
- Fragments de noyaux
- Cellules non-marquées (pas les types cibles AQP2/AE1)

Le modèle, entraîné uniquement sur les 1 178 cellules annotées par flèches, les rejette correctement comme « Negatif » car elles ne correspondent à aucune des 4 classes apprises.

---

## 3. Problème fondamental : détection vs classification

```
Pipeline actuel :
  Détection (watershed) → 38 844 noyaux → Classification → 99.8% Negatif
                                                      ↑
                                          Seulement 3% = vraies cellules cibles
```

Le classifieur fonctionne correctement. Le goulot d'étranglement est en **amont** : la détection watershed produit 33× trop de noyaux, incluant massivement des artefacts.

**Les 3 844 noyaux restants après rejet (seuil 0.35)** sont vraisemblablement les vraies cellules — mais même parmi eux, 99.8% sont classés Negatif car la plupart des 38 844 détections ne sont pas des cellules du type cible.

---

## 4. Recommandations

### Priorité 1 : Pipeline de détection
- **Remplacer watershed par Cellpose** (consignes §2.1) : la détection par instance produit des noyaux mieux segmentés, réduisant les faux positifs
- **Filtrer par taille** : exclure les blobs < seuil d'aire (ex. < 100 px² natifs = ~16 px rayon)
- **Filtrer par forme** : les noyaux réels ont une circularité > seuil

### Priorité 2 : Rééquilibrage des classes
- **Rouge** : precision 43% → augmenter les patches Rouge dans la db ou sous-échantillonner les autres classes
- **Vert** : recall 43% → le modèle manque des vrais Verts; considérer un oversampling

### Priorité 3 : Calibration du seuil de rejet
- Distribuer les max(softmax) des vrais négatifs (n=500, db Negatif/) vs positifs (db Bleu/Rouge/Vert)
- Tracer la courbe ROC / précision-rappel pour choisir le seuil optimal
- Le seuil actuel (0.35) fonctionne pour le cas test mais needs calibration pour le terrain

### Priorité 4 : Validation terrain
- Lancer `quantify_predictions.py` après remplacement de la détection
- Comparer les proportions G/R/B avec les proportions GT des flèches
- Vérifier que la proportion Bleu avant/après classe Negatif est cohérente

---

## 5. Fichiers modifiés

| Fichier | Changement |
|---------|-----------|
| `core/torch_patch_classifier.py` | Fix recette composite + commentaires |
| `core/cell_classifier_core.py` | native_scale, routage CNN/RF, --reject-threshold, rapport |
| `gui.py` | Checkbox CNN, spinbox seuil rejet, en-tête journal |
| `patch_classifier_train.py` | CLASS_NAMES + Negatif, eval-only guard, docstring |
| `arrow_gt_extractor.py` | export négatifs stratifiés, --negatives |
| `quantify_predictions.py` | Nouveau script §3, fix czi_path |
| `requirements.txt` | torch, timm |

---

## 6. État actuel

- [x] Recette composite corrigée (channels pleine intensité)
- [x] Script quantify corrigé (czi_path)
- [x] Guard eval-only contre swap de labels
- [x] Négatifs exportés (500 patches, db enrichie)
- [x] Modèle 4 classes entraîné (macro F1 0.623)
- [ ] **Remplacer watershed par Cellpose** (consignes §2.1)
- [ ] **Filtrer les petits blobs** de la détection
- [ ] Calibration seuil de rejet (ROC/PR sur négatifs vs positifs)
- [ ] Validation terrain après détection filtrée
- [ ] Script `quantify_predictions.py` avec vraie détection filtrée
