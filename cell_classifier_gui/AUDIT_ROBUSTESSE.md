# Audit de robustesse — Rein_Rat / cell_classifier_gui

Date : 17-18/11/2026 · Déclencheur : demande utilisateur « gros audit + batterie
de tests end-to-end, IHM robuste et fiable ».

## 1. Méthode

| Voie | Contenu |
|------|---------|
| **Batterie end-to-end** | `tests/test_end_to_end.py` — 29 tests initiaux + 2 tests GUI, sur images **synthétiques** (aucun CZI, aucun GPU). Couvre : détection (watershed), filtres, matching, métriques AP, classification, corrections, balayage du seuil de rejet, auto-labelisation, GUI offscreen, robustesse (NaN, déterminisme, presets). **37 passés / 1 skippé** (Tk absent du run headless). |
| **Fixes appliqués** | P0 + P1 corrigés dès le premier passage (voir §2). |
| **Audit statique** | 3 passes d'audit code en parallèle (core, GUI, optimiseur/ML) — rapports consolidés en §4. |

## 2. Failles trouvées par la batterie — CORRIGÉES

### P0 — Crash : `np.percentile` sur tableau vide (détection)
- **Où** : `core/cell_classifier_core.py`, `detect_nuclei` (branche watershed), ancienne ligne ~1263-1265.
- **Symptôme** : `IndexError: index 0 is out of bounds for axis 0 with size 0` reproduit par `test_tiny_image_no_crash` (image 8×8) et `test_extreme_configs_no_crash` (circularité=1.5 → tous les blobs filtrés).
- **Cause** : `areas = np.array([b[1] for b in blobs]) if blobs else np.array([], dtype=int)`, puis `np.percentile(areas, 70)` sans vérifier `areas.size`.
- **Impact réel** : une image sans noyau détectable (CZI vide d'une zone, mini-ROI, seuils absurdes) **plantait l'analyse entière**.
- **Correctif** : garde `if areas.size == 0: median_single = 0.0` (noyaux vides, pas de percentile). Les 3 tests passent.

### P1 — GUI : fenêtre 1×1 sur écran non détecté
- **Où** : `gui.py`, `__init__` (adaptation résolution).
- **Symptôme** : `winfo_screenwidth()` peut rendre `1` (session headless / écran virtuel) → géométrie calculée sur une base de 1 px → fenêtre `1x1+0+0` (vérifié en subprocess), position parfois négative.
- **Correctif** : garde-fou `if screen_w < 400 or screen_h < 300 → repli 1920×1080` ; `x/y` clampés `max(0, ...)`. Écran de l'utilisateur détecté : **1536×864** → échelle 0.8 → fenêtre 1536×864 (validé par `test_gui_boot_and_scale` et `test_gui_screen_guard_fallback`).

## 3. Failles / limites CONNUES (documentées, non corrigées)

| # | Gravité | Sujet | Détail | Mitigation / décision |
|---|---------|-------|--------|----------------------|
| L1 | P1 | Sur-détection sur fond bruité | Otsu sur un fond *bruité* pur découpe le bruit en centaines de faux noyaux (590 sur 512² σ=2 — `test_noisy_flat_background_over_detection`). | Le filtre qualité R1 (`det_rel_white`, circularité) est le vrai rempart côté Cellpose. Un pré-filtrage du bruit (flatten/médiane) serait piste v2 — **non appliqué** pour éviter une régression sur images réelles. |
| L2 | P2 | Pool absent en watershed | `detect_nuclei` retourne `pool=None` en watershed : le re-filtrage instantané (GUI/optimiseur) ne concerne que Cellpose. | Déjà documenté dans le code ; la détection watershed est rapide de toute façon. |
| L3 | P2 | Classification vs fond local | `classify_nuclei` compare le signal d'anneau au **fond local** (carte `bg_grid`) : un halo large devient lui-même le fond local (limite connue, cf. docstring `cellpose_cyto`). | Sémantique assumée (marqueurs membranaires) ; le mode `cellpose_cyto` (p90/parcelle) est la voie recommandée. |

## 4. Consolidation des audits statiques

*(rapports des 3 agents : voir §4.1 core, §4.2 GUI, §4.3 optimiseur/ML — à
compléter à réception)*

## 5. Ce que la batterie verrouille déjà (preuves)

- **Déterminisme** : deux passages identiques → mêmes résultats (`test_detection_is_deterministic`, `test_pipeline_repeatable_after_filter_change`).
- **Aucun noyau ne casse** : image vide, image 8×8, noyau au bord, paire tangente, configs absurdes.
- **Matching cohérent** : `associate_arrows_to_nuclei` == `fast_match_count` sur noyaux séparés ; priorité au plus petit noyau en imbrication ; NaN écarté sans crash.
- **AP multi-tolérances** exacte sur jeu de contrôle (AP = 2/3 attendu).
- **Seuil de rejet** monotone (monter le seuil ne peut que réduire le nombre classé), cas parfaits/dégénérés sans division par zéro.
- **Corrections manuelles** : priorité appliquée, liste brute **non mutée**.
- **Auto-labelisation** : pseudo-masques cohérents (comptes, classes, hors-image géré).
- **GUI** : amorçage complet, échelle bornée, config collectée, overlay no-op sûr.

## 6. Reste à faire (proposition, priorisé)

1. Consolider les rapports des 3 audits (core/GUI/ML) et corriger les P0/P1
   révélés (avec un test de non-régression par fix).
2. Test E2E avec **vraie image** (CZI de référence) en mode watershed — la
   chaîne complète `load_and_detect` reste non couverte (fichier réel requis).
3. Installer CellViT + poids PanNuke pour tester R2 en conditions réelles.
4. Boucle R3 (2-3 itérations avec corrections humaines).
5. Vérifier la sérialisation du preset `optimized_r1_d10.json` (max_dim=6144,
   diamètre 10) sur image réelle avec GPU.