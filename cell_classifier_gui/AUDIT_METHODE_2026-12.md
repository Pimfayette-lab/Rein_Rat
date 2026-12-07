# Audit de la méthode « rein de rat » (détection des noyaux → classification)

Date : 07/12/2026. Périmètre : `Rein_Rat/cell_classifier_gui` (état du disque, modifications non commitées comprises).

**Légende** : [M] mesuré par exécution · [C] établi par lecture du code · [D] repris d'un document ou rapport existant, non revérifié.

Mesures faites sur `…0969…Original.czi` (4 × 20 422 × 18 612 px), paramètres par défaut, détection watershed, 1 179 flèches annotées. Tests existants : 39 réussis, 1 échec (`test_core_snapshot_excludes_filter_params`), 1 ignoré.

## Verdict

La chaîne s'exécute, mais **ses comptages ne sont pas exploitables en l'état**, et la GUI peut faire perdre des validations manuelles ou les appliquer aux mauvais noyaux.

- La classification par seuils fait **moins bien qu'un prédicteur qui répond « tout positif »** : F1 macro 0,449 contre 0,479 [M].
- La détection n'est **pas évaluable** avec les annotations actuelles.
- Plusieurs fonctions décrites dans les rapports **n'existent pas dans ce code**.

## 1. Bloquant : quel code fait foi ?

| Copie | Dernière modif. | CNN branché | Segmentation cellulaire (`cellpose_cyto`) |
|---|---|---|---|
| `Rein_Rat/cell_classifier_gui` (ce dépôt) | 19/11 | non | non |
| `../cell_classifier_db/src` (hors dépôt) | 28/09 | oui (cœur) | oui |
| `../classifier` | 24-25/08 | oui | non |
| `../cell_classifier_gui` | 07/07 | non | non |

- `EXPERTISE_REPORT.md` annonce une case CNN et un seuil de rejet dans la GUI : absents ici [C]. `torch_patch_classifier.py` n'est appelé que par `quantify_predictions.py` ; `cellvit_detector.py` n'est appelé nulle part [C].
- Le preset `optimized_r1_d10.json` contient 27 clés que la GUI ignore sans le dire, dont 25 inconnues de `Config` et le filtre qualité (`min_circularity`, `det_rel_white`) [M].
- Une grande partie du travail n'est ni commitée ni suivie par git ; des `.pyc` sont suivis, et ~260 Mo de PNG traînent sans `.gitignore`.

## 2. Méthode scientifique

### 2.1 Détection
- **Évaluation sans valeur discriminante.** À 40 px natifs de tolérance, 92,6 % des flèches trouvent un noyau, mais des pointes **déplacées de 300 px au hasard** en trouvent 71,8 % (à 10 px : 75,1 % contre 45,1 %) [M].
- **La « précision » de l'optimiseur est fausse.** Les flèches ne couvrent qu'une partie des cellules ; tout noyau sans flèche compte comme faux positif. F1 ≈ 0,01 [D] : l'optimiser revient à supprimer des détections (`optimize_thresholds.py:127`).
- **Watershed et Cellpose divergent** : 38 844 contre 62 006 noyaux, 59 % d'accord [D]. Rien ne permet de dire lequel a raison.
- **Résolution** : réduction ×2,49 avant détection ; rayon médian détecté 4 px [M].
- **Cellpose dans la GUI** : image entière en une fois, alors que `optimize_thresholds.py` signale une saturation de 32 Go de RAM et découpe en tuiles [D]. Avec Cellpose 4.2 (installé), le modèle `nuclei` n'existe plus : le modèle réellement chargé est à vérifier (`core:1216`).

### 2.2 Classification
- **Géométrie d'échantillonnage disproportionnée** : `nucleus_r` = 12 px pour des noyaux de 4 px ; `halo_r` = 45 px (≈ 112 px natifs), rayon qui contient en médiane **8 autres noyaux** [M]. Le signal mesuré est largement celui des voisins. C'est la cause probable principale des mauvais scores.
- **Résultats par défaut** : F1 vert 0,47, rouge 0,46, bleu 0,42 ; 19 % des noyaux multi-positifs, 39 % non classés [M].
- **Normalisation par percentiles de chaque image** : les seuils absolus ne désignent pas la même intensité d'une lame à l'autre, et un canal sans positifs est étiré jusqu'à en créer. Les comparaisons entre animaux sont biaisées [C].
- **Les curseurs de contraste/gamma changent les comptages** (affichage et mesure partagent la même image) [C].
- **Annotations mono-classe, prédiction multi-label** ; « Jaune » est évalué comme « aucune classe » (`optimize_thresholds.py:64`) [C].

### 2.3 Apprentissage
- « Auto-entraînement » : le Random Forest réapprend les seuils. Score élevé garanti, aucun gain (`core:2169`) [C].
- La même case **charge** un modèle existant au lieu d'entraîner, sans vérifier la compatibilité des features. Un modèle supervisé n'est utilisé que si cette case est cochée, et jamais dans l'aperçu [C].
- Séparation train/test aléatoire sur les noyaux d'une même image, mesurée en accuracy sur classes déséquilibrées : optimiste [C].
- CNN : F1 macro 0,62 sur 252 patches d'une seule lame, classe « Négatif » facile comprise [D].
- Neuf CZI disponibles, **une seule lame annotée**.

## 3. GUI

### Critiques (perte ou corruption de données)
> **G1 à G4 corrigés le 07/12/2026** (base retenue : `Rein_Rat`). Les validations sont rattachées à l'image et à la position du noyau ; tests dans `tests/test_validations.py`. Le tableau décrit l'état avant correction.

| # | Problème | Où |
|---|---|---|
| G1 | Bouger un curseur de seuil ou un bouton « Boost/Att. » marque la détection périmée : l'aperçu réactif **ne se met plus à jour** [M] | `gui.py:1377`, `1392` |
| G2 | La re-détection demandée par G1 **efface toutes les validations** sans confirmation [C] | `gui.py:1832` |
| G3 | Les validations sont indexées par numéro de noyau. Après un changement de paramètre de détection ou de chemin CZI saisi au clavier, « Lancer l'analyse » re-détecte et les **applique à d'autres noyaux**, rapport compris [C] | `gui.py:1535`, `core:2210` |
| G4 | Après une analyse avec modèle ML, l'image montre les prédictions ML mais le clic valide les prédictions par seuils [C] | `gui.py:1588` |

### Importants
- `min_circularity` et `det_rel_white` ne sont pas réglables et sont perdus au chargement d'un preset [M].
- Boutons du dialogue de démarrage sans effet (« Vérifier la version Cellpose », « Réinitialiser le preset ») [C] (`gui.py:2440`).
- Les curseurs ne suivent pas le chargement d'un preset ni la réinitialisation [C].
- Redirection de `sys.stdout` par plusieurs threads concurrents ; une exception dans `_show_preview` arrête définitivement le journal [C].
- Quatre images annotées pleine taille (≈ 180 Mo chacune) recalculées à chaque réglage, une seule affichée ; survol en parcours linéaire de ~40 000 noyaux [C].
- Code mort : `_on_overlay_toggled`, `_filter_results_by_overlay`, `_draw_radius_histogram` (un test le « couvre ») [C].

## 4. Cœur de calcul

| # | Problème | Mesure / où |
|---|---|---|
| C1 | **Circularité factice** : 1,0 pour les blobs entiers, 0,0 pour les noyaux issus du watershed. `min_circularity=0.6` supprime exactement ces derniers (38 844 → 35 077) ; sans effet avec Cellpose | [M] `core:871` |
| C2 | `_compute_pool_features` prend **44 s** contre 1,3 s pour la détection (boucle noyaux × blobs) | [M] `core:878` |
| C3 | Échec du watershed : le même point est compté plusieurs fois (39 doublons exacts) | [M] `core:1008` |
| C4 | Masque du filtre (par noyau) appliqué à la liste des blobs (autre longueur) : « Blobs » du rapport faux | [C] `core:1567` |
| C5 | CLI et GUI n'ont pas les mêmes défauts (`halo_r` 38/45, ratio rouge 1,4/1,2) | [C] `core:184`, `189` |
| C6 | Validation du nombre de canaux toujours égale à 2 | [C] `core:1967` |
| C7 | Chemin personnel codé en dur comme CZI par défaut ; le rapport annonce `v4` et écrit `v5` | [C] `core:53`, `1887` |

README périmé ; `requirements.txt` sans cellpose, optuna, matplotlib ni pytest.

## 5. Plan recommandé

1. **Figer une seule base de code**, commiter, ajouter un `.gitignore`.
2. **Créer une vraie vérité terrain** : quelques régions annotées **exhaustivement** (tous les noyaux, avec leur classe ou « aucune »), sur au moins 3 lames. Sans cela, aucun choix suivant n'est vérifiable.
3. **Sécuriser la GUI** : G1 à G4 (validations rattachées aux coordonnées et à l'empreinte du fichier).
4. **Détection** : segmentation d'instances (Cellpose ou StarDist) par tuiles, comparée sur les régions annotées (précision, rappel, F1).
5. **Classification** : mesurer par cellule, dans le masque du noyau et un anneau borné par les voisins (dilatation + Voronoï) au lieu de disques fixes ; puis un classifieur simple sur ces mesures. Évaluer en laissant une lame entière de côté. Le CNN ne vient qu'ensuite, s'il fait mieux.

## Limites de cet audit

Cellpose, CellViT, le CNN et l'entraînement n'ont pas été relancés. `autolabel_iterative.py`, `comparison.py`, `quantify_predictions.py` et les scripts à la racine n'ont pas été relus, ni une partie de `optimize_thresholds.py`. La copie `cell_classifier_db` n'a été que repérée, pas auditée.
