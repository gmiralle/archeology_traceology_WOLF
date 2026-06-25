# archeology_traceology_WOLF
Pipeline for the WOLF project : automatic segmentation of used, non used and uncertain areas of the sample. Generation of the topology files (.x3p) using .tiff and .sur files. Open-source, academic research project. It has not been used for commercial purposes.


# creation_masques_sur_to_x3p — README

Pipeline de segmentation et de filtrage topographique guidé par image.  
À partir d'images de projection confocale (`.tiff`) et de fichiers de topographie (`.sur`), le script produit des fichiers `.x3p` masqués par classe de surface : **poli**, **non-poli**, **incertain**.

---

## Table des matières

1. [Prérequis](#prérequis)
2. [Installation](#installation)
3. [Structure des données d'entrée](#structure-des-données-dentrée)
4. [Lancement](#lancement)
5. [Options et paramètres](#options-et-paramètres)
6. [Paramètres internes](#paramètres-internes)
7. [Sorties](#sorties)
8. [Description du processus](#description-du-processus)

---

## Prérequis

- Python **3.9** ou supérieur
- pip

---

## Installation

```bash
# Cloner ou copier le script dans votre répertoire de travail
# Puis installer les dépendances :

pip install numpy matplotlib tifffile Pillow scikit-image scipy
```

Toutes les autres dépendances (`argparse`, `zipfile`, `struct`, `xml`, etc.) font partie de la bibliothèque standard Python.

---

## Structure des données d'entrée

Le script apparie automatiquement chaque fichier `.tiff` à son fichier `.sur` correspondant en extrayant le **préfixe numérique à 4 chiffres** du nom de fichier.

```
tiff_dir/
    0200_predicted_mask.tiff   →  préfixe "0200"
    2032_predicted_mask.tiff   →  préfixe "2032"

sur_dir/
    0200_surface.sur           →  apparié avec 0200_predicted_mask.tiff
    2032_topo.sur              →  apparié avec 2032_predicted_mask.tiff
```

> Si plusieurs `.sur` correspondent au même préfixe, le premier par ordre alphabétique est retenu.  
> Les TIFF sans `.sur` correspondant sont signalés en console et ignorés.

---

## Lancement

### Mode sample (un X3P masqué par classe, par échantillon)

```bash
python creation_masques_sur_to_x3p.py \
    --tiff_dir  /chemin/vers/tiffs  \
    --sur_dir   /chemin/vers/surs   \
    --output    /chemin/vers/sortie \
    --mode      sample
```

### Mode patch (découpe en grille N×N avec filtrage par proportion de surface)

```bash
python creation_masques_sur_to_x3p.py \
    --tiff_dir  /chemin/vers/tiffs  \
    --sur_dir   /chemin/vers/surs   \
    --output    /chemin/vers/sortie \
    --mode      patch               \
    --grid_n    4                   \
    --min_pol   0.30                \
    --min_unp   0.0
```

---

## Options et paramètres

| Argument    | Obligatoire | Défaut   | Description |
|-------------|-------------|----------|-------------|
| `--tiff_dir`| ✅          | —        | Dossier contenant les images `.tiff` de segmentation |
| `--sur_dir` | ✅          | —        | Dossier contenant les fichiers `.sur` de topographie |
| `--output`  | ✅          | —        | Dossier de sortie pour les fichiers `.x3p` produits |
| `--mode`    | ❌          | `sample` | Mode de traitement : `sample` ou `patch` |
| `--grid_n`  | ❌          | `4`      | *(mode patch)* Nombre de subdivisions par axe — une grille `N×N` est générée |
| `--min_pol` | ❌          | `0.20`   | *(mode patch)* Fraction minimale de surface polie pour accepter un patch (0–1) |
| `--min_unp` | ❌          | `0.20`   | *(mode patch)* Fraction minimale de surface non-polie pour accepter un patch (0–1) |

---

## Paramètres internes

Ces constantes sont définies en tête de script et peuvent être ajustées manuellement selon les caractéristiques du jeu de données :

| Constante          | Valeur par défaut | Rôle |
|--------------------|-------------------|------|
| `PIXEL_SIZE_UM`    | `0.126`           | Taille d'un pixel en µm (résolution du capteur) |
| `MORPH_ERODE_R`    | `2`               | Rayon d'érosion morphologique (px) |
| `MORPH_DILATE_R`   | `2`               | Rayon de dilatation morphologique (px) |
| `MIN_AREA_UM2`     | `100`             | Surface connexe minimale conservée après ouverture (µm²) |
| `LBP_RADIUS`       | `3`               | Rayon du LBP pour la carte de rugosité |
| `LBP_N_POINTS`     | `24`              | Nombre de points voisins pour le LBP |
| `LBP_WEIGHT`       | `0.5`             | Poids du score LBP dans la rugosité combinée |
| `GRAD_WEIGHT`      | `0.5`             | Poids du score gradient dans la rugosité combinée |
| `Q_SWEEP_MIN`     | `0.10`             | Percentile de départ pour le balayage |
| `Q_SWEEP_MAX`     | `0.80`             | Percentile de fin pour le balayage |
| `N_SWEEP`     | `300`             | Nombre de pas dans le balayga |

---

## Sorties

### Mode `sample`

Pour chaque échantillon, trois fichiers sont générés dans `output/` :

```
output/
    0200_polished.x3p      # zones polies uniquement
    0200_unpolished.x3p    # zones non-polies uniquement
    0200_uncertain.x3p     # zones à la frontière des deux classes
```

### Mode `patch`

Pour chaque patch accepté (dépassant les seuils `--min_pol` et `--min_unp`), quatre fichiers sont générés dans un sous-dossier par échantillon, plus un fichier de statistiques global :

```
output/
    0200/
        0200_r0_c0_polished.x3p
        0200_r0_c0_unpolished.x3p
        0200_r0_c0_uncertain.x3p
        0200_r0_c0_combined.x3p    # topographie complète du patch (non masquée)
        ...
    patch_statistics.csv           # fractions de surface par patch et par classe
```

Le fichier `patch_statistics.csv` contient pour chaque patch : l'identifiant de l'échantillon, les indices de ligne/colonne, les fractions de surface polie/non-polie/incertaine, et le statut d'acceptation.

---

## Description du processus

Le pipeline s'exécute en quatre étapes pour chaque paire `.tiff` / `.sur` :

**1. Segmentation de la surface polie (depuis le TIFF)**  
L'image de projection est chargée et normalisée en `uint8`. Un seuillage automatique d'Otsu détermine le seuil d'intensité séparant zones polies et non-polies. Une ouverture morphologique (érosion puis dilatation) est appliquée pour supprimer le bruit haute fréquence, suivie d'un filtre de surface connexe minimale éliminant les artefacts résiduels. Le résultat est un masque booléen des zones polies.

**2. Segmentation des zones non-polies (carte de rugosité)**  
Une carte de rugosité combinée est calculée sur le TIFF à partir de deux descripteurs : la variance locale du LBP (*Local Binary Pattern*) et le carré du gradient de Sobel, lissés par filtre gaussien. Les deux scores sont normalisés et pondérés à parts égales. Une analyse statistique ancrée (*anchored analysis*) modélise la distribution de rugosité des zones non-polies comme un mélange de deux gaussiennes — l'une calée sur la distribution des zones polies, l'autre estimée par résidu. Un balayage de quantiles détermine le seuil optimal séparant les zones lisses des zones rugueuses. Les pixels non-polis proches du seuil sont classés comme **incertains**.

**3. Lecture du fichier `.sur` et conversion**  
Le fichier de topographie Digital Surf est lu nativement (sans dépendance externe) : décodage de l'en-tête binaire, extraction des données de hauteur brutes (int16 ou int32), conversion en hauteurs réelles (float64, en mètres), et construction d'un XML ISO 5436-2 compatible MountainsMap.

**4. Application des masques et écriture des `.x3p`**  
Les trois masques sont redimensionnés à la résolution du fichier topographique (plus élevée que le TIFF) par interpolation au plus proche voisin. Les pixels hors-masque sont mis à `NaN` (valeur conventionnelle pour les points non mesurés en X3P). Chaque fichier de sortie est un archive ZIP conforme ISO 5436-2, contenant `main.xml`, `bindata/data.bin` et `md5checksum.hex`.

En mode **patch**, les étapes 1 à 3 sont identiques ; l'étape 4 opère patch par patch sur la grille N×N, en n'écrivant que les patches dépassant les seuils de proportion de surface définis.
