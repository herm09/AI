# AI – Exercices d'introduction au machine learning

Série de notebooks Jupyter réalisés en cours d'IA : prétraitement de données et premiers modèles d'apprentissage automatique avec **scikit-learn** (et un peu de **PyTorch** pour les images). Chaque notebook est un exercice indépendant, avec de petits jeux de données créés directement dans le code.

## Les exercices

### Prétraitement

| Notebook | Contenu |
|---|---|
| `pretraitement_exo1.ipynb` | Nettoyage d'un petit tableau (âge, salaire, ville, achat) avec pandas : suppression des doublons, valeurs manquantes remplacées par la moyenne ou la médiane, encodage *one-hot* de la ville, normalisation (`StandardScaler`) et découpage entraînement / test |
| `pretraitement_exo2.ipynb` | Augmentation de données sur une image : retournement horizontal, rotation aléatoire et bruit gaussien avec `torchvision` |
| `pretraitement_exo3.ipynb` | Création d'une image avec des formes (rectangle, cercle) avec Pillow, puis du **masque de segmentation** correspondant |

### Modèles

| Notebook | Modèle | Contenu |
|---|---|---|
| `linear_regression_exo1.ipynb` | Régression linéaire | Prédire le prix d'un logement à partir de sa surface (`scipy.stats.linregress`), prédiction pour 130 m² et graphique |
| `linear_regression_exo2.ipynb` | Régression logistique | Prédire l'admission à un examen à partir du score, avec la courbe sigmoïde et la probabilité pour un score de 75 |
| `linear_regression_exo3.ipynb` | k plus proches voisins (KNN) | Classification de points en 3 classes, avec normalisation et visualisation des prédictions |
| `linear_regression_exo3_test.ipynb` | KNN | Variante avec plus de points et classification d'un nouveau point |
| `linear_regression_exo4.ipynb` | SVM linéaire | Classification binaire sur un jeu généré avec `make_classification` et prédictions sur des valeurs personnalisées |

## Technologies

- Python 3.12
- Jupyter
- NumPy, pandas, Matplotlib, SciPy
- scikit-learn
- PyTorch / torchvision, Pillow (exercices sur les images)

## Installation

```bash
git clone https://github.com/herm09/AI.git
cd AI

python3 -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate

pip install jupyter numpy pandas matplotlib scipy scikit-learn pillow torch torchvision
```

> Le dossier `.venv/` présent dans le dépôt a été créé sur macOS : il est plus fiable de recréer l'environnement comme ci-dessus.

## Lancement

```bash
jupyter notebook
```

Le navigateur s'ouvre sur la liste des notebooks : ouvrir celui voulu puis exécuter les cellules dans l'ordre (*Run All*).

Pour `pretraitement_exo2.ipynb`, l'image utilisée est dans `images/` : utiliser le chemin `images/abstract-uv-ultraviolet-light-composition.jpg` (ou copier l'image à côté du notebook).
