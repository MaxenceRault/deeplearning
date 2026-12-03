# Reconnaître le modèle d'une voiture (Stanford Cars)

Le but : donner une photo de voiture, et trouver sa marque, son modèle et son année.
Exemple : `BMW M3 Coupe 2012`.

On compare des réseaux entraînés **de zéro** et des réseaux **pré-entraînés** (transfer learning).

Tout le code est dans [`StanfordCars.ipynb`](StanfordCars.ipynb).

## Le dataset

- **Stanford Cars**, pris sur [Hugging Face](https://huggingface.co/datasets/tanganke/stanford_cars).
- 16 185 photos : 8 144 pour l'entraînement, 8 041 pour le test.
- 196 modèles de voitures, 49 marques.
- Environ 41 photos par modèle. C'est peu.
- Difficile : certains modèles ne changent que par l'année.

Les données ne sont pas sur GitHub (2 Go, trop lourd).
Le notebook les télécharge tout seul au premier lancement.

![Exemples d'images](images/exemples_images.png)

### Exploration

Photos par modèle : entre 24 et 68. Les classes sont équilibrées.

![Répartition des classes](images/repartition_classes.png)

Marques, années, carrosseries : la plupart des voitures datent de 2007 à 2012.

![Marques, années, carrosseries](images/marques_annees_carrosseries.png)

Tailles des images : très variées (de 78 à 7 800 px de large). On les redimensionne toutes.

![Tailles des images](images/tailles_images.png)

## Les étapes

1. **Explorer** les données : photos par modèle, par marque, par année, tailles des images.
2. **Préparer** les données :
   - séparer en train / validation / test ;
   - mettre les images en 128×128 ;
   - normaliser les couleurs ;
   - augmenter les données (recadrage, miroir, luminosité).
3. **Entraîner de zéro** : MLP, petit CNN, ResNet18.
4. **Transfer learning** avec ResNet18 pré-entraîné sur ImageNet :
   - réseau gelé, on entraîne seulement la dernière couche ;
   - on ré-entraîne le dernier bloc (`layer4`) ;
   - on ré-entraîne tout le réseau.
5. **Comparer** les modèles.
6. **Suivre** l'entraînement dans TensorBoard.

Augmentation de données : une photo, 7 variantes aléatoires.

![Augmentation](images/augmentation.png)

## Lancer le projet

```bash
pip install -r requirements.txt
```

Ouvrir `StanfordCars.ipynb` et tout lancer.

- Environ 35 min sur un Mac M1/M2.
- Pour un test rapide : mettre `QUICK = True` (environ 5 min).

Voir les courbes :

```bash
tensorboard --logdir runs_cars
```

Nos runs sont déjà dans `runs_cars/`.

## Résultats

Accuracy sur le test. Au hasard, on aurait 0,5 %.

| Modèle | Départ | Temps | Accuracy | Top-5 |
|---|---|---|---|---|
| MLP | de zéro | 1,4 min | 4,7 % | 14,1 % |
| CNN simple | de zéro | 4,5 min | 6,5 % | 19,9 % |
| ResNet18 | de zéro | 14 min | 27,0 % | 55,7 % |
| ResNet18 gelé | ImageNet | 1 s | 24,2 % | 50,0 % |
| ResNet18, `layer4` ré-entraîné | ImageNet | 2,8 min | 44,5 % | 74,4 % |
| **ResNet18, tout ré-entraîné (lr 1e-4)** | ImageNet | 5,8 min | **50,6 %** | **78,2 %** |
| ResNet18, tout ré-entraîné (lr 1e-2) | ImageNet | 3,6 min | 1,5 % | 5,7 % |

Top-5 : la bonne réponse est dans les 5 propositions du modèle.

![Benchmark](images/benchmark.png)

### Courbes d'entraînement

Les mêmes données que dans TensorBoard (`runs_cars/`).

![Courbes d'entraînement](images/courbes_entrainement.png)

- Vert et orange (fine-tuning) : montent vite et haut.
- Violet (ResNet18 de zéro) : stagne 8 epochs, puis décolle.
- Gris et rose (MLP, CNN) : restent tout en bas.
- Rouge (lr 1e-2) : bloqué à 1 %.

## Analyse

**Les petits modèles de zéro ne marchent pas.**
MLP et CNN restent sous 7 %. Pas assez de photos, pas assez de couches.

**ResNet18 de zéro fait 27 %.**
Mais il met 14 min et il apprend par cœur : 58 % sur le train, 27 % sur la validation.

**Le transfer learning double le score.**
Même ResNet18, mais pré-entraîné sur ImageNet : 27 % → 50,6 %.
Et c'est 2 fois plus rapide.

**Geler le réseau ne suffit pas.**
Gelé, il fait 24 % en 1 seconde.
Il sait reconnaître « une voiture de sport », pas « une Audi S5 2012 ».
Il faut ré-entraîner au moins le dernier bloc : 44,5 %.

Ce que voit ResNet18 ImageNet sans ré-entraînement :

![ImageNet tel quel](images/imagenet_tel_quel.png)

Les stratégies de transfer learning, epoch par epoch :

![Stratégies](images/strategies_transfer.png)

**Peu de données ? Le transfer learning aide.**
Avec 10 photos par modèle, le réseau gelé fait 14 %.
C'est plus que le petit CNN avec toutes les photos.

![Courbe d'apprentissage](images/courbe_apprentissage.png)

**Le learning rate doit être petit.**
Avec 1e-2, le réseau oublie ImageNet : 1,5 %.
Avec 1e-4, il garde ce qu'il sait : 50,6 %.

**Les erreurs sont logiques.**
Le meilleur modèle trouve la bonne marque 64 % du temps.
Il confond surtout le même modèle d'années différentes,
ou des voitures presque identiques (Chevrolet Express et GMC Savana).

Exemples (vert = juste, rouge = faux) :

![Exemples de prédictions](images/exemples_predictions.png)

## Conclusion

Sur un petit dataset avec des classes proches, **le transfer learning est indispensable**.
Il faut ré-entraîner le réseau, avec un **petit learning rate**.

Meilleur modèle : ResNet18 pré-entraîné, tout ré-entraîné.
**50,6 %** de bonnes réponses sur 196 modèles, **78 %** en top-5.

Pour faire mieux :
- entraîner plus longtemps (un essai à 20 epochs a donné 63 %) ;
- utiliser des images plus grandes (224 px) ;
- prendre un réseau plus gros (ResNet50, EfficientNet).
