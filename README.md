# Reconnaître le modèle d'une voiture (Stanford Cars)

Une photo de voiture en entrée, la marque, le modèle et l'année en sortie (ex. `BMW M3 Coupe 2012`).
On compare des réseaux entraînés **de zéro** et des réseaux **pré-entraînés** (transfer learning).

Code : [`StanfordCars.ipynb`](StanfordCars.ipynb).

## Dataset

[Stanford Cars](https://huggingface.co/datasets/tanganke/stanford_cars) : 16 185 photos, 196 modèles, 49 marques,
environ 41 photos par modèle. Certains modèles ne diffèrent que par l'année.

Les données (2 Go) ne sont pas sur GitHub : le notebook les télécharge au premier lancement.

![Exemples d'images](images/exemples_images.png)

## Lancer

```bash
pip install -r requirements.txt
tensorboard --logdir runs_cars   # pour voir les courbes
```

Ouvrir le notebook et tout lancer (environ 35 min, ou 5 min avec `QUICK = True`).

## Résultats

Accuracy sur le test (au hasard : 0,5 %).

| Modèle | Départ | Temps | Accuracy | Top-5 |
|---|---|---|---|---|
| MLP | de zéro | 1,4 min | 4,7 % | 14,1 % |
| CNN simple | de zéro | 4,5 min | 6,5 % | 19,9 % |
| ResNet18 | de zéro | 14 min | 27,0 % | 55,7 % |
| ResNet18 gelé | ImageNet | 1 s | 24,2 % | 50,0 % |
| ResNet18, `layer4` ré-entraîné | ImageNet | 2,8 min | 44,5 % | 74,4 % |
| **ResNet18, tout ré-entraîné (lr 1e-4)** | ImageNet | 5,8 min | **50,6 %** | **78,2 %** |
| ResNet18, tout ré-entraîné (lr 1e-2) | ImageNet | 3,6 min | 1,5 % | 5,7 % |

![Courbes d'entraînement](images/courbes_entrainement.png)

## Analyse

- **De zéro, ça marche mal.** MLP et CNN restent sous 7 %. ResNet18 fait 27 %, mais il met 14 min et apprend par cœur.
- **Le transfer learning double le score.** Même ResNet18, pré-entraîné sur ImageNet : 27 % → 50,6 %, deux fois plus vite.
- **Geler ne suffit pas.** Le réseau gelé fait 24 % : il reconnaît « une voiture de sport », pas « une Audi S5 2012 ».
  Il faut ré-entraîner au moins le dernier bloc.
- **Le learning rate doit être petit.** Avec 1e-2, le réseau oublie ImageNet (1,5 %).
- **Les erreurs sont logiques.** Le meilleur modèle trouve la bonne marque 64 % du temps.
  Il confond surtout le même modèle d'années différentes.

## Conclusion

Avec peu de données et des classes proches, **le transfer learning est indispensable**,
en ré-entraînant le réseau avec un **petit learning rate**.
Meilleur modèle : **50,6 %** sur 196 modèles, **78 %** en top-5.

Pour faire mieux : plus d'epochs (un essai à 20 epochs a donné 63 %), images en 224 px, réseau plus gros.
