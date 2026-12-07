# Intel Arc Pro B70 : ×2 en génération sur un prompt de 121 000 jetons

> Avec la PR #3052, TensorFold choisit la largeur de son arbre de brouillon à chaque tour : à égalité avec le meilleur réglage fixe sous 8 000 jetons, +6 % à 121 000, et environ ×2 sur le défaut.

- Date: 2026-12-07
- Language: fr
- URL: https://0x0800.com/fr/blog/tensorfold-adaptive-tree-width/
- Tags: b70, tensorfold, xpu, decodage-speculatif, dflash2, qwen
- Translation (en): https://0x0800.com/blog/tensorfold-adaptive-tree-width/


Le décodage spéculatif fait gagner du temps parce qu'un petit modèle, le brouillonneur, propose à chaque tour plusieurs jetons d'avance, organisés en arbre. Le gros modèle vérifie tout l'arbre en une seule passe et garde le plus long chemin qu'il aurait produit lui-même. Plus l'arbre est large, plus on garde de jetons par tour, mais plus la passe coûte cher. Et ce coût dépend du contexte : sur notre Intel Arc Pro B70 avec Qwen3.8-27B, un nœud de plus coûte environ 0,4 ms avec un prompt d'une trentaine de jetons, et 14,3 ms avec un prompt de 121 000.

Sans la PR #3052, TensorFold fixe la largeur de l'arbre au démarrage du serveur (`XPU_TREE`, 15 par défaut). Une largeur de 15 est la bonne pour une question courte et une mauvaise idée pour un long document. Il fallait choisir, et redémarrer pour changer.

Avec la PR #3052, le serveur choisit cette largeur à chaque tour, à partir des temps de passe qu'il mesure lui-même pour chaque tranche de contexte et du nombre de jetons qu'il estime garder.

{{< keyfigures >}}
[
  {"label": "Génération à 121 022 jetons", "value": "≈×2", "detail": "sur le prompt de référence : 14,0 tok/s en largeur 15 (défaut), 28,2 et 30,9 en adaptatif sur deux serveurs"},
  {"label": "Contre le meilleur réglage fixe", "value": "+6,2 %", "detail": "à ~121 000 jetons, ± 1,3, devant sur 8 prompts sur 8"},
  {"label": "Contextes courts et moyens", "value": "égalité", "detail": "avec la meilleure largeur fixe de chaque contexte, en moyenne"},
  {"label": "Jetons produits", "value": "identiques", "detail": "même sortie sur tous les bras et tous les prompts"}
]
{{< /keyfigures >}}

## Ce que montre l'animation

[La démo animée](/demo/adaptive-tree-width/) rejoue, tour par tour, l'écriture de la même réponse par trois serveurs : le réglage par défaut, le serveur adaptatif, et un serveur redémarré avec la meilleure largeur pour chaque contexte. Les arbres, leurs largeurs, les jetons gardés et les temps de passe sont ceux des tours enregistrés, rejoués pour un prompt par contexte. Dans ces rejeux, à 35 jetons de contexte, les trois arrivent ensemble ; à 7 600, le réglage par défaut commence à traîner ; à 121 000, chaque nœud pèse, et l'adaptatif termine en premier avec des arbres d'environ deux nœuds en moyenne.

## Les mesures

Pour chaque type de contexte, nous avons mesuré le serveur adaptatif contre la meilleure largeur fixe de ce contexte, sur un serveur neuf par bras, en glouton, 256 jetons par requête.

| Contexte | Prompts | Meilleure largeur fixe | Adaptatif (tok/s) | Meilleur fixe (tok/s) | Écart |
|---|---:|---:|---:|---:|---:|
| Texte court, ~30 jetons | 10 | 13 | 93,74 | 93,97 | −0,21 % ± 0,75 |
| Code court, ~35 jetons | 10 | 14 | 149,14 | 148,61 | +0,36 % ± 0,56 |
| Code, ~7 600 jetons | 16 | 7 | 82,31 | 82,50 | −0,29 % ± 0,53 |
| **Code, ~121 000 jetons** | 8 | 3 | **31,84** | 29,99 | **+6,17 % ± 1,26** |

Sous 8 000 jetons, c'est l'égalité en moyenne, pas sur chaque prompt : selon le prompt, l'écart va de −6,3 % à +3,8 %. À 121 000 jetons, les 8 prompts sont devant, de +1,7 % à +10,5 %, parce que la largeur s'adapte aussi au fil d'une même requête.

Un serveur fixe ne peut avoir qu'une seule largeur, choisie une fois pour tous les contextes. La largeur 3, la meilleure à 121 000 jetons, cède 22 % sur du texte court, 36 % sur du code court et 15 % vers 7 600 jetons (mesures du rejeu exact, face à la meilleure largeur de chaque contexte). La largeur 15, l'ancien défaut, tourne à 14,0 tok/s sur le prompt de référence de 121 022 jetons, là où le serveur adaptatif atteint 28,15 et 30,93. L'adaptatif, lui, ne cède rien en moyenne : c'est comme si on le redémarrait avec le bon réglage pour chaque type de contexte.

{{< callout label="Deux fois plus rapide, mais en génération" >}}
Face à la largeur 15 par défaut, sur le prompt de référence de 121 022 jetons, la vitesse de génération passe de 14,0 à 28,15 et 30,93 tok/s (deux serveurs adaptatifs, un seul prompt : les autres prompts de cette taille n'ont pas été mesurés face au défaut). Le préremplissage, environ 100 s à cette taille, est le même des deux côtés : pour une réponse de 256 jetons, la requête entière gagne une dizaine de secondes sur environ deux minutes.
{{< /callout >}}

## Les mêmes jetons

La largeur de l'arbre change la vitesse à laquelle les jetons arrivent, pas les jetons eux-mêmes : en glouton, le hash des jetons produits est identique sur chaque bras et chaque prompt mesurés, et il l'est aussi en échantillonné avec une graine fixe sur 12 prompts de texte. C'est aussi ce qui rend le rejeu exact : à partir de traces qui enregistrent l'arbre complet de chaque tour, on peut rejouer hors ligne n'importe quelle règle de largeur et retrouver le même texte.

## La PR est dans main

La PR #3052 vise le cas d'un flux servi seul avec son brouillonneur DFlash2 sur XPU. Une correction de calibration touche aussi du code partagé qui sert Qwen 3.5 sur CUDA : le mainteneur de TensorFold a donc lancé sa propre comparaison sur GB10, avec des jetons identiques dans chaque cellule (aucune des 12 lignes de prompt ne diffère) et une vitesse à 0,6 % près ([commentaire](https://github.com/ashhart/TensorFold/pull/3052#issuecomment-7371993661)). Le 3 décembre 2026, l'agent de relecture du mainteneur (signé Synthena) a déclaré la PR prête à être fusionnée sur sa tête rebasée ([commentaire](https://github.com/ashhart/TensorFold/pull/3052#issuecomment-7373188028)) . Elle a été fusionnée dans main le 7 décembre 2026 ([page de la PR](https://github.com/ashhart/TensorFold/pull/3052)) ; entre la tête mesurée ici et la fusion, seuls le formatage, la documentation et le journal des changements ont bougé. Le reçu de la PR contient les journaux de chaque requête, les traces et les scripts pour tout refaire.

Matériel et réglages : une Intel Arc Pro B70, Qwen3.8-27B en GPTQ Int4 avec le brouillonneur DFlash2, décodage glouton, 256 jetons par requête, un serveur neuf par bras.


## Sources

- https://github.com/ashhart/TensorFold/pull/3052
- https://github.com/ashhart/TensorFold/pull/3052#issuecomment-7349681335
- https://github.com/ashhart/TensorFold/pull/3052#issuecomment-7371993661
- https://github.com/ashhart/TensorFold/pull/3052#issuecomment-7373188028
- Reçu de la PR : docs/receipts/xpu-qwen27-lone-tree-width (README, runs/prompts44/summary.md) ; commentaire du 2026-12-02 : 4 contextes, 44 prompts, rejeu exact, prompt de référence à 121 022 jetons à 14,0 tok/s en largeur 15 contre 28,15 et 30,93 en adaptatif
- Commentaires du mainteneur du 2026-12-03 : « READY to land », comparaison A/B sur GB10 (Qwen 3.5, CUDA), puis tête rebasée

