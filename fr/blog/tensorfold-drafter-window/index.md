# Intel Arc Pro B70 : le brouillonneur lisait seulement la fin du prompt

> Le brouillonneur de TensorFold voit enfin la fin du prompt sur Intel Arc Pro B70 : +79 % quand la réponse y figure, +11,8 % au reçu, mêmes jetons.

- Date: 2026-12-11
- Language: fr
- URL: https://0x0800.com/fr/blog/tensorfold-drafter-window/
- Tags: b70, tensorfold, xpu, decodage-speculatif, dflash2, qwen
- Translation (en): https://0x0800.com/blog/tensorfold-drafter-window/


Dans le décodage spéculatif, un petit modèle, le brouillonneur, propose plusieurs jetons d'avance, et le gros modèle les vérifie en une seule passe. Plus le brouillonneur devine juste, plus on garde de jetons par tour. Pour deviner, le brouillonneur DFlash2 de Qwen3.8-27B regarde les 2 047 dernières positions du prompt.

Sur notre Intel Arc Pro B70, il n'en voyait qu'une partie. TensorFold lit un long prompt par morceaux, et à chaque morceau, une fonction censée « sauter » les lignes trop anciennes était appelée même quand il n'y avait rien à sauter. Cet appel à vide effaçait ce que les morceaux précédents avaient laissé. Sur un prompt de plusieurs morceaux, le brouillonneur ne voyait que le dernier.

Le texte produit n'en souffrait pas : le gros modèle vérifie chaque proposition, et les jetons en sortie sont les mêmes avec ou sans le bug. Seule la vitesse en pâtissait, et c'est en profilant le brouillonneur que nous l'avons trouvé.

{{< keyfigures >}}
[
  {"label": "Réponse cherchée dans le prompt", "value": "+79 %", "detail": "69,6 → 124,8 tok/s ; 3,74 → 6,55 jetons gardés par tour"},
  {"label": "Reçu de performance", "value": "+11,8 %", "detail": "142,2 → 159,0 tok/s, bruit 0,5 %, vérifié par l'outil du dépôt"},
  {"label": "Prompt de 121 022 jetons", "value": "+4,8 %", "detail": "29,99 → 31,43 tok/s en génération"},
  {"label": "Jetons produits", "value": "identiques", "detail": "dans chaque cellule mesurée, avec et sans la correction"}
]
{{< /keyfigures >}}

## Corriger coûtait d'abord de la vitesse

La correction tient en une condition : n'appeler le saut que s'il y a des lignes à sauter. Mais un brouillonneur qui voit enfin 2 047 positions à chaque tour fait plus de calcul qu'un brouillonneur qui n'en voyait que quelques-unes. Seule, la correction est donc plus lente que main sur la plupart des longueurs de prompt, de 2 à 11 %. Elle ne gagne nettement que là où voir le prompt aide vraiment : quand on demande au modèle de recopier une ligne qui s'y trouve, +59 %.

Pour livrer la correction sans perte, nous avons rendu ce calcul moins cher, avec deux noyaux qui produisent les mêmes octets que ceux qu'ils remplacent :

- l'attention du brouillonneur passe en deux noyaux : le premier calcule les scores des 4 têtes qui partagent les mêmes clés en lisant ces clés une seule fois, le second fait la somme pondérée des valeurs dans le même ordre qu'avant ;
- pour un seul flux, l'attention de vérification du gros modèle passe par une version dont les branches inutiles sont retirées à la compilation.

À partir de 1 348 jetons de prompt, ces deux noyaux rapportent de 9 à 14 % par rapport à la correction seule ; sur un prompt de 34 jetons, où le brouillonneur a peu à lire, 1,3 %.

## Les mesures

Six serveurs neufs sur la même carte, dans l'ordre main, correction seule, PR complète, PR complète, correction seule, main ; décodage glouton, 256 jetons par requête, un échauffement puis trois requêtes mesurées. Vitesse de génération en tok/s, moyenne des deux serveurs de chaque version.

| Prompt (jetons) | main | correction seule | PR complète | PR / main |
|---:|---:|---:|---:|---:|
| 34 | 140,44 | 140,51 | 142,40 | +1,4 % |
| 1 348 | 97,19 | 86,81 | 94,77 | −2,5 % |
| 7 588 | 69,00 | 62,10 | 71,04 | +3,0 % |
| 28 946 | 54,01 | 49,05 | 54,90 | +1,7 % |
| 58 543 | 44,54 | 43,68 | 49,02 | +10,1 % |
| 121 022 | 29,99 | 27,63 | 31,43 | +4,8 % |

Une cellule reste sous main : 1 348 jetons, à −2,5 %. Les deux serveurs main y diffèrent eux-mêmes de 4 % (99,20 et 95,18), et les deux paires donnent 0,952 et 0,999. Nous la publions telle quelle.

Sur cinq tâches de 6 300 à 6 500 jetons, même protocole, la PR complète est devant main partout (jetons gardés par tour : médiane du premier serveur de chaque version) :

| Tâche | main | PR complète | Écart | Jetons gardés par tour |
|---|---:|---:|---:|---|
| Écrire du code | 73,9 | 80,8 | +9,3 % | 4,13 → 4,34 |
| Recopier du code | 147,1 | 150,7 | +2,4 % | 7,95 → 7,95 |
| Résumer un texte | 78,1 | 81,7 | +4,6 % | 4,27 → 4,34 |
| Retrouver une ligne du prompt | 69,6 | 124,8 | +79,4 % | 3,74 → 6,55 |
| Recopier un texte | 90,2 | 96,6 | +7,1 % | 4,91 → 5,13 |

Le reçu de performance de TensorFold (`tools/perf_receipt.py`, deux paires main/PR en alternance, avec contrôle des jetons) donne +11,8 %, avec un bruit de 0,5 % sur main. Avec 4 et 8 flux simultanés, la PR reste à l'égalité : entre −2,7 % et +1,6 % selon la cellule, sans aucune différence de jetons entre un flux servi seul et le même flux servi avec d'autres.

## Les mêmes jetons

Ni la correction ni les noyaux ne changent le texte produit : dans chaque cellule, toutes les requêtes des trois versions portent le même hash de jetons. Les deux noyaux sont comparés octet par octet à ceux qu'ils remplacent, NaN compris, avec des contrôles volontairement faussés qui doivent faire échouer la comparaison, et qui la font échouer. Le test de la correction, lui, échoue quand on retire la condition, et passe avec.

## Où en est la PR

La PR #7599 est ouverte sur TensorFold depuis le 11 décembre 2026 et attend la relecture du mainteneur. Son reçu contient les journaux de chaque requête, les binaires mesurés par leur empreinte et les scripts pour tout refaire.

Matériel et réglages : une Intel Arc Pro B70, Qwen3.8-27B en GPTQ Int4 avec le brouillonneur DFlash2, un flux, contexte de 132 096 jetons, décodage glouton, 256 jetons par requête, un serveur neuf par passe.


## Sources

- https://github.com/ashhart/TensorFold/pull/7599
- Reçu de la PR : docs/receipts/xpu-qwen27-drafter-attention (README, summary.out, perf-receipt.json, runs/)

