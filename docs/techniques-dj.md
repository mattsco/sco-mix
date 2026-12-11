# Comment les DJ enchaînent : house, deep house, tech house, techno, minimal

Synthèse de recherche (2026-12-11) pour régler le patch local de Smart Fades (Music Assistant 2.10.15).
Légende : **[M]** mesuré sur de vrais mixes (article), **[É]** statistique d'éditeur, **[L]** savoir de DJ.
1 mesure = 4 temps ; 16 mesures ≈ 31 s à 122 BPM, ≈ 29 s à 132 BPM.

## Ce qui est mesuré

- Kim et al., ISMIR 2020 [M] : 1 557 mixes, 20 765 transitions (surtout house et trance, 127 BPM en moyenne).
  Les longueurs de transition ont des pics à chaque multiple de 32 temps (8 mesures) : les DJ s'alignent sur
  les phrases. Entre DJ, le cue d'un même morceau tombe à moins de 8 mesures dans 73,6 % des cas.
- Tempo [M] : 86 % des morceaux ajustés de moins de 5 %, 94,5 % de moins de 10 %.
- Tonalité [M] : 2,5 % seulement des morceaux sont transposés (presque toujours d'un demi-ton) ; key lock activé.
- EDM-CUE 2024 [M] : cues posés surtout sur des multiples de 8 et 16 mesures ; écart le plus fréquent 16 mesures.
- Zehren et al. [M] : un point de bascule tombe sur le temps fort d'un début de phrase.
- Mixgraph [É] : 70 % des enchaînements préparés à la main sont des mouvements Camelot classiques (18 % au hasard).
- SOONOS [É] : environ 46 % de fondus à l'EQ, 31 % de longs fondus, 4 % de coupes sèches.

Rien de publié ne chiffre la forme des faders, la vitesse du swap des basses ou la durée des filtres : ces valeurs
viennent du savoir de DJ.

## Par genre [L]

- **Deep house / house (118-126 BPM)** : intro de l'entrant posée sur l'outro du sortant, 16 à 32 mesures
  (deep house jusqu'à 64). L'entrant monte en 4 à 8 mesures, basses coupées ; les deux jouent presque à fond ;
  swap des basses sur le premier temps d'une phrase (après 2 phrases de 8) ; le sortant descend en environ 8
  mesures. Ordre : aigus, puis médiums, puis basses. Filtre passe-bas sur l'entrant ouvert sur 8 mesures, ou
  passe-haut léger sur le sortant.
- **Tech house (124-128 BPM)** : 16 mesures (8 à 32), entrée pendant l'outro après le drop du sortant ; gestes
  francs : swap des basses en un coup sur une frontière de 8 ou 16 mesures.
- **Techno (128-140 BPM)** : 16 à 32 mesures, parfois 64 et plus. Médiums de l'entrant amenés en environ 16
  mesures, aigus échangés en 6, basses en 3 ; le sortant baisse un peu, puis descend en environ 8 mesures.
  Jamais deux grosses caisses à pleine puissance. Passe-haut sur le sortant sur 8 à 16 mesures ; sortie en écho
  si conflit.
- **Minimal (125-130 BPM)** : 32 à 64 mesures et plus ; petits mouvements d'EQ, médiums d'abord, pas de swap
  brusque des basses.

## Paramètres proposés

| Paramètre | Deep house | House | Tech house | Techno | Minimal |
|---|---|---|---|---|---|
| Chevauchement (mesures) | 32 (16-64) | 16-32 | 16 (8-32) | 32 (16-64) | 64 (32-96) |
| Début | phrase de 16 | phrase de 16 | phrase de 8/16 | phrase de 16 | phrase de 16/32 |
| Montée de l'entrant | 8 | 4-8 | 2-4 | 4-8 | 16 |
| Maintien des deux | ≈ 50 % | ≈ 50 % | court | ≈ 50 % | ≈ 60 % |
| Descente du sortant | 8-16 | 8 | 2-4 | 8 | 16 |
| Courbe de volume | puissance constante | à fond puis sortie | à fond puis coupe | à fond puis sortie | puissance constante |
| Swap des basses | après 2 phrases de 8 | 1re mesure d'une phrase de 16 | frontière de 8/16 | 1re mesure d'une phrase de 16 | milieu |
| Durée du swap | 2-4 temps | ≤ 1 temps | instantané | ≤ 1 temps (ou ≈ 3 mesures) | 2-4 mesures |
| Basses de l'entrant avant swap | coupées | coupées | coupées | coupées | −10 à −15 dB |
| Ordre des bandes | aigus, médiums, basses | idem | idem | médiums, aigus, basses | médiums d'abord |
| Filtre | passe-bas entrant, 8 | passe-haut sortant, 8 | passe-haut rapide | passe-haut sortant 8-16 | aucun |
| Écart de tempo pour un fondu | ≤ 3 BPM | ≤ 3 | ≤ 3 | ≤ 4 | ≤ 3 |

## Sources

- Kim et al., ISMIR 2020 : https://ar5iv.labs.arxiv.org/html/2008.10267 et https://mir-aidj.github.io/djmix-analysis
- Kim, Yang, Nam, DAFx 2022 : https://www.dafx.de/paper-archive/details/f2sQEJSkwA4mhZ83iKqc4A
- Zehren et al. : https://ar5iv.labs.arxiv.org/html/2007.08411
- EDM-CUE : https://arxiv.org/html/2407.06823v1
- https://djtechtools.com/2012/03/11/eq-critical-dj-techniques-theory/
- https://www.digitaldjtips.com/7-things-nobody-tells-you-about-mixing-house-music/
- https://wearecrossfader.co.uk/blog/mix-like-a-techno-dj-3-ways-to-mix-techno/
- https://wearecrossfader.co.uk/blog/how-pro-djs-mix-house-tech-how-its-done/
- https://blog.pioneerdj.com/?p=6295
- https://www.mixgraph.io/mixing-guide/minimal-techno, https://www.mixgraph.io/mixing-guide/tech-house [É]
- https://soonos.life/how-to/improve-dj-transitions [É]
