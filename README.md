# sco-mix

Cartographier une playlist de [Music Assistant](https://music-assistant.io), tracer des **routes** de
morceaux voisins sur cette carte, puis faire suivre ces routes à la lecture : quand le **Smart Fade**
de Music Assistant est actif, chaque transition mixe deux morceaux qui se ressemblent.

```
Music Assistant ──fetch──▶ analyse audio ──▶ carte t-SNE ──▶ réseau de routes ──push──▶ add-on suiveur ──▶ file de lecture
 (playlist)                (librosa,          + clusters      (arbre couvrant,          (Home Assistant)     (Smart Fade)
                            Discogs-EffNet)                    intersections)
```

Tout le calcul (audio, carte, routes) se fait sur un ordinateur. La machine Home Assistant ne reçoit
qu'une table de routes et un petit suiveur qui la consulte.

## Installation

```bash
git clone https://github.com/mattsco/sco-mix && cd sco-mix
uv sync
cp sco-mix.example.toml sco-mix.toml   # puis renseigner Music Assistant, les playlists, audio_root, ha_ssh
```

Prérequis : Python 3.12, `ffmpeg` (pour décoder M4A/MP3), un jeton longue durée de Music Assistant, et
les fichiers audio de la playlist accessibles en local (copie ou partage monté) : le fournisseur
« fichiers » de Music Assistant donne à chaque morceau un chemin relatif, retrouvé sous `audio_root`.

## Commandes

```bash
uv run sco-mix all                    # toutes les playlists de `playlists` : fetch, analyze, map, routes, push
uv run sco-mix push --addon           # la première fois : copier aussi l'add-on suiveur (voir follower/README.md)

# ou pas à pas, pour une playlist (-p, sinon la première de la liste)
uv run sco-mix -p "Ma playlist" fetch     # lit la playlist dans Music Assistant → data/playlists/<slug>/tracks.parquet
uv run sco-mix -p "Ma playlist" analyze   # librosa, Discogs-EffNet, tonalités S-KEY et EDMA (≈ 3 s par morceau ; --clap en plus)
uv run sco-mix -p "Ma playlist" map       # t-SNE, UMAP, clusters → out/<slug>/map.html
uv run sco-mix -p "Ma playlist" routes    # réseau de routes → data/playlists/<slug>/route_table.json
uv run sco-mix -p "Ma playlist" simulate  # soirées simulées : pas, sauts hors route, variété
uv run sco-mix -p "Ma playlist" push      # table → <ha_share>/<slug>.json sur la machine Home Assistant
uv run sco-mix follow --dry-run --duration 30   # le suiveur ici, sans toucher à la file : tables locales
                                                # (data/playlists/*), ou --table <dossier> pour d'autres
uv run sco-mix eval                       # comparer les espaces de features
uv run sco-mix tracks audit <dossier>     # contrôle des fichiers audio (silences, sonie, écrêtage, stéréo…)
uv run sco-mix tracks clean <dossier> --apply   # corrige sans perte ce qui peut l'être (originaux gardés)
```

L'analyse audio est un cache partagé par toutes les playlists (`data/`), et reprend là où elle s'est
arrêtée : un morceau déjà analysé pour une playlist ne l'est pas une deuxième fois. `data/` et `out/`
restent en local (ignorés par git).

**Depuis la version 0.1** (une seule playlist) : remplacer `playlist = "…"` par `playlists = ["…"]`
dans `sco-mix.toml`, déplacer `data/tracks.parquet` et `data/route_table.json` dans
`data/playlists/<slug>/`, effacer `out/*.html|js|csv`, relancer `sco-mix map` et `routes`, puis
`sco-mix push --addon` : le push retire l'ancienne `route_table.json` de la machine Home Assistant, et
l'option `table` de l'add-on doit pointer sur le dossier (`/share/sco-mix`).

**Petites playlists.** La perplexité de t-SNE, le voisinage d'UMAP et le nombre de clusters
s'adaptent à la taille (perplexité ≤ (n − 1)/3, ~10 morceaux par cluster en moyenne ; Ward peut
quand même isoler un morceau atypique). Sur une playlist
d'une cinquantaine de morceaux, attendre 2 à 5 routes ; `sco-mix routes --fold 2` en donne plus et plus
courtes.

## Méthode

### Analyse audio

Chaque morceau est écouté sur **trois fenêtres de 30 s à 20 %, 50 % et 80 %** de sa durée : ni l'intro
ni l'outro, souvent une boucle de batterie seule en musique électronique.

- **Features faites main** (librosa) : tempo, clarté de la pulsation, densité d'attaques ; tonalité et
  mode (profils de Krumhansl, notation Camelot) ; 20 MFCC, chroma ramené à la tonique, tonnetz,
  contraste, brillance, énergie. Chaque groupe pèse le même poids, sinon les 40 colonnes de MFCC
  écrasent le tempo.
- **Discogs-EffNet** (Essentia / MTG-UPF, en ONNX) : embedding de 1280 dimensions d'un réseau entraîné
  à reconnaître 400 styles Discogs (Deep House, Minimal, Dub Techno…), et score de chaque style.
  Le front-end vient du paquet `essentia` (`TensorflowInputMusiCNN`) ; le modèle est téléchargé au
  premier lancement dans `models/`.
- **Tonalité de Smart Fades** (`scomix/keys.py`) : Smart Fades lit la tonalité avec **S-KEY** (Deezer,
  ICASSP 2025, MIT), et ne fait un mix long que si les deux tonalités sont compatibles. Le même réseau
  tourne ici, avec les poids de Music Assistant 2.10.15 (identiques à 10⁻⁶ près sur 40 morceaux), et
  Essentia `KeyExtractor(profileType="edma")` donne un deuxième avis indépendant. Sur la playlist de
  test, S-KEY et EDMA tombent sur la même case Camelot pour 70 % des morceaux, S-KEY et la tonalité
  Krumhansl de librosa pour 47 % seulement.
- **CLAP** (`laion/larger_clap_music`, option `--clap`) : embedding audio-texte, plus faible ici.

**Tempo.** `librosa.feature.tempo` sort des valeurs crantées (117,5 / 123,0 / 129,2), et
`librosa.beat.beat_track` comme `onset_detect` plantent (segfault numba dans `peak_pick`) sur
macOS arm64. Le tempo est estimé par autocorrélation de l'enveloppe d'attaques, période fractionnaire
affinée sur ses 8 premiers multiples. Contre les BPM de Deezer : 96 % à moins de 2 %, écart médian
0,12 BPM ; le reste est surtout de la drum & bass (ambiguïté 2:3).

### Quel espace pour que deux voisins s'enchaînent ?

Smart Fades fait un **mix long** quand les tempos sont à 8 % ou moins et les tonalités compatibles sur
la roue Camelot (même case, ±1 dans la même lettre, relative majeure / mineure), selon S-KEY. Au-delà
de 8 %, il fait un fondu court. Un DJ, lui, veut 2,5 % au plus. L'espace **`dj`** (défaut) est construit
pour ça :

- Discogs-EffNet, l'embedding de 1280 dimensions (pas les 400 scores de styles), PCA 30, norme
  quadratique moyenne 1 ;
- le tempo en log, à raison de 0,4 par tranche de 2,5 % d'écart ;
- la tonalité S-KEY sur la roue Camelot : cercle de rayon 1 (±1 case = 0,52), la lettre sur un troisième
  axe avec le même écart, pour qu'une relative majeure / mineure coûte autant que ±1 case.

`sco-mix eval` le mesure sur les 5 plus proches voisins et sur les **pas des routes** (t-SNE, arbre
couvrant, routes repliées : ce que le suiveur fait jouer). « Camelot EDMA » contrôle avec un détecteur
indépendant qu'on rapproche des tonalités vraiment compatibles, pas seulement de l'avis de S-KEY.
« Enchaînement » = 0,4 × tempo ≤ 2,5 % + 0,4 × Camelot S-KEY + 0,2 × même famille de style.

Pas des routes, playlist de test (689 morceaux, surtout deep house, house, techno, minimal) :

| Espace | Écart de tempo médian | Tempo ≤ 2,5 % | Camelot S-KEY | Camelot EDMA | Même famille | Même artiste | Mix long | Enchaînement |
|---|---|---|---|---|---|---|---|---|
| hasard | 4,8 BPM | 0,39 | 0,22 | 0,20 | 0,36 | 0,003 | 0,17 | 0,32 |
| features faites main | 3,7 BPM | 0,46 | 0,51 | 0,48 | 0,46 | 0,019 | 0,42 | 0,48 |
| Discogs-EffNet | 2,1 BPM | 0,63 | 0,25 | 0,21 | **0,71** | **0,028** | 0,23 | 0,49 |
| faites main + EffNet (ancien défaut) | 2,7 BPM | 0,58 | 0,36 | 0,33 | 0,66 | 0,022 | 0,33 | 0,51 |
| **dj** | **1,1 BPM** | **0,89** | **0,92** | **0,65** | 0,61 | 0,017 | **0,92** | **0,84** |

Playlist de 53 morceaux pop, jazz, soul (tempos de 85 à 178 BPM) :

| Espace | Écart de tempo médian | Tempo ≤ 2,5 % | Camelot S-KEY | Camelot EDMA | Même famille | Même artiste | Mix long | Enchaînement |
|---|---|---|---|---|---|---|---|---|
| hasard | 22,8 BPM | 0,08 | 0,22 | 0,21 | 0,25 | 0,007 | 0,06 | 0,17 |
| faites main + EffNet | 19,8 BPM | 0,10 | 0,29 | 0,33 | **0,58** | 0,038 | 0,06 | 0,27 |
| **dj** | **2,2 BPM** | **0,65** | **0,42** | 0,33 | 0,35 | 0,019 | **0,42** | **0,50** |

- Sur la playlist électronique, 92 % des pas de route deviennent des mix longs, contre 33 %. Le contrôle
  EDMA double (0,33 → 0,65) : le gain harmonique est réel. On perd un peu de cohérence de style
  (0,66 → 0,61, le hasard est à 0,36) et d'artistes partagés.
- Sur une petite playlist variée, on ne peut pas tout avoir : `dj` aligne les tempos et double les mix
  longs, mais met côte à côte du jazz et de la pop de même tempo ; `combined_effnet` garde les styles
  ensemble et laisse 20 BPM d'écart entre voisins.
- L'espace se choisit par playlist dans `sco-mix.toml` : `features = "dj"` pour toutes, et
  `features_by_playlist = { "Ma petite playlist" = "combined_effnet" }` pour les exceptions.
- N'ont rien apporté (mesuré, puis retiré) : la part des basses sous 120 Hz, des médiums et des aigus,
  la présence de voix, de tonalité et la « dansabilité » (têtes Discogs-EffNet), l'énergie et la densité
  d'attaques : à tous les poids, ils diluent tempo et tonalité sans gain mesurable. Les features faites
  main (MFCC, contraste…) non plus. Les 400 scores de styles EffNet au lieu de l'embedding gagnent en
  famille, mais c'est circulaire (les familles en sont tirées) et on perd en tempo et en artistes.
  Pondérer la tonalité par la confiance du détecteur fait baisser les deux scores Camelot.
- EffNet seul ignore la tonalité (au niveau du hasard) ; la tonalité Krumhansl de librosa, elle, est
  contredite par S-KEY une fois sur deux : optimiser la carte sur elle n'aidait guère Smart Fades.

### Carte et clusters

PCA à 30 dimensions, puis t-SNE (perplexité 30) et UMAP pour la carte, et classification hiérarchique
de Ward (k = 8) **dans l'espace complet** : t-SNE déforme distances et densités, ses îlots ne prouvent
rien. Un cluster est nommé par les styles Discogs qui le distinguent du reste de la playlist.

### Routes

Une route ne relie que des morceaux **voisins sur la carte** :

1. **arbre couvrant minimal** des points t-SNE : le réseau le plus court qui relie tous les morceaux ;
2. **découpage en routes** : la route principale est le plus long chemin de l'arbre ; à chaque
   embranchement, la branche la plus longue continue la route et les autres deviennent des routes qui
   partent de ce point, une **intersection** ;
3. les branches de 6 morceaux ou moins (`--fold`) sont repliées dans la route voisine, pour que chaque
   morceau soit sur une route.

Sur la playlist de test : 27 routes (8 à 205 morceaux), 25 intersections, tous les morceaux couverts ;
un pas vaut en médiane 1,5 fois la distance au plus proche voisin, contre 27 fois en lecture aléatoire.

### Suiveur

L'add-on (`follower/`, Python + websockets) écoute les événements de Music Assistant. Il lit toutes les
tables du dossier partagé (une par playlist) et n'agit que sur une file **cartographiée** : au moins 20
morceaux, dont 95 % dans une même table. C'est le contenu de la file qui compte, pas qui l'a lancée :
une playlist cartographiée lancée par une automatisation (un réveil, par exemple) est suivie aussi ;
une radio ou une playlist non cartographiée n'est jamais touchée. **Lancer un seul morceau** d'une playlist
cartographiée suffit aussi (depuis 0.2.6) : une courte file dont tous les morceaux sont dans une table est
prise en charge, et la route continue à partir de ce morceau. Et si l'on lance (« lire maintenant ») un
morceau d'une playlist cartographiée dans n'importe quelle file (le réveil, une radio, une file « hors
carte »), la route repart de lui, sur sa propre carte, et ne retombe plus sur l'autre playlist (0.2.9). Sur une file cartographiée :

- il avance sur la route vers le voisin pas encore joué ;
- à une intersection, il **tire au sort** la branche, pour que deux soirées ne se ressemblent pas ;
- au bout d'une route, il saute au morceau non joué le plus proche sur la carte ;
- il place ce morceau en « suivant » dans la file (déplacé s'il y est déjà, ajouté sinon), et le fondu
  enchaîné fait la transition ;
- « déjà joué » se lit dans la file (ce qui précède le morceau en cours) : rien n'est perdu si l'add-on
  redémarre, et « précédent » ne fait pas boucler ;
- une fois tout joué, la file s'arrête comme une playlist ordinaire ; en répétition « all », il repart
  sur le réseau ;
- si la file est rebrassée juste après le lancement (un `shuffle_set` dans un réveil, par exemple), il
  remet son suivant en place.

**Smart Fades seulement sur les routes.** Dans Music Assistant 2.10, Smart Fades est un module d'analyse
audio du serveur (beats, énergie, tonalité) qui rend le fondu enchaîné « intelligent » ; le fondu
lui-même s'active file par file (`player_queues/crossfade`). Avec l'option `manage_crossfade` (par
défaut), le suiveur allume le fondu quand une file cartographiée démarre et le coupe quand on passe à
autre chose, s'il l'avait allumé lui-même. Il suffit donc de couper le fondu du lecteur une fois : il ne
se rallume que pour les routes.

Aucune playlist n'est créée. En simulation sur la playlist de test, une soirée complète joue chaque
morceau une fois, avec un pas médian de 1,6 fois la distance au plus proche voisin ; il reste un saut
à chaque bout de route (≈ 5 % des transitions). Deux soirées partant du même morceau n'ont que 2 % de
morceaux à la même place sur les 50 premiers.

### Écouter les transitions : le jeu de test

Avec de vrais morceaux, une intro creuse empêche de juger le calage. `sco-mix testkit gen` fabrique huit
morceaux synthétiques (grosse caisse sur chaque temps, clap, charleston, un accord tenu par morceau, rien de
creux) qui visent chacun un cas du planificateur de Smart Fades : même tempo, 3 % d'écart (étirement),
tonalités opposées, plus de 8 % d'écart (fondu court), passage de 44,1 à 96 kHz, morceaux sans analyse.
Un blanc s'entend comme un accord qui s'interrompt, un beat mal calé comme un galop. Copier
`out/testkit` dans la bibliothèque de Music Assistant, puis `sco-mix testkit table` et
`sco-mix -p "sco-mix test" push` : la table indique `min_items: 8`, le suiveur prend donc la file en charge
dès huit morceaux. Détails et liste des transitions : `scomix/testkit.py`.

**Enceintes WiiM / LinkPlay (en cours de vérification).** En protocole natif, Music Assistant envoie un
fichier par morceau (le WiiM gère le « gapless ») et cuit le fondu dans le flux de chaque morceau ; on y a
entendu un blanc au changement. Piste testée : le flux continu (`flow_mode` du lecteur, via
`config/players/save`), où le fondu se fait dans un flux unique. Le jeu de test sert à trancher.

### Contrôler et nettoyer les fichiers audio

Un mix se rate aussi à cause du fichier : dix secondes de silence à la fin, un MP3 ré-encodé en FLAC, un
canal muet. `sco-mix tracks audit <dossier>` décode chaque fichier en entier et ne modifie rien. Il écrit
`out/tracks/<dossier>.csv` (et `.json`) avec, par fichier :

| Contrôle | Signalé quand |
|---|---|
| Décodage | ffmpeg rapporte une erreur (fichier tronqué, abîmé) |
| Silence au début / à la fin | plus de 2 s / 3 s sous −60 dBFS |
| Trou de silence au milieu | plus de 8 s |
| Sonie (EBU R128) | plus de 4 LU d'écart avec la médiane du dossier |
| Crête vraie | au-dessus de +2 dBTP |
| Écrêtage | plus de 0,5 % d'échantillons collés à pleine échelle (3 de suite) |
| Décalage continu (DC) | moyenne d'un canal au-delà de 0,01 |
| Stéréo | canaux identiques (faux stéréo), canal muet, opposition de phase, déséquilibre de plus de 3 dB |
| Coupure du spectre | FLAC coupé sous 17,5 kHz (vient d'un MP3 ; entre 17,5 et 19 kHz, voir la colonne `cutoff_khz`), MP3/AAC coupé sous 16,5 kHz (≈ 128 kb/s) |
| Échantillonnage | autre que 44,1 ou 48 kHz (le flux continu de Music Assistant redémarre en boucle sur du 96 kHz) |
| Durée | moins de 90 s, plus de 20 min |
| Tags, pochette | titre ou artiste absent, pas de pochette, pochette de moins de 300 px |
| Extension | ne correspond pas au codec (de l'AAC dans un `.mp3`) |
| Doublons | même titre et mêmes artistes une fois normalisés |

`sco-mix tracks clean <dossier>` refait l'audit (ou reprend celui de `--report`) puis dit ce qu'il corrigerait ; avec `--apply`, il le fait :
silence de fin ramené à 1 s et de début à 0,3 s, plus de 48 kHz rééchantillonné en 44,1 kHz, AAC mal
nommé remuxé en `.m4a`. Rien n'est réencodé avec perte : un FLAC reste un FLAC, un MP3 ou un AAC est coupé à
la trame près. Tags et pochette sont recopiés, et chaque original est d'abord copié dans
`<dossier> (originaux avant nettoyage)` (ou `--backup`). Le reste (écrêtage, faux sans-perte, doublons) se
règle à la main, en retrouvant une meilleure source.

Le volume n'est pas modifié dans les fichiers : Music Assistant normalise déjà chaque morceau à la lecture
(`volume_normalization_tracks`, cible `volume_normalization_target`, −14 LUFS par défaut). Après un
nettoyage, refaire les analyses Smart Fades des fichiers modifiés : leur fin, voire leur début, a bougé.

### Transitions longues : patch local de Music Assistant

Le Smart Fade de Music Assistant 2.10.15 mixe sur 8 mesures au plus (16 entre deux morceaux sans voix),
avec un fondu enchaîné continu : à l'oreille, une seconde de montée et quelques secondes ensemble.
`ma-patch/` le rapproche d'un enchaînement de DJ house :

- 32 mesures quand les tonalités s'accordent, 16 sinon (ou quand il faut beaucoup étirer le tempo) ;
  tampon de 45 à 96 s ;
- volume : B monte sur environ 12 s (4 à 8 mesures, au plus un tiers du mix), linéairement en dB depuis
  −40 dB : on l'entend à peine au début. Les deux morceaux restent à −1,5 dB, puis A sort de la même façon ;
- bandes en décalé : les aigus de B d'abord, ses médiums sur les 4 mesures avant l'échange, puis l'échange
  des basses en 2 temps, sur une mesure multiple de 8 vers le milieu du mix ;
- le mix finit (et commence) sur la grille de phrases de 16 mesures de A : la ligne suivante si A est
  encore audible jusque-là (la fin « grosse caisse » de A s'arrête parfois une ou deux mesures avant),
  sinon la précédente si cela coupe au plus 8 mesures de sa fin ;
- l'étirement de tempo se règle sur un tempo lu de façon robuste sur la grille de temps (médiane des
  séries de 16 temps), et non sur le BPM stocké. Ce BPM est faussé quand l'analyse ajoute des temps
  dans les breaks : +1,3 % sur un morceau à 118 BPM, assez pour que les deux morceaux se décalent de
  plus d'un temps en une minute de mix. Contrôlé contre le tempo de l'audio (autocorrélation des
  attaques) sur 630 enchaînements d'une playlist de 689 morceaux : l'écart de tempo qui reste après
  l'étirement dépasse 0,5 % dans 9 cas, contre 153 avec le BPM stocké ;
- dans les 96 s mixées de chaque morceau, les temps que l'analyse a égarés (intro calme, fill) sont remis
  sur la ligne régulière que suit le reste de la fenêtre, si au moins 90 % des temps la suivent à 40 ms
  près et que les mesures n'en deviennent pas moins régulières. Exemple : une intro de charleston placée
  à 240 ms de la grille du morceau, et B entrait à presque une demi-pulsation de A. Sur 1378 fenêtres,
  126 sont corrigées ; là où l'on entend une grosse caisse, les temps déplacés retombent dessus dans
  27 fenêtres et s'en écartent dans 7.

Un mix plus court que 12 mesures garde le comportement d'origine. Mesuré hors ligne à 124 BPM : 62 s de
mix, 12 s de montée, 38 s ensemble, 12 s de sortie.

```bash
export MA_DOCKER_SSH=root@homeassistant.local   # un SSH où « docker » répond
ma-patch/smartfades.sh status
ma-patch/smartfades.sh apply --restart           # sans --restart : fichiers en place, effet au prochain redémarrage
ma-patch/smartfades.sh revert --restart
```

Le patch vit dans le conteneur de l'add-on : une mise à jour de Music Assistant, un redémarrage de
l'add-on ou de la machine l'efface. `status` le dit ; `apply` le remet. Après une mise à jour, si le code
a bougé, `apply` refuse sans rien toucher : il faut adapter le patch. Sous Home Assistant OS, `docker`
n'est accessible que depuis l'add-on « Advanced SSH & Web Terminal », mode protection désactivé.

## La page

`out/map.html` s'ouvre depuis le disque (Chrome) : carte t-SNE ou UMAP, couleur par cluster, tempo,
mode ou style Discogs ; le réseau de routes dessiné sous les points. Un clic sur un point le joue puis
enchaîne la suite de sa route ; à chaque intersection, la liste propose de changer de route.

## Existant consulté

- [ml4a AudioTSNEViewer](https://github.com/ml4a/ml4a-ofx/tree/master/apps/AudioTSNEViewer) : 13 MFCC +
  deltas sur la première seconde de chaque son, t-SNE, lecture au survol. Pensé pour des échantillons ;
  la lecture au clic de la page en reprend l'idée.
- arXiv 2405.06747, *Music Emotion Prediction Using Recurrent Neural Networks* : un t-SNE de features
  librosa y est jugé peu séparé, ce que confirment les mesures ci-dessus.

## Licence

MIT.
