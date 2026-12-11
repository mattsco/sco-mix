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
uv run sco-mix -p "Ma playlist" analyze   # features librosa + Discogs-EffNet (≈ 2 s par morceau ; --clap en plus)
uv run sco-mix -p "Ma playlist" map       # t-SNE, UMAP, clusters → out/<slug>/map.html
uv run sco-mix -p "Ma playlist" routes    # réseau de routes → data/playlists/<slug>/route_table.json
uv run sco-mix -p "Ma playlist" simulate  # soirées simulées : pas, sauts hors route, variété
uv run sco-mix -p "Ma playlist" push      # table → <ha_share>/<slug>.json sur la machine Home Assistant
uv run sco-mix follow --dry-run --duration 30   # le suiveur ici, sans toucher à la file : tables locales
                                                # (data/playlists/*), ou --table <dossier> pour d'autres
uv run sco-mix eval                       # comparer les espaces de features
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
- **CLAP** (`laion/larger_clap_music`, option `--clap`) : embedding audio-texte, plus faible ici.

**Tempo.** `librosa.feature.tempo` sort des valeurs crantées (117,5 / 123,0 / 129,2), et
`librosa.beat.beat_track` comme `onset_detect` plantent (segfault numba dans `peak_pick`) sur
macOS arm64. Le tempo est estimé par autocorrélation de l'enveloppe d'attaques, période fractionnaire
affinée sur ses 8 premiers multiples. Contre les BPM de Deezer : 96 % à moins de 2 %, écart médian
0,12 BPM ; le reste est surtout de la drum & bass (ambiguïté 2:3).

### Quel espace pour « deux morceaux proches se ressemblent » ?

`sco-mix eval` mesure, sur les 5 plus proches voisins de chaque morceau d'une playlist de 689 morceaux
de musique électronique :

| Espace | Écart de tempo médian | Tonalités compatibles | Même artiste | Même style Discogs dominant | Silhouette (k = 8) |
|---|---|---|---|---|---|
| hasard | 4,8 BPM | 0,19 | 0,003 | 0,14 | — |
| features faites main | 3,4 BPM | 0,74 | 0,013 | 0,22 | 0,052 |
| CLAP | 4,1 BPM | 0,22 | 0,005 | 0,17 | 0,082 |
| Discogs-EffNet | **2,0 BPM** | 0,18 | 0,021 | **0,46** | 0,062 |
| faites main + CLAP | 3,7 BPM | 0,55 | 0,010 | 0,21 | 0,046 |
| **faites main + EffNet** (défaut) | 2,1 BPM | 0,48 | **0,023** | 0,39 | 0,035 |

- EffNet bat CLAP sur tous les critères indépendants du modèle (tempo, artiste).
- EffNet ignore la tonalité (au niveau du hasard) ; seules les features faites main la captent.
  Les combiner garde presque le tempo d'EffNet et la moitié des voisins en tonalité compatible.
- La silhouette reste basse partout : une playlist homogène ne se coupe pas en groupes nets, ce sont
  des tranches d'un continuum. Ce qui compte, c'est la qualité des voisinages, d'où les routes.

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
une radio ou une playlist non cartographiée n'est jamais touchée. Sur une file cartographiée :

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

### Transitions longues : patch local de Music Assistant

Le Smart Fade de Music Assistant 2.10.15 mixe sur 8 mesures au plus (16 entre deux morceaux sans voix),
avec un fondu enchaîné continu : à l'oreille, une seconde de montée et quelques secondes ensemble.
`ma-patch/` le rapproche d'un enchaînement de DJ house :

- 32 mesures quand les tonalités s'accordent (16 avec étirement de tempo) ; tampon de 45 à 96 s ;
- volume : B monte sur environ 3/16 du mix (6 mesures sur 32), les deux morceaux restent à −1,5 dB,
  puis A sort sur la même durée ;
- bandes en décalé : les aigus de B d'abord, ses médiums sur les 4 mesures avant l'échange, puis l'échange
  des basses en 2 temps, sur une mesure multiple de 8 vers le milieu du mix ;
- le mix finit (et commence) sur la grille de phrases de 16 mesures de A, si cela coupe au plus 8 mesures
  de sa fin.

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
