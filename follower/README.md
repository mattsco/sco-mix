# sco-mix follower (add-on Home Assistant)

Écoute Music Assistant. Quand un lecteur joue un morceau de la table de routes **et que son Smart Fade
est actif**, place en « suivant » un voisin de ce morceau sur la carte : le Smart Fade mixe alors deux
morceaux voisins. La table est un **grand cycle** par tous les morceaux (deux par défaut, un par soirée) :
le suiveur avance sur le cycle de la soirée, toujours dans le même sens.

Installation (add-on local) :

1. `sco-mix push --addon` copie ce dossier dans `/addons/sco_mix_follower` (ou `/local_apps/…` selon la version) et la table de routes dans
   `/share/sco-mix/<slug>.json` ; chaque `sco-mix -p "Autre playlist" push` y ajoute la sienne.
2. Paramètres → Modules complémentaires → Boutique → ⋮ → Vérifier les mises à jour ; « sco-mix
   follower » apparaît dans « Modules complémentaires locaux ».
3. Installer, renseigner `token` (jeton longue durée de Music Assistant), démarrer.

Options : `table` (un fichier, ou le dossier de toutes les tables, `/share/sco-mix` par défaut), `ma_url` (défaut `ws://localhost:8095/ws`, l'add-on est sur le réseau de l'hôte comme Music
Assistant), `queues` (noms de lecteurs ou queue_id ; vide = tous), `table`.

Les tables sont relues dès qu'elles changent (ou qu'une nouvelle apparaît) : un nouveau
`sco-mix routes && sco-mix push` suffit, sans redémarrer l'add-on. Pour chaque file, le suiveur prend la
table qui en couvre au moins `min_share` (95 %).

Bouton « autre style » : `button_topic` est vide par défaut (pas de bouton). Y mettre le sujet MQTT de la
télécommande, et dans `button_payload` le message d'un appui. Jusqu'à la 0.5.3, un sujet était inscrit par
défaut : qui s'en servait sans l'avoir écrit dans ses options doit le saisir après la mise à jour.

## Pannes et tables repoussées (0.5.4)

- **Une commande échoue** (refusée, ou sans réponse en 30 s) : le morceau n'est tenu pour traité qu'une fois
  ses deux suivants en place. Le suiveur réessaie après 1, 5 puis 20 s, avec l'état de la file relu, puis
  abandonne pour ce morceau. Une réponse en retard est ignorée, la connexion reste ouverte.
- **Fondu allumé en cours de lecture** : les suivants sont placés avant de relancer le flux, qui transmet
  aussitôt le suivant de la file au lecteur.
- **Table repoussée pendant la soirée** : les morceaux joués et les suivants choisis sont traduits par nom de
  fichier dans la nouvelle table. `api/state` et `api/table` donnent sa `version` ; la galaxie et la carte
  rechargent la leur quand elle change, et « Jouer maintenant » refuse un indice pris sur l'ancienne.
- **Table 3D** : « le plus proche non joué » se mesure sur la carte 3D, comme dans `sco-mix simulate`.

Tests, contre un faux Music Assistant (`tests/fake_ma.py`), sans installer le reste du projet :

    uv run --no-project --with pytest --with "websockets>=13" pytest follower/tests

## Un grand cycle par soirée (0.3.3)

`sco-mix routes` ne découpe plus un arbre en routes : il calcule un cycle hamiltonien par tous les
morceaux (recherche locale 2-opt + Or-opt, coût = distance sur la carte, pénalité au carré au-delà de
deux voisins, tempo et tonalité ; voir `scomix/routes.py`), et un second qui partage moins de la moitié
de ses pas. Plus de cul-de-sac ni de bout de route : en simulation sur Sweet (782 morceaux), aucun pas
hors du cycle, plus long pas 7,1 fois la distance au plus proche voisin (borne inférieure 6,6, l'entrée
d'un îlot de la carte). Avant, une soirée complète faisait 51 à 54 pas hors route, jusqu'à 37 à 57.

Format : dans `roads`, une route dont le dernier indice répète le premier est un cycle fermé (le panneau
la trace fermée). Choix :

- le cycle de la soirée alterne d'un jour à l'autre (changé à midi) ; `/api/state` le donne
  (`cycle`, indice dans `roads`, pour chaque file et chaque table) ;
- le sens vient du morceau d'avant dans la file (c'est un voisin de cycle : on continue de l'autre
  côté) ; un morceau lancé depuis la carte part du côté où il reste le plus de morceaux non joués ;
- les deux voisins déjà joués : un voisin libre sur l'autre cycle, sinon le plus proche non joué.

Une ancienne table (réseau de routes, sans route fermée) est toujours suivie comme avant.

## Deux morceaux d'avance (0.3.1)

Quand un morceau démarre, Music Assistant transmet aussitôt le suivant de la file au lecteur pour
préparer le mix, et ne le déplace plus ensuite. Le suiveur, qui plaçait son choix à cet instant-là,
perdait parfois la course : un morceau de « Lecture auto » passait à la place du voisin (constaté le
2026-12-15 : deux sauts sur 24 transitions). Il garde désormais la file deux morceaux en avance : le
suivant est en place depuis le début du morceau précédent. « Jouer maintenant » depuis la carte envoie
le morceau et ses deux suivants sur la route d'un coup, pour la même raison. Seul reste possible un saut
au tout premier enchaînement d'un morceau lancé seul d'ailleurs (réveil, automatisation « Musique »),
quand la file contient déjà autre chose après lui.

## Carte dans Home Assistant (0.3.0)

L'add-on ajoute un panneau **« Carte sco-mix »** dans la barre latérale de Home Assistant (ingress :
connexion HA obligatoire, aucun jeton dans la page). Il montre :

- la carte t-SNE complète de chaque playlist cartographiée, dessinée en **carte spatiale** (0.3.2) :
  chaque style Discogs-EffNet dominant (les 7 plus fréquents de la playlist, les autres en « Autres »)
  est un **territoire** (là où il est le plus dense), avec des bandes plus claires vers son cœur et son
  nom encadré ; les morceaux sont des planètes nommées (autant de noms que la place permet, plus en
  zoomant) ; les **routes** du suiveur sont des voies blanches, numérotées à mi-parcours ; une grille
  lettres × chiffres sert de repère (« Secteur K12 » sur la fiche) ; nébuleuses et étoiles au fond ;
- toucher un style de la légende fait ressortir son territoire et ses morceaux ;
- le **voyage** : ce qui a joué, dans l'ordre réel, tracé gainé bien plus épais que les voies ; le
  morceau en cours en cible, qui bat au tempo et brille selon l'énergie réelle du son (enveloppe RMS de
  l'analyse Smart Fades, `audio_analysis/wave_form`, calée sur la position de lecture) ; le cap vers les
  deux suivants prévus en pointillés ;
- **le mix** : Music Assistant passe au morceau suivant au début du fondu ; pendant ce fondu (estimé à
  32 mesures au tempo du morceau, 96 s au plus, comme le long fondu du patch), un vaisseau lumineux
  parcourt l'arête précédent → en cours, qui s'allume derrière lui ; l'ancien point s'éteint, le nouveau
  s'allume. Le bouton ✦ coupe les animations (une image par seconde). `?demo` dans l'adresse anime le
  morceau en cours comme s'il jouait (test sans son) ;
- toucher un point ouvre sa fiche (titre, artiste, styles, tempo, tonalité, route) avec **« Jouer
  maintenant »** : le morceau est lu tout de suite dans la file du lecteur, et le suiveur repart de lui.

Glisser pour se déplacer, pincer (ou la molette) pour zoomer, double toucher dans le vide pour
zoomer. Les données viennent de la clé `view` des tables (`sco-mix routes`, depuis cette version) :
relancer `sco-mix routes` et `sco-mix push` pour une table plus ancienne. Option `panel_player` :
nom ou queue_id du lecteur où « Jouer » lance le morceau (vide = celui qui joue, sinon le premier
disponible). Le serveur du panneau écoute sur le port 8642 de l'hôte et ne répond qu'à la passerelle
ingress de HA (172.30.32.2).

Test local, sans toucher à la file : `python follower.py … --dry-run --panel-port 8642 --panel-allow 127.0.0.1`,
puis http://localhost:8642/.

## Galaxie : la carte en 3D, à regarder (vue principale depuis 0.4.0)

Depuis 0.4.0, le suiveur suit les cycles **3D** (tables poussées par `sco-mix push --dims 3`) et le
panneau de Home Assistant s'appelle **« Galaxie sco-mix »** : sa page d'accueil est la galaxie ; la carte
2D reste servie à `carte` (elle n'y trace plus les cycles 3D, qui feraient de grands sauts à plat).

La galaxie (http://localhost:8642/ en local) montre la carte en 3D, façon visualiseur Milkdrop : à regarder plutôt qu'à toucher. Chaque morceau est un
astre de la couleur de son style, chaque style une nébuleuse, le cycle de la soirée un fil de lumière où
courent des comètes dans le sens de la marche. La caméra tourne lentement autour du morceau en cours,
s'éloigne au milieu du morceau (plan large), revient vers la fin ; pendant le mix (même estimation que
la carte : 32 mesures, 96 s au plus) on passe **en vue subjective** (0.4.1) : la caméra est dans le
vaisseau, cap sur la planète d'arrivée, champ de vision élargi, et le vol traverse un tunnel de
**portes du tempo**, une par battement : chaque porte porte deux anneaux qui arrivent ensemble, celui du
morceau de derrière (dedans, sa couleur, qui s'efface au fil du mix) et celui du suivant (dehors, qui
s'affirme) : les deux grilles calées par Smart Fades. Portes plus grandes à chaque mesure, blanches à
chaque phrase (16 mesures), éclair blanc vers la moitié du fondu, à l'échange des basses. Le vaisseau
s'arrête devant la planète, puis la caméra reprend son orbite.
**Décompte** (0.4.2) : les 10 dernières secondes avant le mix, un compte à rebours en bas de l'écran
(10 … 4 « mix vers <suivant> », 3 … 1 « allumage » : la caméra tremble, la planète visée s'allume), puis
« décollage » quand le vaisseau part. Début du mix estimé : durée du morceau en cours moins la durée du
mix suivant (même estimation que le vol) ; si Smart Fades part plus tôt, le décollage coupe le décompte.
**Se repérer** : le nom de chaque style flotte au cœur de sa nébuleuse, là où ses astres sont le plus serrés,
et celui du morceau suivant (« ensuite ») à côté de son astre. Les noms s'écartent les uns des autres,
s'effacent au bord et pendant le vol (`?labels=0` : sans noms). Au milieu du morceau, le plan large montre la
galaxie presque entière ; le fil du cycle prend la couleur des astres qu'il relie.
Battement au tempo du morceau, lumière selon l'énergie réelle du son (même enveloppe que la carte),
rémanence par feedback WebGL. Autre texte : le titre en cours, toujours affiché en bas à gauche ; pendant
le mix, les deux tempos et le morceau d'où l'on vient (`?title=fade` : le titre s'efface après quelques
secondes, comme avant 0.4.1). On peut **dézoomer** : pincer (ou la molette) éloigne ou rapproche la caméra,
jusqu'à 6 fois plus loin que le cadrage automatique, réglage gardé d'une visite à l'autre ; double
toucher pour revenir au cadrage automatique.

Positions : la clé `xyz` d'une table 3D (`sco-mix routes --dims 3`) ; sinon, profondeur provisoire tirée
de `xy` (relief de bruit doux, légère strate par style). WebGL 1, sans bibliothèque ; sans WebGL, un
message renvoie vers la carte. Adresse : `?demo` (ou `?demo=90`, secondes par morceau) parcourt le cycle
comme si la soirée jouait, sans son ; `?q=0.7` rend en plus basse définition pour un appareil faible ;
l'image prend la définition de l'écran (2 pixels par pixel CSS au plus) et descend d'un cran toute seule si
l'appareil ne suit pas, réglage retenu (`?dpr=1` la fixe) ;
`?fps=` (30 par défaut) ; `?title=0` sans titre, `?title=fade` titre fugace ; `?debug` affiche images/s et expose `galaxyBench(n)`.
