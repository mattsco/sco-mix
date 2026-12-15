# Analyses Smart Fades calculées hors de Music Assistant

Music Assistant 2.10.15 analyse chaque morceau (tempo, temps, mesures, tonalité, voix,
énergie par bande) pour ses fondus « Smart Fades ». Sur un petit serveur, c'est lent.
Ces scripts font le même calcul sur une autre machine, avec le code de MA lui-même, puis
rangent le résultat dans la base de MA comme MA le ferait.

## Calculer

Il faut un environnement Python avec le code source de MA 2.10.15 et ses modèles
(torch, beat-this, kaldi-native-fbank, nnAudio, librosa, soxr). Lancer depuis le
dossier source de MA :

    printf '%s\n' '["Dossier/Morceau.flac", "/chemin/local/Morceau.flac"]' \
      | SF_THREADS=2 PYTHONPATH=. python -W ignore analyze.py SORTIE/

Le premier champ est le chemin du morceau tel que MA le connaît (son `item_id`), le
second le fichier local. Une ligne JSON par morceau ; plusieurs processus en
parallèle sur des listes séparées vont plus vite. Les sorties déjà présentes sont
sautées, donc on peut reprendre un calcul interrompu.

ffmpeg tourne avec `-nostdin` : sans ça, il lit la liste des morceaux sur l'entrée
standard, en saute des lignes et peut s'arrêter en cours de décodage (une lettre « q »
suffit). Le script vérifie aussi que la durée décodée est celle du fichier.

`check_durations.py SORTIE 'listes*.jsonl'` contrôle après coup que chaque analyse
correspond à un morceau de la liste et couvre tout le fichier.

## Importer

La base de MA est verrouillée en exclusif tant que MA tourne : l'import se fait MA
arrêté, avec le code de MA (même image docker), après une sauvegarde de `library.db`.

    import_db.py /data/library.db <instance du fournisseur> SORTIE/ [--only item_id ...] [--replace] [--dry-run]

Les lignes déjà présentes en version 3 ne sont pas touchées (sauf avec `--replace`, à
utiliser quand le fichier lui-même a changé, par exemple des silences coupés : l'ancienne
grille de temps ne lui correspond plus), et l'échec éventuel
enregistré pour le morceau est effacé, comme le fait MA.

Redémarrer MA par le superviseur recrée le conteneur : réappliquer ensuite le patch
de `ma-patch/` (`smartfades.sh apply --restart`).
