# sco-mix follower (add-on Home Assistant)

Écoute Music Assistant. Quand un lecteur joue un morceau de la table de routes **et que son Smart Fade
est actif**, place en « suivant » un voisin de ce morceau sur le réseau de routes : le Smart Fade mixe
alors deux morceaux voisins sur la carte. Aux croisements, la branche est tirée au sort.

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
