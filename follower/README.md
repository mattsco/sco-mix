# sco-mix follower (add-on Home Assistant)

Écoute Music Assistant. Quand un lecteur joue un morceau de la table de routes **et que son Smart Fade
est actif**, place en « suivant » un voisin de ce morceau sur le réseau de routes : le Smart Fade mixe
alors deux morceaux voisins sur la carte. Aux croisements, la branche est tirée au sort.

Installation (add-on local) :

1. `sco-mix push --addon` copie ce dossier dans `/addons/sco_mix_follower` (ou `/local_apps/…` selon la version) et la table de routes dans
   `/share/sco-mix/route_table.json`.
2. Paramètres → Modules complémentaires → Boutique → ⋮ → Vérifier les mises à jour ; « sco-mix
   follower » apparaît dans « Modules complémentaires locaux ».
3. Installer, renseigner `token` (jeton longue durée de Music Assistant), démarrer.

Options : `ma_url` (défaut `ws://localhost:8095/ws`, l'add-on est sur le réseau de l'hôte comme Music
Assistant), `queues` (noms de lecteurs ou queue_id ; vide = tous), `table`.

La table est relue dès qu'elle change : un nouveau `sco-mix routes && sco-mix push` suffit.
