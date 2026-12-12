#!/usr/bin/env bash
# Patch local « long blend » du Smart Fade de Music Assistant (add-on Home Assistant).
#
#   ma-patch/smartfades.sh status
#   ma-patch/smartfades.sh apply  [--restart]
#   ma-patch/smartfades.sh revert [--restart]
#
# Le patch vit dans le conteneur de l'add-on : une mise à jour de Music Assistant, un
# redémarrage de l'add-on par le Supervisor ou un redémarrage de la machine le font
# disparaître (« status » le dit). Il suffit alors de relancer « apply ».
#
# Il faut un accès SSH à une machine où « docker » répond, typiquement l'add-on
# « Advanced SSH & Web Terminal » avec le mode protection désactivé :
#   MA_DOCKER_SSH="root@homeassistant.local"            (obligatoire)
#   MA_DOCKER_SSH_OPTS="-p 22"                          (facultatif)
#   MA_CONTAINER="app_d5369777_music_assistant"         (facultatif)
#
# Sans --restart, rien ne redémarre : les fichiers sont en place mais Music Assistant
# garde l'ancien code en mémoire jusqu'au prochain « docker restart ». De la musique
# peut être en cours : redémarrer seulement quand c'est le bon moment.
set -euo pipefail
# tar de macOS : pas de fichiers AppleDouble (._*) dans le conteneur
export COPYFILE_DISABLE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH_VERSION="2.10.15"
PATCH="$HERE/ma-${PATCH_VERSION}-long-blend.patch"
MARKER="controllers/streams/smart_fades/.scomix-long-blend"
CONTAINER="${MA_CONTAINER:-app_d5369777_music_assistant}"
BACKUP_ROOT="$HERE/../out/ma-patch-backup"

: "${MA_DOCKER_SSH:?définir MA_DOCKER_SSH, par ex. root@homeassistant.local}"
# shellcheck disable=SC2206
SSH_OPTS=(${MA_DOCKER_SSH_OPTS:-})

# ssh recolle les arguments pour le shell distant : chacun est donc protégé ici
remote() { ssh ${SSH_OPTS[@]+"${SSH_OPTS[@]}"} "$MA_DOCKER_SSH" "$(printf '%q ' "$@")"; }
in_ma() { remote docker exec -i "$CONTAINER" "$@"; }

# fichiers du paquet touchés par le patch (les tests ne partent pas sur la machine)
patched_files() {
  sed -n 's#^+++ b/music_assistant/##p' "$PATCH"
}

pkg_dir() {
  in_ma python3 -c 'import music_assistant, os; print(os.path.dirname(music_assistant.__file__))'
}

ma_version() {
  in_ma python3 -c 'from importlib.metadata import version; print(version("music-assistant"))' 2>/dev/null \
    || echo "inconnue"
}

# « test » passe par le shell : le venv de MA a un /app/venv/bin/test (lanceur unittest)
is_applied() { in_ma sh -c '[ -f "$0" ]' "$1/$MARKER"; }

restart_ma() {
  echo "Redémarrage du conteneur $CONTAINER…"
  remote docker restart "$CONTAINER" >/dev/null
  echo "Redémarré : le changement vaut à partir de la prochaine transition."
}

cmd_status() {
  local pkg ver
  pkg="$(pkg_dir)"
  ver="$(ma_version)"
  echo "Music Assistant $ver ($pkg)"
  if is_applied "$pkg"; then
    echo "Patch long blend : présent ($(in_ma cat "$pkg/$MARKER"))"
  else
    echo "Patch long blend : absent"
  fi
  echo "Conteneur démarré le : $(remote docker inspect -f '{{.State.StartedAt}}' "$CONTAINER")"
}

cmd_apply() {
  local pkg ver work
  pkg="$(pkg_dir)"
  ver="$(ma_version)"
  if is_applied "$pkg"; then
    echo "Déjà appliqué sur Music Assistant $ver."
    return 0
  fi
  work="$(mktemp -d)"
  trap 'rm -rf "$work"' RETURN
  mkdir -p "$work/stock/music_assistant" "$work/new"

  echo "Music Assistant $ver : récupération des fichiers d'origine…"
  patched_files >"$work/files"
  # tar côté conteneur : un seul aller-retour, chemins relatifs au dossier parent du paquet
  in_ma tar -C "$(dirname "$pkg")" -cf - $(sed 's#^#music_assistant/#' "$work/files") \
    | tar -C "$work/stock" -xf -

  cp -R "$work/stock/." "$work/new/"
  if ! patch -s -p1 -d "$work/new" --dry-run <"$PATCH" >/dev/null; then
    echo "Le patch ne s'applique pas sur Music Assistant $ver (écrit pour $PATCH_VERSION)." >&2
    echo "Rien n'a été modifié. Il faut adapter le patch à cette version." >&2
    return 1
  fi
  patch -s -p1 -d "$work/new" <"$PATCH"
  # contrôle de syntaxe avant d'envoyer quoi que ce soit
  for f in $(cat "$work/files"); do
    python3 -c 'import ast, sys; ast.parse(open(sys.argv[1]).read())' "$work/new/music_assistant/$f"
  done

  # copie de secours des originaux, sur cet ordinateur et dans le conteneur
  local backup="$BACKUP_ROOT/$ver"
  mkdir -p "$backup"
  cp -R "$work/stock/." "$backup/"
  in_ma sh -c "mkdir -p /tmp/scomix-orig && tar -C '$(dirname "$pkg")' -cf /tmp/scomix-orig/stock.tar $(sed 's#^#music_assistant/#' "$work/files" | tr '\n' ' ')"

  echo "Envoi des fichiers patchés…"
  tar --no-xattrs -C "$work/new" -cf - $(sed 's#^#music_assistant/#' "$work/files") \
    | in_ma tar --no-same-owner -C "$(dirname "$pkg")" -xf -
  echo "long-blend patch for $PATCH_VERSION, applied $(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    | in_ma sh -c "cat > '$pkg/$MARKER'"
  echo "Patch appliqué (originaux gardés dans $backup et /tmp/scomix-orig du conteneur)."
  if [[ "${1:-}" == "--restart" ]]; then
    restart_ma
  else
    echo "Music Assistant n'a pas redémarré : relancer avec --restart, ou « docker restart $CONTAINER »."
  fi
}

cmd_revert() {
  local pkg ver
  pkg="$(pkg_dir)"
  ver="$(ma_version)"
  if ! is_applied "$pkg"; then
    echo "Patch absent : rien à défaire."
    return 0
  fi
  if in_ma sh -c '[ -f /tmp/scomix-orig/stock.tar ]'; then
    in_ma tar -C "$(dirname "$pkg")" -xf /tmp/scomix-orig/stock.tar
  elif [[ -d "$BACKUP_ROOT/$ver/music_assistant" ]]; then
    tar --no-xattrs -C "$BACKUP_ROOT/$ver" -cf - music_assistant \
      | in_ma tar --no-same-owner -C "$(dirname "$pkg")" -xf -
  else
    echo "Pas de copie des originaux : « docker restart » ne suffit pas, redémarrer l'add-on" >&2
    echo "depuis Home Assistant recrée le conteneur d'origine." >&2
    return 1
  fi
  in_ma rm -f "$pkg/$MARKER"
  echo "Fichiers d'origine remis."
  if [[ "${1:-}" == "--restart" ]]; then
    restart_ma
  else
    echo "Music Assistant n'a pas redémarré : relancer avec --restart, ou « docker restart $CONTAINER »."
  fi
}

case "${1:-status}" in
  status) cmd_status ;;
  apply) cmd_apply "${2:-}" ;;
  revert) cmd_revert "${2:-}" ;;
  *) echo "usage: $0 status | apply [--restart] | revert [--restart]" >&2; exit 2 ;;
esac
