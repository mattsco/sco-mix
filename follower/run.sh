#!/usr/bin/with-contenv bashio
# Options de l'add-on → variables lues par follower.py
export MA_URL="$(bashio::config 'ma_url')"
export MA_TOKEN="$(bashio::config 'token')"
export ROUTE_TABLE="$(bashio::config 'table')"
export MANAGE_CROSSFADE="$(bashio::config 'manage_crossfade')"
export MIN_SHARE="$(bashio::config 'min_share')"
export PANEL_PORT=8642   # = ingress_port de config.yaml
export PANEL_PLAYER="$(bashio::config 'panel_player')"
export QUEUES="$(bashio::config 'queues' | paste -sd, -)"
# bouton « autre style » : identifiants du broker donnés par Home Assistant (service mqtt), jamais écrits
if bashio::config.has_value 'button_topic' && bashio::services.available mqtt; then
  export MQTT_TOPIC="$(bashio::config 'button_topic')"
  export MQTT_PAYLOAD="$(bashio::config 'button_payload')"
  export MQTT_HOST="$(bashio::services mqtt 'host')"
  export MQTT_PORT="$(bashio::services mqtt 'port')"
  export MQTT_USER="$(bashio::services mqtt 'username')"
  export MQTT_PASSWORD="$(bashio::services mqtt 'password')"
fi
bashio::log.info "sco-mix follower → ${MA_URL}, table ${ROUTE_TABLE}"
exec python3 -u /follower.py
