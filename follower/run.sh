#!/usr/bin/with-contenv bashio
# Options de l'add-on → variables lues par follower.py
export MA_URL="$(bashio::config 'ma_url')"
export MA_TOKEN="$(bashio::config 'token')"
export ROUTE_TABLE="$(bashio::config 'table')"
export QUEUES="$(bashio::config 'queues' | paste -sd, -)"
bashio::log.info "sco-mix follower → ${MA_URL}, table ${ROUTE_TABLE}"
exec python3 -u /follower.py
