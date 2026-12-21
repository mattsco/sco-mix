// Routes sur la carte t-SNE (out/roads.js, calculé par routes.py) : des cycles fermés depuis
// sco-mix 0.4 (un grand cycle par soirée), un réseau de routes avant.
// Clic sur un point : lecture, puis la suite de sa route. Aux intersections d'un réseau, la liste
// propose de bifurquer sur l'autre route.
(() => {
const box = document.getElementById('route');
const style = document.createElement('style');
style.textContent = `
#route .card { background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; margin-bottom: 12px; font-size: 13px; }
#route .row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-top: 8px; }
#route .hint { color: var(--text-secondary); font-size: 12px; margin-top: 4px; }
#route .sum { font-weight: 600; }
#route select { flex: 1; min-width: 0; font: inherit; font-size: 12.5px; padding: 3px 6px; border-radius: 7px; border: 1px solid var(--border); background: var(--surface-0); color: var(--text-primary); }
#route button.act { border: 1px solid var(--border); background: var(--surface-0); color: var(--text-primary); border-radius: 7px; padding: 4px 10px; font: inherit; font-size: 12.5px; cursor: pointer; }
#route ol { margin: 8px 0 0; padding-left: 26px; font-size: 12.5px; max-height: 380px; overflow: auto; }
#route li { cursor: pointer; padding: 1px 0; }
#route li.cur { font-weight: 600; }
#route li .tr { color: var(--text-secondary); font-size: 11.5px; }
#route li .x { display: block; color: var(--text-secondary); font-size: 11.5px; font-weight: 400; }
#route li .x a { color: var(--text-primary); text-decoration: underline; cursor: pointer; }
.road { fill: none; stroke: var(--text-secondary); stroke-width: 1.2; stroke-linejoin: round; opacity: .45; pointer-events: none; }
.road.sel { stroke: var(--s8); stroke-width: 2.5; opacity: 1; }
.junction { fill: var(--surface-1); stroke: var(--text-secondary); stroke-width: 1.5; pointer-events: none; }
.junction.sel { stroke: var(--text-primary); stroke-width: 2; }
circle.pt.offroute { opacity: .3; }
`;
document.head.appendChild(style);

if (!window.ROADS) {
  box.innerHTML = '<div class="card hint">Routes indisponibles : lance <code>uv run python routes.py</code>.</div>';
  return;
}
const byFile = new Map(P.map((p, i) => [p.f.split('/').pop(), i]));
const R = window.ROADS.roads.map(r => {
  const ids = r.files.map(f => byFile.get(f)).filter(i => i !== undefined);
  if (r.cycle && ids.length > 1 && ids[0] === ids[ids.length - 1]) ids.pop();   // le cycle se referme sur son départ
  return { name: r.name, ids, cycle: !!r.cycle };
});
const cycles = R.length > 0 && R.every(r => r.cycle);
const mismatch = window.ROADS.features !== D.features;
const onRoads = P.map(() => []);                 // morceau → routes qui y passent
R.forEach((r, k) => r.ids.forEach(i => { if (!onRoads[i].includes(k)) onRoads[i].push(k); }));
// des cycles passent tous par tous les morceaux : pas d'intersection à marquer
const junctions = cycles ? [] : P.map((p, i) => i).filter(i => onRoads[i].length > 1);
const cam = P.map(p => { const m = /\((\d+)([AB])\)/.exec(p.key); return m ? m[1] + m[2] : ''; });

let sel = null, cur = -1, excerpt = false, startT = 0;

// ---------- calque SVG (sous les points) ----------
const layer = document.createElementNS(NS, 'g');
svg.insertBefore(layer, svg.firstChild);
const lines = R.map(() => { const l = document.createElementNS(NS, 'polyline'); l.classList.add('road'); layer.appendChild(l); return l; });
const jdots = junctions.map(() => { const c = document.createElementNS(NS, 'circle'); c.setAttribute('r', 4); c.classList.add('junction'); layer.appendChild(c); return c; });

window.onDraw = () => {
  const show = proj === 't';   // les routes sont tracées sur la carte t-SNE
  const xy = i => sx(P[i].tx) + ',' + sy(P[i].ty);
  R.forEach((r, k) => {
    lines[k].setAttribute('points', show ? r.ids.concat(r.cycle ? r.ids.slice(0, 1) : []).map(xy).join(' ') : '');
    lines[k].classList.toggle('sel', k === sel);
  });
  if (sel !== null && show) layer.appendChild(lines[sel]);   // la route choisie par-dessus les autres
  junctions.forEach((i, k) => {
    jdots[k].style.display = show ? '' : 'none';
    jdots[k].setAttribute('cx', sx(P[i].tx)); jdots[k].setAttribute('cy', sy(P[i].ty));
    jdots[k].classList.toggle('sel', sel !== null && onRoads[i].includes(sel));
  });
  const inSel = sel === null ? null : new Set(R[sel].ids);
  dots.forEach((d, i) => d.classList.toggle('offroute', show && inSel !== null && !inSel.has(i)));
};

// ---------- lecture le long d'une route ----------
function playAt(k) {
  if (sel !== null && R[sel].cycle) k = (k + R[sel].ids.length) % R[sel].ids.length;   // un cycle n'a pas de fin
  if (sel === null || k < 0 || k >= R[sel].ids.length) { cur = -1; renderList(); return; }
  cur = k; play(R[sel].ids[k]);
  audio.addEventListener('loadedmetadata', () => {
    startT = excerpt ? audio.duration * 0.35 : 0; audio.currentTime = startT;
  }, { once: true });
  renderList();
}
audio.addEventListener('timeupdate', () => { if (cur >= 0 && excerpt && audio.currentTime > startT + 45) playAt(cur + 1); });
audio.addEventListener('ended', () => { if (cur >= 0) playAt(cur + 1); });

function selectRoad(k, at) {
  sel = k; cur = -1; render(); draw(false);
  if (at !== undefined) playAt(at);
}
// clic sur un point : on garde la route en cours si elle y passe, sinon la plus longue qui y passe
window.onDotClick = i => {
  const roads = onRoads[i]; if (!roads.length) return false;
  const k = roads.includes(sel) ? sel : roads.reduce((a, b) => R[b].ids.length > R[a].ids.length ? b : a);
  selectRoad(k, R[k].ids.indexOf(i));
  return true;
};

function m3u() {
  const r = R[sel], out = ['#EXTM3U', `#PLAYLIST:${r.name}`];
  r.ids.forEach(i => out.push(`#EXTINF:-1,${P[i].a} - ${P[i].t}`, P[i].f));
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([out.join('\n') + '\n'], { type: 'audio/x-mpegurl' }));
  a.download = r.name.split(' · ')[0] + '.m3u'; a.click();
}

// ---------- panneau ----------
function render() {
  box.innerHTML = `<div class="card">
    <div class="sum">${cycles ? `${R.length} cycle${R.length > 1 ? 's' : ''} par tous les morceaux` : `${R.length} routes · ${junctions.length} intersections`}</div>
    <div class="hint">${cycles ? 'Clique un point : la lecture suit le cycle choisi.' : 'Clique un point : la lecture suit sa route. Aux intersections, la liste propose de changer de route.'}${proj !== 't' ? ' Les routes sont tracées sur la vue t-SNE.' : ''}</div>
    ${mismatch ? `<div class="hint"><b>Attention :</b> routes calculées sur « ${esc(window.ROADS.features)} », carte sur « ${esc(D.features)} ». Relance <code>routes.py</code>.</div>` : ''}
    <div class="row"><select id="rsel"><option value="">Choisir une route…</option>${R.map((r, k) =>
      `<option value="${k}" ${k === sel ? 'selected' : ''}>${esc(r.name)} (${r.ids.length})</option>`).join('')}</select></div>
    <div id="rlist"></div></div>`;
  box.querySelector('#rsel').onchange = e => selectRoad(e.target.value === '' ? null : +e.target.value);
  renderList();
}
function renderList() {
  const el = box.querySelector('#rlist'); if (!el) return;
  if (sel === null) { el.innerHTML = ''; return; }
  const ids = R[sel].ids;
  el.innerHTML = `<div class="row"><button class="act" id="rplay">${cur >= 0 ? 'Arrêter' : 'Lire depuis le début'}</button>
      <label><input type="checkbox" id="rexc" ${excerpt ? 'checked' : ''}> extraits de 45 s</label>
      <button class="act" id="rm3u">Exporter M3U</button></div>`;
  const ol = document.createElement('ol');
  ids.forEach((v, k) => {
    const li = document.createElement('li'); if (k === cur) li.classList.add('cur');
    const db = k ? P[v].bpm - P[ids[k - 1]].bpm : 0;
    li.innerHTML = `${esc(P[v].a)} — ${esc(P[v].t)} <span class="tr">${P[v].bpm} · ${cam[v]}${k ? ` · ${db >= 0 ? '+' : ''}${db.toFixed(1)}` : ''}</span>`;
    const others = cycles ? [] : onRoads[v].filter(r => r !== sel);
    if (others.length) {
      const x = document.createElement('span'); x.className = 'x'; x.textContent = 'croisement : ';
      others.forEach((r, n) => {
        const a = document.createElement('a'); a.textContent = R[r].name.split(' · ').slice(0, 2).join(' · ');
        a.onclick = e => { e.stopPropagation(); selectRoad(r, R[r].ids.indexOf(v)); };
        if (n) x.append(', '); x.appendChild(a);
      });
      li.appendChild(x);
    }
    li.onclick = () => playAt(k); ol.appendChild(li);
  });
  el.appendChild(ol);
  el.querySelector('#rplay').onclick = () => { if (cur >= 0) { cur = -1; audio.pause(); renderList(); } else playAt(0); };
  el.querySelector('#rexc').onchange = e => excerpt = e.target.checked;
  el.querySelector('#rm3u').onclick = m3u;
  const li = ol.querySelector('li.cur'); if (li) li.scrollIntoView({ block: 'nearest' });
}
document.querySelectorAll('#proj button').forEach(b => b.addEventListener('click', () => setTimeout(render, 0)));
render();
draw(false);
})();
