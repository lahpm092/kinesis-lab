'use strict';
const $ = s => document.querySelector(s);
const el = (t, c, x) => { const n = document.createElement(t); if (c) n.className = c; if (x != null) n.textContent = x; return n; };
const api = async (p, body) => {
  const r = await fetch(p, body ? { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) } : {});
  return r.json();
};
const fmt = (v, d = 2) => v == null ? '—' : (typeof v === 'number' ? v.toFixed(d) : v);
const eur = v => v == null ? '—' : '€' + Math.round(v).toLocaleString('en-US');
const mins = s => s == null ? '—' : (s / 60).toFixed(0) + 'm';

let STATE = { matches: [], players: [], jobs: [] };
let VIEW = 'matches';
let SELECTED = null;

/* ------------------------------------------------------------------ chrome */
$('#nav').addEventListener('click', e => {
  const b = e.target.closest('button'); if (!b) return;
  VIEW = b.dataset.view;
  document.querySelectorAll('#nav button').forEach(x => x.classList.toggle('on', x === b));
  document.querySelectorAll('.view').forEach(v => v.classList.toggle('hidden', v.id !== 'view-' + VIEW));
  render();
});

function status(s) {
  const g = s.gpu || {};
  const bits = [];
  bits.push(g.worker ? '<span class="up">gpu worker up</span>' : '<span class="down">gpu worker down</span>');
  if (g.memory && g.memory.commit_free_gb != null) bits.push(`commit ${g.memory.commit_free_gb} GB free`);
  if (g.memory && g.memory.vram_free_gb != null) bits.push(`vram ${g.memory.vram_free_gb} GB`);
  bits.push(`${s.matches.length} matches`, `${s.players.length} profiles`);
  if (s.offline) bits.push('<span class="warn">offline</span>');
  $('#status').innerHTML = bits.join(' · ');
}

/* ----------------------------------------------------------------- matches */
function renderMatches() {
  const root = $('#matches'); root.innerHTML = '';
  if (!STATE.matches.length) {
    root.append(Object.assign(el('p', 'note'),
      { textContent: 'No matches yet. Give it a file or a folder — full broadcasts, hours long, are the expected input.' }));
    return;
  }
  const t = el('table');
  t.innerHTML = `<thead><tr><th></th><th>match</th><th class="num">length</th><th>format</th>
    <th>stages</th><th class="num">kept</th><th class="num">tracks</th><th class="num">people</th><th></th></tr></thead>`;
  const tb = el('tbody');
  for (const m of STATE.matches) {
    const tr = el('tr');
    const done = m.stages || {};
    const stageBoxes = STATE.stages.map(s => `<i class="${done[s.name] ? 'done' : ''}" title="${s.name}: ${s.what}"></i>`).join('');
    tr.innerHTML = `<td>${m.poster ? `<img src="/media/${m.poster}" style="width:56px;border-radius:3px">` : ''}</td>
      <td>${m.name || m.id}<div class="hint">${m.id}</div></td>
      <td class="num">${mins(m.duration_s)}</td>
      <td>${m.width}×${m.height} @${Math.round(m.fps)}</td>
      <td><span class="stages">${stageBoxes}</span></td>
      <td class="num" data-k="kept">…</td><td class="num" data-k="tracks">…</td><td class="num" data-k="people">…</td>
      <td><button class="sm" data-run="${m.id}">run</button>
          <button class="sm ghost" data-open="${m.id}">detail</button></td>`;
    tb.append(tr);
    fillMatch(m.id, tr);
  }
  t.append(tb); root.append(t);
  root.querySelectorAll('[data-run]').forEach(b => b.onclick = async () => {
    b.disabled = true; await api('/api/run', { match: b.dataset.run }); poll();
  });
  root.querySelectorAll('[data-open]').forEach(b => b.onclick = () => openMatch(b.dataset.open));
}

async function fillMatch(mid, tr) {
  const d = await api('/api/match/' + mid);
  const s = d.stages || {};
  const set = (k, v) => { const c = tr.querySelector(`[data-k="${k}"]`); if (c) c.textContent = v; };
  set('kept', s.relevance ? `${(s.relevance.kept_fraction * 100).toFixed(0)}%` : '—');
  set('tracks', s.segment ? s.segment.n_tracks : '—');
  set('people', s.metrics ? s.metrics.n_people : '—');
}

async function openMatch(mid) {
  const d = await api('/api/match/' + mid);
  const p = $('#browser'); p.classList.remove('hidden'); p.innerHTML = '';
  const s = d.stages || {};
  p.append(el('h3', null, 'match ' + mid));
  if (s.relevance) {
    const r = s.relevance;
    const counts = Object.entries(r.label_counts).filter(([, n]) => n)
      .map(([k, n]) => `${k} ${n}`).join(' · ');
    p.append(Object.assign(el('p', 'note'), {
      textContent: `relevance: kept ${(r.kept_s / 60).toFixed(1)} of ${(r.scanned_s / 60).toFixed(1)} min `
        + `(${(r.kept_fraction * 100).toFixed(0)}%) in ${r.segments.length} segments. `
        + `${r.vlm_windows} windows reached the model, ${r.prefiltered_windows} were dropped by the prefilter. ${counts}`
    }));
  }
  if (s.calibrate) {
    const c = s.calibrate;
    p.append(Object.assign(el('p', 'note'), {
      innerHTML: `calibration: <span class="tag ${c.provenance}">${c.provenance}</span> ${c.method}. `
        + (c.holdout_error_m != null ? `${c.holdout_error_m} m held out. ` : '')
        + (c.rel_error != null ? `${(c.rel_error * 100).toFixed(1)}% relative scale error. ` : '')
        + (c.note || '')
    }));
  }
  if (s.segment) p.append(Object.assign(el('p', 'note'), {
    textContent: `segmentation: ${s.segment.tier} tier, ${s.segment.n_tracks} player tracks, `
      + `${s.segment.n_ball_tracks} ball tracks, ${s.segment.rate_x_realtime}× realtime, masks: ${s.segment.has_mask}`
  }));
  if (s.pose) p.append(Object.assign(el('p', 'note'), {
    textContent: `pose: ${s.pose.n_poses} skeletons over ${s.pose.n_windows} effort windows (${s.pose.backend})`
  }));
  if (s.identify) p.append(Object.assign(el('p', 'note'), {
    textContent: `identity: ${s.identify.people.length} people, `
      + `${s.identify.people.filter(x => x.name).length} named, squad number read on `
      + `${(s.identify.number_read_rate * 100).toFixed(0)}% of tracks`
  }));
  const close = el('button', 'sm ghost', 'close'); close.onclick = () => p.classList.add('hidden');
  p.append(close);
}

function renderJobs() {
  const root = $('#jobs'); root.innerHTML = '';
  const live = STATE.jobs.filter(j => j.state === 'running' || Date.now() / 1000 - (j.finished || 0) < 300);
  if (!live.length) return;
  root.append(el('h2', null, 'jobs'));
  for (const j of live) {
    const box = el('div', 'panel');
    const head = el('div');
    head.innerHTML = `<b>${j.label}</b> <span class="hint">${j.state}</span>`;
    box.append(head);
    const row = el('div', 'bar');
    for (const s of j.steps) {
      const tag = el('span', 'hint', s.name + (s.state === 'done' ? ' ✓' : s.state === 'running' ? ' …' : s.state === 'failed' ? ' ✕' : ''));
      if (s.state === 'failed') tag.classList.add('err');
      if (s.state === 'done') tag.classList.add('ok');
      row.append(tag);
    }
    box.append(row);
    if (j.progress && j.progress.total) {
      const b = el('div', 'bararea'); const i = el('i');
      i.style.width = (100 * j.progress.done / j.progress.total) + '%';
      b.append(i); box.append(b);
      box.append(el('div', 'hint', `${j.progress.stage} ${j.progress.done}/${j.progress.total}`));
    }
    if (j.error) box.append(Object.assign(el('div', 'log err'), { textContent: j.error }));
    if (j.log.length) box.append(Object.assign(el('div', 'log'), { textContent: j.log.slice(-8).join('\n') }));
    root.append(box);
  }
}

$('#add').onclick = async () => {
  const p = $('#path').value.trim(); if (!p) return;
  const r = await api('/api/add', { paths: [p] });
  if (r.error) alert(r.error); else $('#path').value = '';
  poll();
};
$('#runall').onclick = async () => { for (const m of STATE.matches) await api('/api/run', { match: m.id }); poll(); };
$('#browse').onclick = () => browse($('#path').value.trim() || STATE.video_dir);

async function browse(path) {
  const d = await api('/api/browse?path=' + encodeURIComponent(path));
  const p = $('#browser'); p.classList.remove('hidden'); p.innerHTML = '';
  p.append(el('div', 'hint', d.path));
  const up = el('button', 'sm ghost', '../'); up.onclick = () => browse(d.parent); p.append(up);
  for (const e of d.entries) {
    const b = el('button', 'sm', (e.dir ? '📁 ' : '') + e.name + (e.size_mb ? `  ${e.size_mb} MB` : ''));
    b.style.margin = '2px';
    b.onclick = () => e.dir ? browse(e.path) : ($('#path').value = e.path, p.classList.add('hidden'));
    p.append(b);
  }
}

/* ----------------------------------------------------------------- players */
function renderPlayers() {
  const q = ($('#pfilter').value || '').toLowerCase();
  const list = STATE.players.filter(p => !q || (p.display || '').toLowerCase().includes(q));
  $('#pcount').textContent = `${list.length} of ${STATE.players.length}`;
  const root = $('#players'); root.innerHTML = '';
  for (const p of list) {
    const c = el('div', 'card' + (SELECTED === p.id ? ' on' : ''));
    c.innerHTML = (p.photo ? `<img src="/media/${p.photo}" alt="">` : `<div class="noimg">?</div>`) +
      `<div><div class="who">${p.display}</div>
       <div class="meta">${p.position || (p.team ? 'team ' + p.team : '—')}${p.age ? ' · ' + p.age + 'y' : ''}</div>
       <div class="meta">${p.minutes.toFixed(0)} min · ${p.confidence}</div>
       <div class="meta">${p.v_max ? (p.v_max * 3.6).toFixed(1) + ' km/h' : 'no v_max'}</div></div>`;
    c.onclick = () => { SELECTED = p.id; renderPlayers(); showPlayer(p.id); };
    root.append(c);
  }
  if (!list.length) root.append(Object.assign(el('p', 'note'),
    { textContent: 'No profiles yet. Run a match through metrics, then profiles.' }));
}

async function showPlayer(pid) {
  const p = await api('/api/player/' + pid);
  const root = $('#player-detail'); root.innerHTML = '';
  if (p.error) return;
  root.append(el('h3', null, p.display));
  const head = el('p', 'note');
  head.innerHTML = [
    p.position, p.age ? p.age + ' years' : null, p.height_cm ? p.height_cm + ' cm' : null,
    p.mass_kg ? p.mass_kg + ' kg' : null,
    `${p.observed_minutes.toFixed(1)} observed minutes across ${p.matches.length} match(es)`,
    `confidence ${p.confidence.level}: ${p.confidence.why}`
  ].filter(Boolean).join(' · ');
  root.append(head);
  if (p.note) root.append(Object.assign(el('p', 'note warn'), { textContent: p.note }));

  const groups = {};
  for (const [k, m] of Object.entries(p.metrics)) {
    const meta = CATALOGUE[k]; if (!meta) continue;
    (groups[meta.group] = groups[meta.group] || []).push([k, m, meta]);
  }
  const wrap = el('div', 'two');
  for (const [g, rows] of Object.entries(groups)) {
    const box = el('div');
    box.append(el('h2', null, GROUPS[g] || g));
    const t = el('table');
    t.innerHTML = '<thead><tr><th>metric</th><th class="num">value</th><th>unit</th><th></th><th></th></tr></thead>';
    const tb = el('tbody');
    for (const [k, m, meta] of rows) {
      const tr = el('tr');
      const band = p.bands[k];
      tr.innerHTML = `<td title="${meta.formula || ''}">${meta.label}</td>
        <td class="num">${m.v == null ? '<span class="hint">—</span>' : fmt(m.v, Math.abs(m.v) < 10 ? 2 : 0)}</td>
        <td class="hint">${m.u}</td>
        <td><span class="tag ${m.p}">${m.p}</span></td>
        <td class="band ${band || ''}">${band || ''}</td>`;
      if (m.v == null && m.n) tr.title = m.n;
      tb.append(tr);
    }
    t.append(tb); box.append(t); wrap.append(box);
  }
  root.append(wrap);

  const missing = Object.entries(p.metrics).filter(([, m]) => m.v == null && m.n);
  if (missing.length) {
    root.append(el('h2', null, 'withheld, and why'));
    const ul = el('ul', 'notes');
    for (const [k, m] of missing.slice(0, 12)) {
      ul.append(el('li', null, `${(CATALOGUE[k] || {}).label || k}: ${m.n}`));
    }
    root.append(ul);
  }
}
$('#pfilter').oninput = renderPlayers;

/* ---------------------------------------------------------------- training */
function fillPlayerSelect() {
  const s = $('#tplayer'); const cur = s.value;
  s.innerHTML = '';
  for (const p of STATE.players) {
    const o = el('option', null, `${p.display}  (${p.minutes.toFixed(0)}m, ${p.confidence})`);
    o.value = p.id; s.append(o);
  }
  if (cur) s.value = cur;
}

$('#tgen').onclick = async () => {
  const pid = $('#tplayer').value; if (!pid) return;
  const plan = await api(`/api/training/${pid}?weeks=${$('#tweeks').value}`);
  renderPlan(plan);
};

function renderPlan(plan) {
  const root = $('#training'); root.innerHTML = '';
  if (plan.error) { root.append(el('p', 'note err', plan.error)); return; }
  root.append(el('h3', null, plan.display + ' — ' + plan.horizon_weeks + ' week block'));

  root.append(el('h2', null, 'where this player sits'));
  const qt = el('table');
  qt.innerHTML = '<thead><tr><th>quality</th><th class="num">score</th><th>profile</th><th>drivers</th></tr></thead>';
  const qb = el('tbody');
  for (const [qid, q] of Object.entries(plan.qualities)) {
    const tr = el('tr');
    const bar = q.score == null ? '<span class="hint">not measurable</span>'
      : `<div class="bararea"><i style="width:${q.score}%;background:${q.score < 35 ? 'var(--bad)' : q.score < 65 ? 'var(--warn)' : 'var(--acc)'}"></i></div>`;
    const drivers = q.drivers.map(d => `${d.label} ${fmt(d.value, 2)}${d.unit}`).join(', ')
      || `<span class="hint">${(q.missing[0] || {}).why || ''}</span>`;
    tr.innerHTML = `<td>${q.label}</td><td class="num">${q.score == null ? '—' : q.score}</td>
      <td>${bar}</td><td class="hint">${drivers}</td>`;
    qb.append(tr);
  }
  qt.append(qb); root.append(qt);

  root.append(el('h2', null, 'the week'));
  for (const d of plan.week) {
    if (!d.items.length) continue;
    const box = el('div', 'day');
    box.append(Object.assign(el('div'), { innerHTML: `<b>${d.day}</b> <span class="hint">${d.focus}</span>` }));
    for (const it of d.items) box.append(el('div', null, `${it.name} — ${it.dose}`));
    root.append(box);
  }

  root.append(el('h2', null, 'protocols'));
  const pt = el('table');
  pt.innerHTML = '<thead><tr><th>protocol</th><th>why</th><th>equipment</th><th>confirmed by</th></tr></thead>';
  const pb = el('tbody');
  for (const pr of plan.protocols.concat(plan.blocked)) {
    const tr = el('tr', pr.blocked_by.length ? 'blocked' : '');
    const eq = pr.equipment.map(e => `${e.owned ? '✓' : '✕'} ${e.name}`).join('<br>');
    tr.innerHTML = `<td>${pr.name}<div class="hint">${pr.quality_label} · ${pr.weekly}×/week · ${pr.citation}</div>
        <div class="hint">${pr.dose}</div></td>
      <td class="hint">${pr.why}</td>
      <td class="hint">${eq}${pr.blocked_by.length ? '<div class="warn">blocked</div>' : ''}</td>
      <td class="hint">${pr.confirm_with.join(', ')}</td>`;
    pb.append(tr);
  }
  pt.append(pb); root.append(pt);

  if (plan.targets.length) {
    root.append(el('h2', null, 'targets for the block'));
    const tt = el('table');
    tt.innerHTML = '<thead><tr><th>metric</th><th class="num">now</th><th class="num">target</th><th>unit</th><th class="num">change</th></tr></thead>';
    const tbb = el('tbody');
    for (const t of plan.targets) {
      tbb.insertAdjacentHTML('beforeend',
        `<tr><td>${t.label}</td><td class="num">${fmt(t.current_value, 2)}</td>
         <td class="num">${fmt(t.target_value, 2)}</td><td class="hint">${t.unit}</td>
         <td class="num">${t.change_pct == null ? '—' : t.change_pct + '%'}</td></tr>`);
    }
    tt.append(tbb); root.append(tt);
  }

  const u = plan.uplift || {};
  root.append(el('h2', null, 'cost and modelled return'));
  const c = plan.cost;
  root.append(Object.assign(el('p', 'note'), {
    innerHTML: `lab cost of the equipment this plan uses: <b>$${c.annualised_usd.toLocaleString()}</b>/yr annualised, `
      + `${eur(c.annual_per_player_eur)}/yr per player across a squad of ${c.squad_size}. `
      + (c.unlock_capex_usd ? `Unblocking the rest would cost <b>$${c.unlock_capex_usd.toLocaleString()}</b> of capital. ` : '')
      + c.note
  }));
  if (u.uplift_eur != null) {
    root.append(Object.assign(el('p', 'note'), {
      innerHTML: `<span class="tag modelled">modelled</span> value ${eur(u.value_before_eur)} → ${eur(u.value_after_eur)}, `
        + `uplift <b>${eur(u.uplift_eur)}</b>, programme ${eur(u.program_cost_eur)}, ROI ${u.roi ?? '—'}. `
        + `Physical index ${u.index_before} → ${u.index_after}. ${u.caveat}`
    }));
  }
  root.append(el('h2', null, 'read this first'));
  const ul = el('ul', 'notes');
  for (const c2 of plan.caveat) ul.append(el('li', null, c2));
  root.append(ul);
}

/* ----------------------------------------------------------------- finance */
async function renderFinance() {
  const d = await api('/api/finance');
  const root = $('#finance'); root.innerHTML = '';
  root.append(Object.assign(el('p', 'note'), {
    innerHTML: `<span class="tag modelled">modelled</span> book <b>${eur(d.book_eur)}</b> over `
      + `${d.n_priced} priced of ${d.n_players} profiles. Every term below is an assumption; `
      + `the footage contributes the physical index and the risk terms only.`
  }));
  const t = el('table');
  t.innerHTML = `<thead><tr><th>player</th><th class="num">value</th><th class="num">index</th>
    <th class="num">risk</th><th class="num">coverage</th><th class="num">dcf</th><th>conf</th></tr></thead>`;
  const tb = el('tbody');
  for (const r of d.players) {
    tb.insertAdjacentHTML('beforeend',
      `<tr><td>${r.display}</td><td class="num">${eur(r.value_eur)}</td>
       <td class="num">${r.index.index}</td><td class="num">${r.risk.risk ?? '—'}</td>
       <td class="num">${(r.coverage * 100).toFixed(0)}%</td>
       <td class="num">${eur(r.dcf_eur)}</td><td class="hint">${r.confidence || '—'}</td></tr>`);
  }
  t.append(tb); root.append(t);
  if (d.unpriced.length) {
    root.append(el('h2', null, 'not priced'));
    const ul = el('ul', 'notes');
    for (const u of d.unpriced) ul.append(el('li', null, `${u.display}: ${u.why}`));
    root.append(ul);
  }
  const lab = d.lab_capex;
  root.append(el('h2', null, 'lab capital, from the HPX equipment menu'));
  root.append(Object.assign(el('p', 'note'), {
    textContent: `${lab.n_items} items: $${lab.capex_usd.toLocaleString()} capital plus `
      + `$${lab.subscription_usd_pa.toLocaleString()}/yr subscription, `
      + `$${lab.annualised_usd.toLocaleString()}/yr annualised. ${lab.import_and_vat_note}.`
  }));
  const lt = el('table');
  lt.innerHTML = '<thead><tr><th>equipment</th><th>priority</th><th class="num">cost usd</th><th>owned</th></tr></thead>';
  const lb = el('tbody');
  for (const it of lab.items) {
    lb.insertAdjacentHTML('beforeend',
      `<tr><td>${it.name}</td><td class="hint">${it.priority}</td>
       <td class="num">${it.cost_usd[0].toLocaleString()}–${it.cost_usd[1].toLocaleString()}${it.subscription ? ' /yr' : ''}</td>
       <td><input type="checkbox" data-own="${it.id}" ${it.owned ? 'checked' : ''}></td></tr>`);
  }
  lt.append(lb); root.append(lt);
  root.querySelectorAll('[data-own]').forEach(cb => cb.onchange = async () => {
    const owned = {}; root.querySelectorAll('[data-own]').forEach(x => owned[x.dataset.own] = x.checked);
    await api('/api/settings', { equipment_owned: owned });
  });
}

/* -------------------------------------------------------------------- boot */
let CATALOGUE = {}, GROUPS = {};

async function poll() {
  const s = await api('/api/state');
  STATE = s; status(s);
  render();
}

function render() {
  if (VIEW === 'matches') { renderMatches(); renderJobs(); }
  if (VIEW === 'players') renderPlayers();
  if (VIEW === 'training') fillPlayerSelect();
  if (VIEW === 'finance') renderFinance();
}

(async () => {
  const cat = await api('/api/catalogue');
  for (const m of cat.metrics) CATALOGUE[m.key] = m;
  GROUPS = cat.groups;
  await poll();
  setInterval(async () => {
    const s = await api('/api/state');
    const busy = s.jobs.some(j => j.state === 'running');
    STATE = s; status(s);
    if (VIEW === 'matches' && (busy || document.querySelector('#jobs').children.length)) {
      renderJobs();
    }
  }, 2500);
})();
