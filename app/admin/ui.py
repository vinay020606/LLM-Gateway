"""Serves the admin dashboard HTML page."""

ADMIN_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>LLM Gateway — Admin</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Courier New',monospace;background:#fff;color:#111;font-size:13px;line-height:1.6}
header{padding:16px 24px;border-bottom:2px solid #111;display:flex;align-items:center;gap:16px}
header h1{font-size:16px;font-weight:bold;text-transform:uppercase;letter-spacing:0.08em}
header span{font-size:11px;color:#555}
.tabs{display:flex;border-bottom:1px solid #ccc;padding:0 24px}
.tab{padding:10px 16px;cursor:pointer;font-size:11px;font-weight:bold;text-transform:uppercase;letter-spacing:0.06em;border-bottom:2px solid transparent;margin-bottom:-1px}
.tab.active{border-bottom-color:#111}
.tab:hover{background:#f5f5f5}
.panel{display:none;padding:24px}
.panel.active{display:block}
.controls{display:flex;gap:12px;margin-bottom:20px;align-items:center}
select,button{border:1px solid #ccc;padding:6px 10px;font-family:inherit;font-size:12px;background:#fff;cursor:pointer}
button{background:#111;color:#fff;border-color:#111;font-weight:bold;text-transform:uppercase;letter-spacing:0.05em}
button:hover{background:#333}
.stat-row{display:grid;grid-template-columns:repeat(5,1fr);gap:1px;background:#ccc;border:1px solid #ccc;margin-bottom:20px}
.stat{background:#fff;padding:14px 16px}
.stat-label{font-size:10px;text-transform:uppercase;letter-spacing:0.08em;color:#555;margin-bottom:4px}
.stat-value{font-size:20px;font-weight:bold}
.stat-sub{font-size:11px;color:#555;margin-top:2px}
table{width:100%;border-collapse:collapse;font-size:12px}
th{background:#111;color:#fff;padding:7px 10px;text-align:left;font-size:10px;text-transform:uppercase;letter-spacing:0.06em}
td{padding:7px 10px;border-bottom:1px solid #eee}
tr:hover td{background:#fafafa}
.badge{display:inline-block;padding:1px 6px;font-size:10px;font-weight:bold;text-transform:uppercase;border:1px solid #111}
.badge-open{background:#111;color:#fff}
.badge-closed{color:#111}
pre{background:#f5f5f5;border:1px solid #ccc;border-left:3px solid #111;padding:12px 14px;font-size:11.5px;overflow-x:auto;white-space:pre-wrap}
.error{color:#c00;font-size:12px;margin-top:8px}
#refresh-time{font-size:11px;color:#555}
</style>
</head>
<body>
<header>
  <h1>LLM Gateway</h1>
  <span>Admin Dashboard</span>
  <span style="margin-left:auto" id="refresh-time"></span>
</header>

<div class="tabs">
  <div class="tab active" onclick="showTab('spend')">Spend</div>
  <div class="tab" onclick="showTab('quality')">Quality</div>
  <div class="tab" onclick="showTab('providers')">Providers</div>
  <div class="tab" onclick="showTab('breakers')">Circuit Breakers</div>
  <div class="tab" onclick="showTab('health')">Health</div>
</div>

<!-- SPEND TAB -->
<div id="tab-spend" class="panel active">
  <div class="controls">
    <select id="period"><option value="1h">Last 1h</option><option value="24h" selected>Last 24h</option><option value="7d">Last 7d</option><option value="30d">Last 30d</option></select>
    <select id="group"><option value="user">By User</option><option value="model">By Model</option><option value="provider">By Provider</option><option value="tier">By Tier</option><option value="tag">By Tag</option></select>
    <button onclick="loadSpend()">Load</button>
  </div>
  <div id="spend-stats" class="stat-row"></div>
  <table><thead><tr><th>Group</th><th>Requests</th><th>Cost (USD)</th><th>Saved (USD)</th><th>Tokens</th><th>Avg Latency</th><th>Cache Hit %</th></tr></thead>
  <tbody id="spend-rows"></tbody></table>
  <div id="spend-error" class="error"></div>
</div>

<!-- QUALITY TAB -->
<div id="tab-quality" class="panel">
  <div class="controls">
    <select id="q-period"><option value="1h">Last 1h</option><option value="24h" selected>Last 24h</option><option value="7d">Last 7d</option></select>
    <button onclick="loadQuality()">Load</button>
  </div>
  <div id="quality-stats" class="stat-row"></div>
  <h3 style="font-size:12px;text-transform:uppercase;letter-spacing:0.08em;margin:16px 0 8px">By Model</h3>
  <table><thead><tr><th>Model</th><th>Evaluations</th><th>Avg Score</th><th>Flagged (score &lt; 6)</th></tr></thead>
  <tbody id="quality-rows"></tbody></table>
  <p style="font-size:11px;color:#555;margin-top:12px">Judge evaluates 2% of small-tier responses using Claude Opus. Score &lt; 6 = potential underrouting (complex prompt sent to small model).</p>
  <div id="quality-error" class="error"></div>
</div>

<!-- PROVIDERS TAB -->
<div id="tab-providers" class="panel">
  <div class="controls"><button onclick="loadProviders()">Refresh</button></div>
  <table><thead><tr><th>Provider</th><th>Model</th><th>Tier</th><th>$/M Input</th><th>Context Window</th></tr></thead>
  <tbody id="provider-rows"></tbody></table>
</div>

<!-- CIRCUIT BREAKERS TAB -->
<div id="tab-breakers" class="panel">
  <div class="controls"><button onclick="loadBreakers()">Refresh</button></div>
  <div id="breaker-content"></div>
</div>

<!-- HEALTH TAB -->
<div id="tab-health" class="panel">
  <div class="controls"><button onclick="loadHealth()">Refresh</button></div>
  <pre id="health-content"></pre>
</div>

<script>
const BASE = '';

const TAB_MAP = {'spend':'spend','quality':'quality','providers':'providers','breakers':'breakers','health':'health'};
function showTab(name) {
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('active', t.textContent.trim().toLowerCase().replace(/\s+/g,'-') === name || t.getAttribute('onclick') === `showTab('${name}')`));
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
}

function ts() {
  document.getElementById('refresh-time').textContent = 'Updated ' + new Date().toLocaleTimeString();
}

async function loadSpend() {
  const period = document.getElementById('period').value;
  const group = document.getElementById('group').value;
  document.getElementById('spend-error').textContent = '';
  try {
    const r = await fetch(`${BASE}/admin/spend?period=${period}&by=${group}`);
    const d = await r.json();
    const s = d.summary;
    document.getElementById('spend-stats').innerHTML = `
      <div class="stat"><div class="stat-label">Total Requests</div><div class="stat-value">${s.total_requests.toLocaleString()}</div></div>
      <div class="stat"><div class="stat-label">Total Cost</div><div class="stat-value">$${s.total_cost_usd.toFixed(4)}</div></div>
      <div class="stat"><div class="stat-label">Total Saved</div><div class="stat-value">$${s.total_saved_usd.toFixed(4)}</div><div class="stat-sub">vs always Opus</div></div>
      <div class="stat"><div class="stat-label">Cache Hit Rate</div><div class="stat-value">${(s.cache_hit_rate*100).toFixed(1)}%</div></div>
      <div class="stat"><div class="stat-label">Avg Latency</div><div class="stat-value">${s.avg_latency_ms.toFixed(0)}ms</div></div>
    `;
    document.getElementById('spend-rows').innerHTML = d.breakdown.map(row => `
      <tr><td>${row.group}</td><td>${row.requests}</td><td>$${row.cost_usd.toFixed(6)}</td>
      <td>$${row.saved_usd.toFixed(6)}</td><td>${row.total_tokens.toLocaleString()}</td>
      <td>${row.avg_latency_ms}ms</td><td>${(row.cache_hit_rate*100).toFixed(1)}%</td></tr>
    `).join('');
    ts();
  } catch(e) { document.getElementById('spend-error').textContent = 'Error: ' + e.message; }
}

async function loadProviders() {
  try {
    const r = await fetch(`${BASE}/admin/providers`);
    const d = await r.json();
    document.getElementById('provider-rows').innerHTML = d.map(p => `
      <tr><td>${p.provider}</td><td>${p.model_id}</td><td>${p.tier}</td>
      <td>$${p.cost_per_m_input}</td><td>${(p.context_window/1000).toFixed(0)}k</td></tr>
    `).join('');
    ts();
  } catch(e) {}
}

async function loadBreakers() {
  try {
    const r = await fetch(`${BASE}/admin/circuit-breakers`);
    const d = await r.json();
    if (!Object.keys(d).length) {
      document.getElementById('breaker-content').innerHTML = '<p style="color:#555;font-size:12px;margin-top:8px">No circuit breaker activity recorded.</p>';
      return;
    }
    document.getElementById('breaker-content').innerHTML = `
      <table><thead><tr><th>Provider</th><th>Status</th><th>Failures</th><th>Resets In</th></tr></thead>
      <tbody>${Object.entries(d).map(([p,v]) => `
        <tr><td>${p}</td>
        <td><span class="badge badge-${v.circuit}">${v.circuit}</span></td>
        <td>${v.failures}</td><td>${v.resets_in_seconds}s</td></tr>
      `).join('')}</tbody></table>`;
    ts();
  } catch(e) {}
}

async function loadHealth() {
  try {
    const r = await fetch(`${BASE}/health`);
    const d = await r.json();
    document.getElementById('health-content').textContent = JSON.stringify(d, null, 2);
    ts();
  } catch(e) {}
}

async function loadQuality() {
  const period = document.getElementById('q-period').value;
  document.getElementById('quality-error').textContent = '';
  try {
    const r = await fetch(`${BASE}/admin/judge/stats?period=${period}`);
    const d = await r.json();
    const s = d.summary;
    const flagPct = s.total_evaluations > 0 ? (s.flagged_count / s.total_evaluations * 100).toFixed(1) : '0.0';
    document.getElementById('quality-stats').innerHTML = `
      <div class="stat"><div class="stat-label">Evaluations</div><div class="stat-value">${s.total_evaluations}</div><div class="stat-sub">2% sample of small-tier</div></div>
      <div class="stat"><div class="stat-label">Avg Score</div><div class="stat-value">${s.avg_score.toFixed(1)}/10</div></div>
      <div class="stat"><div class="stat-label">Min Score</div><div class="stat-value">${s.min_score.toFixed(1)}</div></div>
      <div class="stat"><div class="stat-label">Flagged</div><div class="stat-value" style="color:${s.flagged_count > 0 ? '#c00' : 'inherit'}">${s.flagged_count}</div><div class="stat-sub">${flagPct}% of evals</div></div>
      <div class="stat"><div class="stat-label">Underroute Rate</div><div class="stat-value" style="color:${s.underroute_pct > 10 ? '#c00' : 'inherit'}">${s.underroute_pct.toFixed(1)}%</div><div class="stat-sub">threshold: &gt;10% = recalibrate</div></div>
    `;
    document.getElementById('quality-rows').innerHTML = d.by_model.map(m => `
      <tr>
        <td>${m.model}</td>
        <td>${m.evals}</td>
        <td style="color:${m.avg_score < 6 ? '#c00' : m.avg_score >= 8 ? '#060' : 'inherit'}">${m.avg_score.toFixed(1)}</td>
        <td style="color:${m.flagged > 0 ? '#c00' : 'inherit'}">${m.flagged}</td>
      </tr>
    `).join('');
    ts();
  } catch(e) { document.getElementById('quality-error').textContent = 'Error: ' + e.message; }
}

loadSpend();
</script>
</body>
</html>"""
