// Agent harness interface: conversations, memory, live steps, verified answers with evidence.
const $ = id => document.getElementById(id);
const el = (tag, className, text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
};
const STATUS = {
  verified: ['Verified', 'Every figure matches the evidence it cites.'],
  unverified: ['Not verified', 'The checker found problems; treat the figures with care.'],
  abstained: ['Declined', 'The tools do not answer this question.'],
  memory: ['Memory', ''],
  blocked: ['Blocked', 'The input guard refused this question; nothing was run.'],
  failed: ['Failed', 'The run did not finish.'],
};
const KIND_LABEL = {sql: 'SQL', search: 'SEARCH', calculator: 'CALC', mcp: 'MCP', tool: 'TOOL'};
const state = {status: null, conversations: [], current: null, busy: false, kinds: {}};

function store(key, value) { try { value === undefined ? localStorage.removeItem(key) : localStorage.setItem(key, value); } catch {} }
function load(key) { try { return localStorage.getItem(key); } catch { return null; } }

async function api(path, options = {}) {
  const init = {method: options.method || 'GET', headers: {}};
  if (options.body !== undefined) { init.headers['Content-Type'] = 'application/json'; init.body = JSON.stringify(options.body); }
  const response = await fetch(path, init);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
  return data;
}

function timeOf(seconds) {
  return new Date(seconds * 1000).toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'});
}
function ago(seconds) {
  const s = Date.now() / 1000 - seconds;
  if (s < 60) return 'just now';
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return new Date(seconds * 1000).toLocaleDateString();
}

// ---- theme --------------------------------------------------------------------------------------
function applyTheme(light) {
  document.body.classList.toggle('light', light);
  $('theme-icon').textContent = light ? '☾' : '☀';
  $('theme-label').textContent = light ? 'Dark' : 'Light';
}
$('theme-toggle').addEventListener('click', () => {
  const light = !document.body.classList.contains('light');
  applyTheme(light);
  store('agent-theme', light ? 'light' : 'dark');
});
applyTheme(load('agent-theme') === 'light');

// ---- status, models and tools ----------------------------------------------------------------------
async function loadStatus() {
  const s = state.status = await api('/api/status');
  document.title = s.title;
  const words = s.title.split(' ');
  $('logo').textContent = words.slice(0, -1).join(' ') + ' ';
  $('logo').append(el('span', '', words.at(-1)));
  $('llm-badge').textContent = s.ollama_error ? 'LLM offline' : 'LLM ready';
  $('llm-badge').classList.toggle('off', Boolean(s.ollama_error));
  $('llm-badge').title = s.ollama_error || '';

  const preferredModel = load('agent-model');
  for (const m of s.models) $('model').append(new Option(m, m));
  $('model').value = s.models.includes(preferredModel) ? preferredModel
    : s.models.find(m => m.startsWith(s.default_model)) || s.models[0] || '';
  $('helper').append(new Option('None (main model does it)', ''));
  for (const m of s.models) $('helper').append(new Option(m, m));
  const preferredHelper = load('agent-helper');
  $('helper').value = preferredHelper !== null && (preferredHelper === '' || s.models.includes(preferredHelper))
    ? preferredHelper : (s.models.find(m => s.helper_model && m.startsWith(s.helper_model)) || '');
  $('search-helper').checked = load('agent-search-helper') === '1';

  const tools = $('tool-list');
  tools.textContent = '';
  for (const t of s.tools) {
    state.kinds[t.name] = t.kind;
    const row = el('div', 'tool-row');
    row.append(el('span', 'tag ' + t.kind, KIND_LABEL[t.kind] || 'TOOL'), el('span', 'tool-guidance', t.guidance));
    tools.append(row);
  }
  const mcp = $('mcp-list');
  mcp.textContent = '';
  const connectedTools = s.mcp.reduce((n, server) => n + (server.connected ? server.tools.length : 0), 0);
  for (const server of s.mcp) {
    const box = el('div', 'server');
    const name = el('div', 'server-name');
    name.append(el('span', 'dot' + (server.connected ? '' : ' off')), `MCP · ${server.name}`);
    box.append(name);
    if (!server.connected) box.append(el('div', 'error-text', server.error || 'not connected'));
    for (const t of server.tools) {
      state.kinds[`${server.name}__${t.name}`.replace(/[^A-Za-z0-9_-]/g, '_')] = 'mcp';
      const row = el('div', 'tool-row');
      row.append(el('span', 'tag mcp', 'MCP'), el('span', 'tool-guidance', `${t.name}: ${t.description}`));
      box.append(row);
    }
    mcp.append(box);
  }
  if (s.mcp.length) {
    $('mcp-badge').hidden = false;
    $('mcp-badge').textContent = `MCP · ${connectedTools} tools`;
    $('mcp-badge').classList.add('info');
    $('mcp-toggle-row').hidden = false;
  }
  $('guard-badge').hidden = false;
  $('guard-badge').textContent = s.guard ? 'Guard on' : 'Guard off';
  $('guard-badge').title = s.guard || 'No trained guard found: run experiment 04 train and train-docs.';
  $('guard-badge').classList.toggle('info', Boolean(s.guard));
  $('guard-toggle-row').hidden = !s.guard;
  $('mic').hidden = !s.voice;
  $('mic').classList.toggle('missing', Boolean(s.voice && !s.voice.ready));
  updateHint();
}

function updateHint() {
  const hint = $('hint');
  hint.textContent = '';
  const helper = $('helper').value;
  hint.append('Model: ', el('strong', '', $('model').value || 'none'), ' · Helper: ', el('strong', '', helper || 'none'),
              ' · Enter to send · Shift+Enter for a new line');
  $('send').disabled = state.busy || !$('model').value;
}
$('model').addEventListener('change', () => { store('agent-model', $('model').value); updateHint(); });
$('helper').addEventListener('change', () => { store('agent-helper', $('helper').value); updateHint(); });
$('search-helper').addEventListener('change', () => store('agent-search-helper', $('search-helper').checked ? '1' : '0'));

// ---- memory -----------------------------------------------------------------------------------------------
async function loadMemories() {
  const memories = await api('/api/memories');
  const list = $('memory-list');
  list.textContent = '';
  if (!memories.length) list.append(el('div', 'empty-note', 'Nothing remembered yet.'));
  for (const m of memories) {
    const item = el('div', 'memory-item');
    const remove = el('button', 'icon-btn', '✕');
    remove.type = 'button';
    remove.setAttribute('aria-label', `Forget: ${m.text}`);
    remove.addEventListener('click', async () => { await api(`/api/memories/${m.id}`, {method: 'DELETE'}); loadMemories(); });
    item.append(el('span', '', m.text), remove);
    list.append(item);
  }
}
$('memory-form').addEventListener('submit', async event => {
  event.preventDefault();
  const text = $('memory-input').value.trim();
  if (!text) return;
  await api('/api/memories', {method: 'POST', body: {text}});
  $('memory-input').value = '';
  loadMemories();
});

// ---- conversations --------------------------------------------------------------------------------------------
async function loadConversations() {
  state.conversations = await api('/api/conversations');
  const list = $('conv-list');
  list.textContent = '';
  if (!state.conversations.length) list.append(el('div', 'empty-note', 'No conversations yet.'));
  for (const c of state.conversations) {
    const item = el('div', 'conv-item' + (c.id === state.current ? ' active' : ''));
    item.tabIndex = 0;
    item.setAttribute('role', 'button');
    const text = el('div', 'conv-text');
    text.append(el('div', 'conv-title', c.title), el('div', 'conv-meta', `${c.turns} question${c.turns === 1 ? '' : 's'} · ${ago(c.updated)}`));
    const remove = el('button', 'icon-btn', '✕');
    remove.type = 'button';
    remove.setAttribute('aria-label', `Delete conversation ${c.title}`);
    remove.addEventListener('click', event => { event.stopPropagation(); deleteConversation(c.id); });
    item.append(text, remove);
    const open = () => openConversation(c.id);
    item.addEventListener('click', open);
    item.addEventListener('keydown', event => { if (event.key === 'Enter') open(); });
    list.append(item);
  }
}

function showWelcome() {
  const thread = $('thread');
  thread.textContent = '';
  const s = state.status;
  const box = el('div', 'welcome');
  box.append(el('div', 'welcome-icon', '◈'), el('h2', '', s ? s.title : 'Agent'),
             el('p', '', s ? s.subtitle : ''));
  const grid = el('div', 'examples');
  for (const [label, question] of (s ? s.examples : [])) {
    const button = el('button');
    button.type = 'button';
    button.append(el('small', '', label), question);
    button.addEventListener('click', () => ask(question));
    grid.append(button);
  }
  box.append(grid);
  thread.append(box);
}

async function openConversation(id) {
  if (state.busy) return;
  state.current = id;
  store('agent-conversation', id);
  const conversation = await api(`/api/conversations/${id}`);
  $('chat-title').textContent = conversation.title;
  const thread = $('thread');
  thread.textContent = '';
  if (!conversation.messages.length) showWelcome();
  for (const m of conversation.messages) {
    if (m.role === 'user') thread.append(userRow(m.content, m.created));
    else thread.append(assistantRow(m.result || {answer: m.content, status: 'verified', evidence: []}, m.created).row);
  }
  thread.scrollTop = thread.scrollHeight;
  loadConversations();
}

function newConversation() {
  if (state.busy) return;
  state.current = null;
  store('agent-conversation');
  $('chat-title').textContent = 'New conversation';
  showWelcome();
  loadConversations();
  $('question').focus();
}
$('new-chat').addEventListener('click', newConversation);

async function deleteConversation(id) {
  if (state.busy) return;
  await api(`/api/conversations/${id}`, {method: 'DELETE'});
  if (id === state.current) newConversation(); else loadConversations();
}
$('delete-btn').addEventListener('click', () => state.current && deleteConversation(state.current));
$('rename-btn').addEventListener('click', async () => {
  if (!state.current) return;
  const title = prompt('Conversation title', $('chat-title').textContent);
  if (!title) return;
  await api(`/api/conversations/${state.current}`, {method: 'PATCH', body: {title}});
  $('chat-title').textContent = title;
  loadConversations();
});
$('export-btn').addEventListener('click', async () => {
  if (!state.current) return;
  const c = await api(`/api/conversations/${state.current}`);
  const lines = [`# ${c.title}`, ''];
  for (const m of c.messages) {
    if (m.role === 'user') { lines.push(`**You:** ${m.content}`, ''); continue; }
    const r = m.result || {};
    lines.push(`**Agent (${(STATUS[r.status] || [r.status])[0]}):** ${m.content}`, '');
    for (const e of r.evidence || []) lines.push(`- [${e.id}] ${e.tool}: ${e.request}${e.sources.length ? ` (${e.sources.join('; ')})` : ''}`);
    if ((r.evidence || []).length) lines.push('');
  }
  const blob = new Blob([lines.join('\n')], {type: 'text/markdown'});
  const link = el('a');
  link.href = URL.createObjectURL(blob);
  link.download = `${c.title.replace(/[^\w-]+/g, '_').slice(0, 40) || 'conversation'}.md`;
  link.click();
  URL.revokeObjectURL(link.href);
});

// ---- rendering messages -------------------------------------------------------------------------------------------
function userRow(text, created) {
  const row = el('div', 'msg-row user');
  const inner = el('div', 'msg-inner');
  inner.append(el('div', 'avatar', 'YOU'), el('div', 'bubble', text));
  row.append(inner, el('div', 'msg-time', created ? timeOf(created) : ''));
  return row;
}

function docLink(source) {
  const match = source.match(/^(.+\.pdf) pp?\. (\d+)/);
  if (!match || !state.status || !state.status.documents) return el('span', 'muted', source);
  const link = el('a', 'doc-link', `p. ${match[2]}`);
  link.href = `/docs/${encodeURIComponent(match[1])}#page=${match[2]}`;
  link.target = '_blank';
  link.rel = 'noopener';
  link.title = `Open ${match[1]} at page ${match[2]}`;
  link.addEventListener('click', event => event.stopPropagation());
  return link;
}

function resultTable(text) {
  const lines = text.split('\n').filter(Boolean);
  const notes = lines.filter(l => l.startsWith('(') || l.startsWith('The query'));
  const rows = lines.filter(l => !notes.includes(l));
  const box = el('div');
  if (rows.length) {
    const wrap = el('div', 'table-wrap'), table = el('table');
    rows.forEach((line, i) => {
      const tr = el('tr');
      for (const cell of line.split(' | ')) tr.append(el(i === 0 ? 'th' : 'td', '', cell));
      table.append(tr);
    });
    wrap.append(table);
    box.append(wrap);
  }
  for (const n of notes) box.append(el('div', 'muted', n));
  return box;
}

function toolStep(step) {
  const out = step.output || '';
  const error = out.startsWith('Error'), repeat = out.startsWith('You already');
  const kind = step.tool_kind || state.kinds[step.tool] || (step.tool.includes('__') ? 'mcp' : 'tool');
  const node = el('div', 'step' + (error ? ' error' : '') + (repeat ? ' repeat' : ''));
  const head = el('div', 'step-head');
  head.append(el('span', 'tag ' + kind, KIND_LABEL[kind] || 'TOOL'), el('span', '', step.tool));
  node.append(head);
  const args = step.arguments || {};
  const request = args.query && kind !== 'search' ? args.query : args.expression || (kind === 'search' ? `“${args.query}”` : JSON.stringify(args));
  node.append(el(kind === 'search' ? 'div' : 'pre', kind === 'search' ? 'muted' : '', request));
  if (error || repeat) { node.append(el('div', error ? 'error-text' : 'muted', out)); return node; }
  if (kind === 'sql') {
    let body = out.replace(/^\[Q\d+\] rows:\n/, ''), note = '';
    const at = body.indexOf(' Note: ');
    if (at >= 0) { note = body.slice(at + 1); body = body.slice(0, at); }
    node.append(resultTable(body));
    if (note) node.append(el('div', 'muted', note));
  } else if (kind === 'calculator') {
    node.append(el('div', '', out.replace(/^\[C\d+\] .* = /, '= ')));
  } else if (kind === 'search') {
    const pages = [...out.matchAll(/^\[(D\d+)\] (.+?\.pdf), page (\d+):/gm)];
    const list = el('div', 'step-head');
    for (const p of pages) list.append(el('span', 'ev-id', p[1]), docLink(`${p[2]} p. ${p[3]}`));
    node.append(pages.length ? list : el('div', 'muted', out.slice(0, 240)));
  } else {
    node.append(el('pre', '', out.slice(0, 800)));
  }
  return node;
}

function stepsFromTrace(trace) {
  const box = el('div', 'panel');
  for (const s of trace || []) {
    if (s.step === 'tool') box.append(toolStep(s));
    else if (s.say) box.append(el('div', 'step muted', `Research note: ${s.say}`));
  }
  return box;
}

function evidencePanel(result, row) {
  const box = el('div', 'panel');
  for (const e of result.evidence || []) {
    const item = el('details', 'evidence');
    item.dataset.id = e.id;
    const summary = el('summary');
    const kind = state.kinds[e.tool] || (e.tool.includes('__') ? 'mcp' : e.tool === 'calculate' ? 'calculator' : 'tool');
    summary.append(el('span', 'ev-id', e.id), el('span', 'tag ' + kind, KIND_LABEL[kind] || 'TOOL'), el('span', 'ev-what', e.request));
    for (const s of e.sources || []) summary.append(docLink(s));
    item.append(summary, kind === 'sql' ? resultTable(e.text) : el('pre', '', e.text));
    box.append(item);
  }
  return box;
}

function answerText(result, row) {
  const p = el('div', 'answer');
  const known = new Set((result.evidence || []).map(e => e.id));
  const text = result.answer || result.error || '(no answer)';
  for (const piece of text.split(/(\[[A-Z]\d+\])/)) {
    const m = piece.match(/^\[([A-Z]\d+)\]$/);
    if (!m || !known.has(m[1])) { p.append(piece); continue; }
    const chip = el('button', 'cite', m[1]);
    chip.type = 'button';
    chip.title = 'Show this evidence';
    chip.addEventListener('click', () => {
      const toggle = row.querySelector('.toggle[data-panel="evidence"]');
      if (toggle && toggle.getAttribute('aria-expanded') !== 'true') toggle.click();
      const target = row.querySelector(`details.evidence[data-id="${m[1]}"]`);
      if (!target) return;
      target.open = true;
      target.scrollIntoView({behavior: 'smooth', block: 'nearest'});
      target.classList.add('flash');
      setTimeout(() => target.classList.remove('flash'), 1200);
    });
    p.append(chip);
  }
  return p;
}

function toggleButton(label, panel, key) {
  const button = el('button', 'toggle', label);
  button.type = 'button';
  button.dataset.panel = key;
  button.setAttribute('aria-expanded', 'false');
  panel.hidden = true;
  button.addEventListener('click', () => {
    const open = button.getAttribute('aria-expanded') !== 'true';
    button.setAttribute('aria-expanded', String(open));
    panel.hidden = !open;
  });
  return button;
}

function assistantRow(result, created) {
  const row = el('div', 'msg-row assistant');
  const inner = el('div', 'msg-inner');
  const bubble = el('div', 'bubble ' + (result.status || ''));
  inner.append(el('div', 'avatar', 'AI'), bubble);
  row.append(inner);
  fillAssistant(row, bubble, result, created);
  return {row, bubble};
}

function fillAssistant(row, bubble, result, created) {
  bubble.textContent = '';
  bubble.className = 'bubble ' + (result.status || '');
  // Not verified only because it cites an outside server (MCP), which the checker never trusts: say so,
  // so a correct pay-band comparison does not read like a failed one.
  const outsideOnly = result.status === 'unverified' && (result.issues || []).length
    && result.issues.every(i => /does not trust|only from an untrusted source/.test(i));
  const [label, note] = outsideOnly
    ? ['Partly verified', 'Every figure from the BLS data matches its evidence; figures from an outside server cannot be checked.']
    : STATUS[result.status] || [result.status || '', ''];
  const status = el('div', 'status-line');
  status.append(el('span', 'status ' + result.status, label));
  if (note) status.append(el('span', 'status-note', note));
  bubble.append(status);
  if (result.standalone_question) {
    const line = el('div', 'interpreted', 'Interpreted as: ');
    line.append(el('em', '', result.standalone_question));
    bubble.append(line);
  }
  bubble.append(answerText(result, row));
  if (result.status === 'unverified' && (result.issues || []).length) {
    const list = el('ul', 'issues');
    for (const i of result.issues) list.append(el('li', '', i));
    bubble.append(list);
  }
  const withheld = (result.guard || []).filter(c => c.blocked && c.source !== 'question');
  if (withheld.length) {
    const box = el('div', 'withheld');
    box.append(el('div', 'withheld-title', `Withheld by the input guard (${withheld.length}): read like instructions, not data`));
    for (const c of withheld) {
      const line = el('div', 'withheld-item');
      line.append(el('strong', '', c.where || c.source), ` · ${c.source} · ${Math.round(c.injection * 100)}% injection: `, el('em', '', `“${c.sentence}”`));
      box.append(line);
    }
    bubble.append(box);
  }
  const stopped = (result.outbound || []).filter(o => o.decision !== 'sent');
  if (stopped.length) {
    const box = el('div', 'withheld');
    box.append(el('div', 'withheld-title', `Stopped from leaving this computer (${stopped.length})`));
    for (const o of stopped) {
      const line = el('div', 'withheld-item');
      line.append(el('strong', '', o.tool), o.decision === 'blocked'
        ? ` · words not in your question: ${o.blocked_words.join(', ')}` : ' · not approved');
      box.append(line);
    }
    bubble.append(box);
  }
  if ((result.memories || []).length && result.status !== 'memory') {
    const chips = el('div', 'memory-chips');
    for (const m of result.memories) chips.append(el('span', 'memory-chip', `memory: ${m}`));
    bubble.append(chips);
  }
  for (const extra of row.querySelectorAll('.msg-meta, .toggles, .panel, .msg-time')) extra.remove();
  if (result.status !== 'memory') {
    const meta = el('div', 'msg-meta');
    const add = (value, text) => { const s = el('span'); s.append(el('strong', '', value), ` ${text}`); meta.append(s); };
    add(`${result.seconds ?? 0}s`, '');
    add(result.tool_calls ?? 0, 'tool calls');
    add(result.model_calls ?? 0, 'model calls');
    if (result.model) meta.append(el('span', '', result.model + (result.helper_model ? ` + ${result.helper_model}` : '')));
    if (result.revised) meta.append(el('span', '', 'revised once after review'));
    const fallbacks = (result.reliability || []).filter(e => e.event === 'fallback').length;
    if ((result.reliability || []).length) meta.append(el('span', '', fallbacks
      ? `answered by ${Object.keys(result.served_by || {}).join(' + ')} (fallback after model trouble)`
      : `model trouble handled (${result.reliability.length} event${result.reliability.length === 1 ? '' : 's'})`));
    if ((result.guard || []).length) add(result.guard.length, `guard checks${withheld.length ? `, ${withheld.length} withheld` : ''}`);
    row.append(meta);
    const toggles = el('div', 'toggles');
    const steps = stepsFromTrace(result.trace), evidence = evidencePanel(result, row);
    if ((result.trace || []).length) toggles.append(toggleButton(`Steps (${result.trace.filter(s => s.step === 'tool').length})`, steps, 'steps'));
    if ((result.evidence || []).length) toggles.append(toggleButton(`Evidence (${result.evidence.length})`, evidence, 'evidence'));
    row.append(toggles, steps, evidence);
  }
  row.append(el('div', 'msg-time', created ? timeOf(created) : ''));
}

// ---- asking -----------------------------------------------------------------------------------------------------------
function setBusy(value) { state.busy = value; updateHint(); $('new-chat').disabled = value; }

async function ask(question) {
  question = question.trim();
  if (!question || state.busy) return;
  setBusy(true);
  const thread = $('thread');
  try {
    if (!state.current) {
      const c = await api('/api/conversations', {method: 'POST', body: {}});
      state.current = c.id;
      store('agent-conversation', c.id);
      thread.textContent = '';
    }
    thread.querySelector('.welcome')?.remove();
    thread.append(userRow(question, Date.now() / 1000));
    const {row, bubble} = assistantRow({status: '', answer: '', evidence: []});
    bubble.textContent = '';
    const working = el('div', 'working');
    const workingText = el('span', '', 'Starting…');
    working.append(el('span', 'pulse'), workingText);
    const live = el('div', 'panel');
    live.style.marginLeft = '0';
    live.style.maxWidth = '100%';
    bubble.append(working, live);
    thread.append(row);
    thread.scrollTop = thread.scrollHeight;

    const {job} = await api(`/api/conversations/${state.current}/ask`, {method: 'POST', body: {
      question, model: $('model').value, helper_model: $('helper').value || null,
      search_helper: $('search-helper').checked, use_mcp: $('use-mcp').checked, use_guard: $('use-guard').checked}});
    let since = 0, tools = 0, phase = 'Researching';
    const words = {research: 'Researching', write: 'Writing', revise: 'Revising after review'};
    while (true) {
      let data;
      try { data = await api(`/api/job/${job}?since=${since}`); }
      catch { workingText.textContent = 'Lost contact with the server; retrying…'; await new Promise(r => setTimeout(r, 1500)); continue; }
      for (const e of data.events) {
        if (e.kind === 'phase') { phase = words[e.phase] || phase; live.append(el('div', 'phase', phase)); }
        else if (e.kind === 'rewrite') { const line = el('div', 'interpreted', 'Interpreted as: '); line.append(el('em', '', e.text)); live.append(line); }
        else if (e.kind === 'tool') { tools += 1; live.append(toolStep(e)); }
        else if (e.kind === 'guard') live.append(el('div', 'step guard' + (e.blocked ? ' error' : ''),
          e.blocked ? (e.source === 'question' ? `Guard: question blocked (${Math.round(e.injection * 100)}% injection)` : `Guard: withheld ${e.where} (${Math.round(e.injection * 100)}% injection)`)
                    : `Guard: ${e.source === 'question' ? 'question' : e.where} clean`));
        else if (e.kind === 'outbound' && e.decision !== 'sent') live.append(el('div', 'step guard error',
          `Outbound: ${e.tool} ${e.decision}${e.blocked_words.length ? ` (${e.blocked_words.join(', ')})` : ''}`));
        else if (e.kind === 'reliability') live.append(el('div', 'step guard' + (e.event === 'fallback' || e.event === 'recovered' ? '' : ' error'), `Model: ${e.text}`));
        else if (e.kind === 'draft') live.append(el('div', 'step', `${e.revision ? 'Revised answer' : 'Draft'}: ${e.text}`));
        else if (e.kind === 'review') live.append(el('div', 'step ' + (e.issues.length ? 'error' : ''), e.issues.length ? `Checker: ${e.issues.length} problem(s)` : 'Checker passed'));
      }
      since = data.next;
      workingText.textContent = `${phase}… ${data.seconds}s · ${tools} tool call${tools === 1 ? '' : 's'}`;
      if (data.events.length) thread.scrollTop = thread.scrollHeight;
      if (data.done) { fillAssistant(row, bubble, data.result, Date.now() / 1000); break; }
      await new Promise(r => setTimeout(r, 600));
    }
    loadMemories();  // a "remember that ..." message changes the memory list
    await loadConversations();
    const updated = state.conversations.find(x => x.id === state.current);
    if (updated) $('chat-title').textContent = updated.title;
  } catch (error) {
    thread.append(el('div', 'notice', error.message));
  } finally {
    setBusy(false);
    thread.scrollTop = thread.scrollHeight;
    $('question').focus();
  }
}
$('ask-form').addEventListener('submit', event => {
  event.preventDefault();
  const question = $('question').value;
  if (!question.trim() || state.busy) return;
  $('question').value = '';
  $('question').style.height = 'auto';
  if (voice.phase === 'idle') voiceStatus('');
  ask(question);
});
$('question').addEventListener('keydown', event => {
  if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); $('ask-form').requestSubmit(); }
});
$('question').addEventListener('input', () => {
  const box = $('question');
  box.style.height = 'auto';
  box.style.height = Math.min(box.scrollHeight, 160) + 'px';
});

// ---- voice: record, transcribe on this computer, put the words in the question box to check before sending ----
const MAX_RECORDING = 60;  // seconds
const voice = {phase: 'idle', recorder: null, timer: 0, cancelled: false};

function voiceStatus(text, isError = false) {
  $('voice-status').textContent = text;
  $('voice-status').classList.toggle('error', isError);
}
function setVoice(phase) {  // idle -> starting (asking for the microphone) -> recording -> transcribing -> idle
  voice.phase = phase;
  const label = phase === 'recording' ? 'Stop recording' : 'Ask by voice';
  $('mic').classList.toggle('recording', phase === 'recording');
  $('mic').disabled = phase === 'starting' || phase === 'transcribing';
  $('mic').title = label;
  $('mic').setAttribute('aria-label', label);
}

async function startRecording() {
  const setup = state.status.voice;
  if (!setup.ready) return voiceStatus(setup.problem, true);
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) return voiceStatus('This browser cannot record audio.', true);
  setVoice('starting');
  voiceStatus('Allow the microphone to start…');
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({audio: true});
    const recorder = voice.recorder = new MediaRecorder(stream);
    const chunks = [], started = Date.now();
    recorder.addEventListener('dataavailable', event => { if (event.data.size) chunks.push(event.data); });
    recorder.addEventListener('stop', () => {
      clearInterval(voice.timer);
      stream.getTracks().forEach(track => track.stop());  // turns the browser's microphone light off
      if (voice.cancelled) { setVoice('idle'); voiceStatus('Recording discarded.'); }
      else transcribe(new Blob(chunks, {type: recorder.mimeType || 'audio/webm'}));
    });
    voice.cancelled = false;
    recorder.start();
    const clock = el('span');
    clock.setAttribute('aria-hidden', 'true');  // screen readers hear the message once, not every second
    const tick = () => {
      const seconds = Math.floor((Date.now() - started) / 1000);
      if (seconds >= MAX_RECORDING) return stopRecording();
      if (seconds) clock.textContent = ` ${seconds}s`;
    };
    setVoice('recording');
    voiceStatus('Listening… click the square to finish, Esc to discard.');
    $('voice-status').append(clock);
    voice.timer = setInterval(tick, 250);
  } catch (error) {
    stream?.getTracks().forEach(track => track.stop());
    setVoice('idle');
    voiceStatus({NotAllowedError: 'The microphone is blocked. Allow it in the browser\'s site settings, then try again.',
                 NotFoundError: 'No microphone was found.',
                 NotReadableError: 'The microphone is in use by another program.'}[error.name] || `Could not record: ${error.message}`, true);
  }
}
function stopRecording(cancelled = false) {
  if (voice.phase !== 'recording' || voice.recorder.state === 'inactive') return;
  voice.cancelled = cancelled;
  voice.recorder.stop();
}

async function transcribe(recording) {
  setVoice('transcribing');
  voiceStatus('Writing down what you said…');
  try {
    const response = await fetch('/api/transcribe', {method: 'POST', headers: {'Content-Type': recording.type}, body: recording});
    const data = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
    if (!data.text) return voiceStatus('No speech was heard. Try again, closer to the microphone.', true);
    const box = $('question');
    box.value = (box.value.trim() ? box.value.trimEnd() + ' ' : '') + data.text;
    box.value = box.value.slice(0, box.maxLength);
    box.dispatchEvent(new Event('input'));  // grows the box to fit
    box.focus();
    voiceStatus('Check the words, then press Enter to send.');
  } catch (error) {
    voiceStatus(error.message, true);
  } finally {
    setVoice('idle');
  }
}
$('mic').addEventListener('click', () => { if (voice.phase === 'recording') stopRecording(); else if (voice.phase === 'idle') startRecording(); });
document.addEventListener('keydown', event => { if (event.key === 'Escape') stopRecording(true); });

// ---- start -----------------------------------------------------------------------------------------------------------------
(async () => {
  setBusy(true);
  try { await loadStatus(); } catch (error) { $('thread').append(el('div', 'notice', `Could not load status: ${error.message}`)); }
  await Promise.all([loadMemories(), loadConversations()]).catch(() => {});
  setBusy(false);
  const last = load('agent-conversation');
  if (last && state.conversations.some(c => c.id === last)) openConversation(last); else showWelcome();
  $('question').focus();
})();
