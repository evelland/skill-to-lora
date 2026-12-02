/* Skill-to-LoRA front-end preview. All input stays in memory.
 * On localhost, use the Python preview API. On Vercel, build a dry-run plan
 * entirely in the browser. Neither path calls a model, trains, or deploys.
 */
(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const sections = ['define', 'review', 'pipeline'];
  const current = { kind: 'skill', plan: null, records: [], selected: 0 };
  const MAX_CHARS = 80000;
  const MAX_JSONL_BYTES = 5_000_000;
  const MAX_EXAMPLES = 250;
  const PLAN_STEPS = [
    ['specify', 'Review intended behavior'],
    ['generate', 'Generate diverse demonstrations'],
    ['verify', 'Verify and approve examples'],
    ['benchmark_baseline', 'Measure the full-skill baseline'],
    ['adapt', 'Train or select an adaptation'],
    ['evaluate', 'Test on unseen tasks'],
    ['deliver', 'Package and release the specialist'],
  ];
  const exampleSkill = `---\nname: patch-review\n---\n# Patch review\n\nReview a supplied code diff for correctness and reliability regressions.\nEach finding must cite evidence from the provided patch.\nIf an issue is uncertain, request the missing context or a focused test.\nNever execute code or claim that tests were run.\nReturn a concise structured review.`;

  function make(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = String(text);
    return node;
  }
  function changeTab(tab) {
    if (!sections.includes(tab)) tab = 'define';
    document.querySelectorAll('[data-tab]').forEach((a) => {
      const active = a.dataset.tab === tab;
      a.classList.toggle('active', active);
      if (active) a.setAttribute('aria-current', 'page');
      else a.removeAttribute('aria-current');
    });
    sections.forEach((section) => { $('page-' + section).hidden = section !== tab; });
    document.title = `${tab.charAt(0).toUpperCase() + tab.slice(1)} · Skill-to-LoRA`;
  }
  function syncRoute() { changeTab(location.hash.replace(/^#/, '')); }
  document.querySelectorAll('[data-go]').forEach((button) => button.addEventListener('click', () => {
    location.hash = '#' + button.dataset.go;
  }));
  window.addEventListener('hashchange', syncRoute);
  syncRoute();

  function setError(id, message) {
    const box = $(id);
    box.textContent = message || '';
    box.hidden = !message;
  }
  function pickKind(kind) {
    current.kind = kind;
    document.querySelectorAll('[data-kind]').forEach((button) => {
      const active = button.dataset.kind === kind;
      button.classList.toggle('active', active);
      button.setAttribute('aria-pressed', String(active));
    });
    $('source-editor').placeholder = kind === 'harness'
      ? 'My agent receives support tickets and checks them against our policy.\nIt can draft replies, but must escalate billing disputes to a person.'
      : '# My specialist\nDescribe when to use the skill, how to handle exceptions, and what output is expected.';
    invalidatePlan();
  }
  document.querySelectorAll('[data-kind]').forEach((button) => {
    button.addEventListener('click', () => pickKind(button.dataset.kind));
  });
  $('insert-example').addEventListener('click', () => {
    pickKind('skill');
    $('source-editor').value = exampleSkill;
    $('source-editor').dispatchEvent(new Event('input'));
    $('source-editor').focus();
  });
  $('choose-file').addEventListener('click', () => $('skill-file').click());
  $('skill-file').addEventListener('change', async (event) => {
    const file = event.target.files && event.target.files[0];
    if (!file) return;
    if (file.size > MAX_CHARS * 4) { setError('input-error', 'That file exceeds the input size limit.'); return; }
    try {
      const text = await file.text();
      if (text.length > MAX_CHARS) throw new Error('File exceeds 80,000 characters.');
      $('source-editor').value = text;
      $('source-editor').dispatchEvent(new Event('input'));
      $('file-name').textContent = file.name + ' · loaded locally';
    } catch (error) { setError('input-error', error.message); }
  });
  function invalidatePlan() {
    current.plan = null;
    $('plan-area').hidden = true;
  }
  $('source-editor').addEventListener('input', () => {
    $('char-count').textContent = `${$('source-editor').value.length.toLocaleString()} / ${MAX_CHARS.toLocaleString()}`;
    setError('input-error', '');
    invalidatePlan();
  });
  $('adaptation-method').addEventListener('change', invalidatePlan);

  async function digest(value) {
    const bytes = new TextEncoder().encode(value);
    if (!globalThis.crypto || !globalThis.crypto.subtle) throw new Error('A secure browser context is needed to calculate the source hash.');
    const result = await crypto.subtle.digest('SHA-256', bytes);
    return [...new Uint8Array(result)].map((value) => value.toString(16).padStart(2, '0')).join('');
  }
  function parseTitle(source, kind) {
    if (source.startsWith('---\n')) {
      const parts = source.split('\n---\n');
      if (parts.length > 1) {
        const match = parts[0].match(/^name:\s*['"]?([^'"\n]+)['"]?\s*$/m);
        if (match) return match[1].trim().slice(0, 120);
      }
    }
    const heading = source.match(/^# (.+)$/m);
    return heading ? heading[1].trim().slice(0, 120) : (kind === 'skill' ? 'Untitled skill' : 'Untitled harness');
  }
  async function localPlan(payload) {
    const hash = await digest(payload.source);
    return {
      schema_version: '0.1', source_kind: payload.kind,
      name: parseTitle(payload.source, payload.kind),
      source_sha256: hash, source_chars: payload.source.length,
      requested_method: payload.method, status: 'preview_only', verified: false,
      warning: 'Preview only — no backend job started.',
      steps: PLAN_STEPS.map(([id], i) => ({ id, component: id, state: i === 0 ? 'requires_review' : 'not_started' })),
      approval_gates: ['requirements', 'training_labels', 'evaluation', 'release'],
    };
  }
  async function getPlan(payload) {
    if (location.hostname !== 'localhost' && location.hostname !== '127.0.0.1') {
      return localPlan(payload);
    }
    try {
      const response = await fetch('/v1/compilations/preview', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
      });
      if (!response.ok) throw new Error('Local API unavailable');
      const data = await response.json();
      if (data.status !== 'preview_only') throw new Error('Unexpected API response');
      return data;
    } catch (_) {
      // Also supports local static testing with `python -m http.server`.
      return localPlan(payload);
    }
  }
  function renderPlan(plan) {
    const root = $('plan-summary');
    root.replaceChildren();
    const facts = make('dl');
    [ ['Skill', plan.name], ['Input', plan.source_kind === 'harness' ? 'Harness description' : 'SKILL.md'], ['Fingerprint', plan.source_sha256.slice(0, 16) + '…'] ].forEach(([key, value]) => {
      const item = make('div'); item.append(make('dt', '', key), make('dd', '', value)); facts.append(item);
    });
    root.append(facts);
    const list = make('ol', 'plan-steps');
    PLAN_STEPS.forEach(([id, label], i) => {
      const item = make('li');
      item.append(make('b', '', String(i+1).padStart(2,'0')), document.createTextNode(label));
      list.append(item);
    });
    root.append(list);
    $('plan-area').hidden = false;
  }
  document.addEventListener('keydown', (event) => {
    if ((event.metaKey || event.ctrlKey) && event.key === 'Enter' && !document.getElementById('page-define').hidden) {
      event.preventDefault();
      $('submit').click();
    }
  });
  $('submit').addEventListener('click', async () => {
    const source = $('source-editor').value;
    if (!source.trim()) { setError('input-error', 'Start by entering a skill or harness description.'); return; }
    if (source.length > MAX_CHARS) { setError('input-error', 'Input exceeds the 80,000-character limit.'); return; }
    $('submit').disabled = true;
    setError('input-error', '');
    try {
      current.plan = await getPlan({source, kind: current.kind, method: $('adaptation-method').value});
      renderPlan(current.plan);
      $('plan-area').scrollIntoView({behavior: 'smooth', block:'nearest'});
    } catch (error) { setError('input-error', error.message || 'Could not create a preview.'); }
    finally { $('submit').disabled = false; }
  });
  function downloadFile(name, text, contentType) {
    const blob = new Blob([text], {type: contentType});
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url; a.download = name; a.click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  }
  $('download-plan').addEventListener('click', () => {
    if (current.plan) downloadFile('skill-preview.json', JSON.stringify(current.plan,null,2) + '\n', 'application/json');
  });

  const verdict = (row) => row.human_review && row.human_review.note && row.human_review.note.trim().length >= 16;
  function isFlagged(row) { return row.verifier?.passed !== true || row.quality_screen?.passed === false; }
  function isApproved(row) { return verdict(row) && row.human_review.approved === true; }
  function isRejected(row) { return verdict(row) && row.human_review.approved === false; }
  function reviewTotals() {
    return {
      total: current.records.length,
      reviewed: current.records.filter(verdict).length,
      approved: current.records.filter(isApproved).length,
      flagged: current.records.filter(isFlagged).length,
    };
  }
  function updateStats() {
    const t = reviewTotals();
    $('stat-total').textContent = t.total;
    $('stat-reviewed').textContent = t.reviewed;
    $('stat-approved').textContent = t.approved;
    $('stat-flagged').textContent = t.flagged;
    $('download-reviewed').disabled = t.total === 0 || t.reviewed !== t.total;
    $('review-queue-count').textContent = `${t.reviewed} / ${t.total} decided`;
  }
  function renderQueue() {
    const list = $('candidate-list'); list.replaceChildren();
    current.records.forEach((row,i) => {
      const button = make('button', 'queue-item' + (i === current.selected ? ' selected' : ''));
      button.type = 'button';
      const top = make('span','queue-row');
      top.append(make('span','',`#${String(i+1).padStart(2,'0')} · ${row.id ?? 'unlabeled'}`));
      const status = isApproved(row) ? 'Approved' : isRejected(row) ? 'Rejected' : 'Pending';
      top.append(make('span','queue-result '+status.toLowerCase(),status));
      button.append(top,make('span','queue-prompt',row.prompt.replace(/\s+/g,' ').slice(0,180)));
      button.addEventListener('click', () => { current.selected = i; renderReview(); });
      list.append(button);
    });
  }
  function renderReview() {
    if (!current.records.length) return;
    updateStats(); renderQueue();
    const row = current.records[current.selected];
    $('candidate-position').textContent = `${current.selected+1} / ${current.records.length}`;
    $('candidate-prompt').textContent = row.prompt;
    $('candidate-response').textContent = row.response;
    const checks = [];
    if (row.verifier?.passed === false) checks.push('Verifier: failed.');
    else if (row.verifier?.passed === true) checks.push('Verifier: passed.');
    else checks.push('Verifier: missing; approval disabled.');
    if (Array.isArray(row.verifier?.violations) && row.verifier.violations.length) checks.push('Violations: ' + row.verifier.violations.join('; '));
    if (Array.isArray(row.quality_screen?.issues) && row.quality_screen.issues.length) checks.push('Quality issues: ' + row.quality_screen.issues.join('; '));
    if (Array.isArray(row.quality_screen?.warnings) && row.quality_screen.warnings.length) checks.push('Warnings: ' + row.quality_screen.warnings.join('; '));
    $('candidate-findings').textContent = checks.join(' ');
    $('candidate-verifier').textContent = isFlagged(row) ? 'FLAGGED' : 'CHECKED';
    $('candidate-verifier').className = 'state-pill ' + (isFlagged(row) ? 'coming' : 'ready');
    $('review-note').value = row.human_review?.note || '';
    $('approve-candidate').disabled = isFlagged(row);
  }
  $('choose-candidates').addEventListener('click', () => $('candidates-file').click());
  $('candidates-file').addEventListener('change', async (event) => {
    const file = event.target.files && event.target.files[0];
    if (!file) return;
    setError('review-error','');
    if (file.size > MAX_JSONL_BYTES) { setError('review-error','Candidate file is too large (5 MB limit).'); return; }
    try {
      const input = await file.text();
      const lines = input.split(/\r?\n/).filter((line) => line.trim());
      if (!lines.length || lines.length > MAX_EXAMPLES) throw new Error('Import 1–250 example records per review session.');
      const rows = lines.map((line, index) => {
        let obj;
        try { obj = JSON.parse(line); } catch (_) { throw new Error('Invalid JSONL on line ' + (index+1)); }
        if (!obj || typeof obj !== 'object' || Array.isArray(obj) ||
            typeof obj.prompt !== 'string' || !obj.prompt.trim() ||
            typeof obj.response !== 'string' || !obj.response.trim()) {
          throw new Error(`Example ${index+1} must have nonempty prompt and response strings.`);
        }
        if (obj.human_review && (typeof obj.human_review !== 'object' || Array.isArray(obj.human_review))) throw new Error(`Invalid human_review in example ${index+1}`);
        if (obj.human_review && 'note' in obj.human_review && typeof obj.human_review.note !== 'string') throw new Error(`Invalid review note in example ${index+1}`);
        if (obj.human_review?.approved === true &&
            (obj.verifier?.passed !== true || obj.quality_screen?.passed === false)) {
          throw new Error(`Example ${index+1} is marked approved despite a missing/failed verifier or failed quality screen.`);
        }
        return { ...obj, id: obj.id ?? `candidate-${index+1}`,
          human_review: {approved: obj.human_review?.approved === true, note: obj.human_review?.note || ''}};
      });
      const ids = rows.map((r) => String(r.id));
      if (new Set(ids).size !== ids.length) throw new Error('Duplicate example IDs; import rejected.');
      current.records = rows;
      current.selected = 0;
      $('review-empty').hidden = true;
      $('review-workspace').hidden = false;
      renderReview();
    } catch (error) { setError('review-error',error.message || 'Could not import candidate file.'); }
  });
  function decide(approved) {
    const row = current.records[current.selected];
    if (!row) return;
    if (approved && isFlagged(row)) { setError('review-error','This record lacks a passing verifier or failed the quality screen.'); return; }
    const note = $('review-note').value.trim();
    if (note.length < 16) { setError('review-error','Write a meaningful review note (at least 16 characters) first.'); $('review-note').focus(); return; }
    setError('review-error','');
    row.human_review = {approved, note};
    if (current.selected < current.records.length - 1) current.selected++;
    renderReview();
  }
  $('approve-candidate').addEventListener('click', () => decide(true));
  $('reject-candidate').addEventListener('click', () => decide(false));
  $('download-reviewed').addEventListener('click', () => {
    const t = reviewTotals();
    if (t.total && t.reviewed === t.total) downloadFile('review.jsonl', current.records.map((row) => JSON.stringify(row)).join('\n')+'\n', 'application/x-ndjson');
  });
})();
