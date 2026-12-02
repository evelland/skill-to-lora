/* Skill-to-LoRA workbench. Vercel serves static assets.
 * A localhost-only Python worker can create unverified teacher demonstrations.
 * No training, semantic verification, or public job service is implemented.
 */
(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const sections = ['define', 'review', 'pipeline'];
  const current = { kind: 'skill', plan: null, records: [], selected: 0, prompts: [], generated: [], workerReady: false, running: false,
    stage31: {id: null, polling: false, artifact: null, screened: [], audit: null,
      existingPlanText: null, sourceHash: null} };
  const MAX_CHARS = 80000;
  const MAX_JSONL_BYTES = 5_000_000;
  const MAX_EXAMPLES = 250;
  const MAX_GENERATION_PROMPTS = 64;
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
    updateGenerateButton();
    updateStage31Button();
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

  // Local-only worker discovery: public Vercel never starts unauthenticated model jobs.
  const IS_LOCAL = location.hostname === 'localhost' || location.hostname === '127.0.0.1';
  function status(message) { $('generation-status').textContent = message; }
  function updateGenerateButton() {
    $('start-generation').disabled = !current.workerReady || current.running ||
      current.kind !== 'skill' || !$('source-editor').value.trim() || !current.prompts.length;
  }
  async function checkWorker() {
    if (!IS_LOCAL) { $('worker-state').textContent = 'offline'; status('Connect a protected worker to enable generation on Vercel.'); return; }
    try {
      const result = await fetch('/health', {cache:'no-store'});
      const json = await result.json();
      if (!result.ok || json.mode !== 'local_preview') throw new Error('Worker unavailable');
      current.workerReady = true;
      $('worker-state').textContent = 'localhost · ready';
      status('Load prompts.jsonl and generate with the local teacher.');
    } catch (_) { $('worker-state').textContent = 'offline'; status('Start: python -m skill2lora.platform.cli serve'); }
    updateGenerateButton();
    updateStage31Button();
  }
  checkWorker();
  $('source-editor').addEventListener('input', updateGenerateButton);
  $('source-editor').addEventListener('input', updateStage31Button);
  $('choose-prompts').addEventListener('click', () => $('prompts-file').click());
  $('prompts-file').addEventListener('change', async (event) => {
    const file = event.target.files && event.target.files[0];
    if (!file) return;
    try {
      if (file.size > 150000) throw new Error('Prompt file too large.');
      const lines = (await file.text()).split(/\r?\n/).filter((line) => line.trim());
      if (!lines.length || lines.length > MAX_GENERATION_PROMPTS) throw new Error('Use 1–64 prompts.');
      const records = lines.map((line, index) => {
        let row;
        try { row = JSON.parse(line); } catch (_) { throw new Error('Invalid JSONL at line ' + (index+1)); }
        if (!row || typeof row.prompt !== 'string' || !row.prompt.trim() || row.prompt.length > 5000) {
          throw new Error('Prompt ' + (index+1) + ' must be a nonempty string (up to 5,000 chars).');
        }
        const id = row.id ?? `candidate-${index+1}`;
        if (typeof id !== 'string' || !id.trim()) throw new Error('IDs must be strings.');
        return {id, prompt:row.prompt};
      });
      if (new Set(records.map(r => r.id)).size !== records.length) throw new Error('Duplicate prompt IDs.');
      current.prompts = records;
      $('prompts-count').textContent = `${records.length} prompts`;
      status('Prompts loaded. Generation is model-backed and may take time.');
      setError('input-error','');
    } catch (error) { current.prompts = []; $('prompts-count').textContent = '0 prompts'; setError('input-error', error.message); }
    updateGenerateButton();
  });
  function wait(ms) { return new Promise(resolve => setTimeout(resolve, ms)); }
  async function readJson(response) {
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || payload.error || `HTTP ${response.status}`);
    return payload;
  }
  $('start-generation').addEventListener('click', async () => {
    if (!current.workerReady || current.running) return;
    current.running = true;
    updateGenerateButton();
    current.generated = [];
    $('download-raw').disabled = true;
    try {
      const body = {source: $('source-editor').value, kind: current.kind,
        prompts: current.prompts, model: $('teacher-model').value.trim(),
        device: $('teacher-device').value, max_new_tokens: 256};
      status(`Submitting ${body.prompts.length} prompts…`);
      const accepted = await readJson(await fetch('/v1/generation-jobs', {
        method: 'POST', headers: {'Content-Type':'application/json'}, body:JSON.stringify(body)}));
      status('Job ' + accepted.job_id.slice(0,8) + ' queued.');
      let job = accepted;
      for (let tries=0; tries < 600; tries++) {
        if (job.status === 'completed' || job.status === 'failed') break;
        await wait(1400);
        job = await readJson(await fetch('/v1/generation-jobs/' + encodeURIComponent(accepted.job_id), {cache:'no-store'}));
        status(`Job ${accepted.job_id.slice(0,8)} · ${job.status}`);
      }
      if (job.status === 'failed') throw new Error(job.error || 'Generation failed.');
      if (job.status !== 'completed') throw new Error('Job still running. Check the local worker; restart the UI only after the job completes.');
      const data = await readJson(await fetch('/v1/generation-jobs/' + encodeURIComponent(accepted.job_id) + '/candidates'));
      installCandidates(data.rows);
      current.generated = data.rows;
      $('download-raw').disabled = false;
      status(`${data.rows.length} teacher candidates generated · unverified · imported into data/`);
      location.hash = '#review';
    } catch (error) { setError('input-error', error.message); status('Generation error; see the skill tab.'); }
    finally { current.running = false; updateGenerateButton(); }
  });
  $('download-raw').addEventListener('click', () => {
    if (current.generated.length) downloadFile('unverified.jsonl',
      current.generated.map(row => JSON.stringify(row)).join('\n') + '\n','application/x-ndjson');
  });


  // Stage 3.1: explicit, billable local-cloud compilation. No prompts upload.
  function stage31Status(message) { $('stage31-status').textContent = message; }
  // Never invite credential entry into a static/cloud-hosted workbench.
  if (!IS_LOCAL) {
    $('stage31-openai-key').disabled = true;
    $('stage31-deepseek-key').disabled = true;
    stage31Status('API-key entry and compilation are disabled on static hosting. Use localhost.');
  }
  // Optional recovery: import a previously generated, source-grounded plan.
  // Server verifies exact skill digest and quotes before it can be reapproved.
  $('stage31-import-plan').addEventListener('click', () => $('stage31-plan-file').click());
  $('stage31-plan-file').addEventListener('change', async (event) => {
    const file = event.target.files && event.target.files[0];
    if (!file) return;
    try {
      if (file.size > 160000) throw new Error('Plan file must be under 160KB.');
      const planText = await file.text();
      const doc = JSON.parse(planText);
      if (!doc || typeof doc !== 'object' || Array.isArray(doc) ||
          typeof doc.skill_sha256 !== 'string' || !Array.isArray(doc.rules)) {
        throw new Error('Expected a previous source-grounded plan.json object.');
      }
      // Reuse only a validated original plan, not legacy rejected drafts.
      current.stage31.existingPlanText = planText;
      $('stage31-plan-state').textContent = 'recovered plan loaded · source validation on submit';
      setError('input-error', '');
    } catch (error) {
      current.stage31.existingPlanText = null;
      $('stage31-plan-state').textContent = 'plan rejected';
      setError('input-error', error.message);
    }
  });
  function updateStage31Button() {
    $('start-stage31').disabled = !current.workerReady || current.kind !== 'skill' ||
      $('source-editor').value.trim().length < 100 || !$('stage31-consent').checked ||
      !String($('stage31-teacher').value).trim() || !String($('stage31-judge').value).trim() ||
      !String($('stage31-analysis').value).trim() || !String($('stage31-scenario').value).trim() ||
      !!current.stage31.id;
  }
  // Explicit model/provider routing. Defaults change when a provider is switched;
  // users may override the suggested model ID afterward.
  const stage31Defaults = {
    deepseek: {analysis:'deepseek-v4-pro',scenario:'deepseek-flash',
               teacher:'deepseek-flash',judge:'deepseek-v4-pro'},
    openai: {analysis:'gpt-6.2-astra',scenario:'gpt-6.2-sol',
             teacher:'gpt-6.2-sol',judge:'gpt-6-luna'},
  };
  for (const role of ['analysis','scenario','teacher','judge']) {
    $('stage31-' + role + '-provider').addEventListener('change', () => {
      const provider = $('stage31-' + role + '-provider').value;
      $('stage31-' + role).value = stage31Defaults[provider][role];
      updateStage31Button();
    });
  }
  $('stage31-consent').addEventListener('change', updateStage31Button);
  $('stage31-teacher').addEventListener('input', updateStage31Button);
  $('stage31-judge').addEventListener('input', updateStage31Button);
  $('stage31-analysis').addEventListener('input', updateStage31Button);
  $('stage31-scenario').addEventListener('input', updateStage31Button);
  function stage31SetJob(id) {
    current.stage31.id = id;
    $('stage31-jobid').value = id;
    $('stage31-cancel').disabled = !id;
    $('stage31-resume').disabled = true;
    current.stage31.sourceHash = null;
    updateStage31Button();
  }
  function stage31RenderArtifact(artifact) {
    current.stage31.artifact = artifact;
    $('stage31-artifact-title').textContent = 'review ' + artifact.name + ' · SHA256 ' +
      artifact.sha256.slice(0, 16) + '…';
    $('stage31-artifact').textContent = JSON.stringify(artifact.data, null, 2);
    const warnings = artifact.name === 'dimensions' ?
      (artifact.data.review_warnings || []) : [];
    $('stage31-review-warnings').hidden = warnings.length === 0;
    $('stage31-review-warnings').textContent = warnings.length ?
      'Review warnings (non-blocking):\n' + warnings.join('\n') : '';
    $('stage31-edit').hidden = artifact.name !== 'dimensions';
    $('stage31-edit-panel').hidden = true;
    $('stage31-artifact').hidden = false;
    $('stage31-approve').disabled = false;
    $('stage31-review').hidden = false;
  }
  async function stage31Observe() {
    const currentJob = current.stage31;
    if (!currentJob.id || currentJob.polling) return;
    currentJob.polling = true;
    try {
      for (let i = 0; i < 1200; i++) {
        if (!currentJob.id) return; // User cancelled from this tab.
        const job = await readJson(await fetch('/v1/stage31-jobs/' + currentJob.id,
          {cache: 'no-store'}));
        const usage = job.usage || {};
        currentJob.sourceHash = job.source_sha256;
        $('stage31-resume').disabled = !job.resumable;
        stage31Status('job ' + currentJob.id.slice(0, 8) +
          ' · ' + job.phase + ' · ' + job.status +
          ' · calls: ' + (usage.calls ?? '?') + '/' + job.max_api_calls +
          ' · reported tokens: ' + (usage.reported_tokens ?? '?') + '/' + job.max_total_tokens +
          ' · scenarios accepted: ' + (job.accepted_scenarios ?? '?') + '/' + job.count +
          ' · ' + Object.entries(usage.by_model || {}).map(([model, totals]) =>
            model + ': ' + totals.calls + ' calls').join(', '));
        if (job.status === 'failed' || job.status === 'interrupted') {
          $('stage31-cancel').disabled = true;
          const detail = (job.error || 'Stage 3.1 job stopped.') +
            ' ' + (job.accepted_scenarios ?? 0) + ' scenarios saved. ' +
            'Review diagnostics, then click Resume with renewed API consent; no calls restart automatically.';
          stage31Status(detail);
          setError('input-error', detail);
          return;
        }
        if (job.status === 'cancelled') {
          $('stage31-cancel').disabled = true;
          $('stage31-resume').disabled = true;
          stage31Status('Job cancelled; it cannot resume.');
          return;
        }
        if (job.status === 'awaiting_plan_approval' ||
            job.status === 'awaiting_dimensions_approval' ||
            job.status === 'awaiting_scenarios_approval') {
          const name = job.status === 'awaiting_plan_approval' ? 'plan' :
            job.status === 'awaiting_dimensions_approval' ? 'dimensions' : 'scenarios';
          const artifact = await readJson(await fetch('/v1/stage31-jobs/' + currentJob.id +
            '/artifacts/' + name, {cache:'no-store'}));
          stage31RenderArtifact(artifact);
          return;
        }
        if (job.status === 'completed') {
          $('stage31-cancel').disabled = true;
          $('stage31-resume').disabled = true;
          $('stage31-review').hidden = true;
          const screened = await readJson(await fetch('/v1/stage31-jobs/' +
            currentJob.id + '/candidates', {cache:'no-store'}));
          currentJob.screened = screened.rows;
          installCandidates(screened.rows);
          $('stage31-download').disabled = false;
          const audit = await readJson(await fetch('/v1/stage31-jobs/' +
            currentJob.id + '/artifacts/audit', {cache:'no-store'}));
          currentJob.audit = audit.data;
          $('stage31-audit-download').disabled = false;
          stage31Status(screened.rows.length + ' screened candidates imported into data/ · human review required');
          location.hash = '#review';
          return;
        }
        await wait(1500);
      }
      throw new Error('Polling window expired. Reconnect using the job ID without restarting the job.');
    } catch (error) {
      stage31Status('Stage 3.1: ' + error.message);
      setError('input-error', error.message);
    } finally {
      currentJob.polling = false;
    }
  }
  $('start-stage31').addEventListener('click', async () => {
    if ($('start-stage31').disabled) return;
    setError('input-error', '');
    try {
      const body = {
        source: $('source-editor').value, kind: current.kind,
        analysis_model: $('stage31-analysis').value.trim(),
        scenario_model: $('stage31-scenario').value.trim(),
        teacher_model: $('stage31-teacher').value.trim(),
        judge_model: $('stage31-judge').value.trim(),
        analysis_provider: $('stage31-analysis-provider').value,
        scenario_provider: $('stage31-scenario-provider').value,
        teacher_provider: $('stage31-teacher-provider').value,
        judge_provider: $('stage31-judge-provider').value,
        api_keys: {
          ...( $('stage31-openai-key').value.trim() ? {openai:$('stage31-openai-key').value.trim()} : {} ),
          ...( $('stage31-deepseek-key').value.trim() ? {deepseek:$('stage31-deepseek-key').value.trim()} : {} )
        },
        reasoning_effort: $('stage31-effort').value,
        count: Number($('stage31-count').value),
        max_api_calls: Number($('stage31-calls').value),
        max_total_tokens: Number($('stage31-tokens').value),
        analysis_max_output_tokens: Number($('stage31-analysis-output').value),
        acknowledge_api_billing: $('stage31-consent').checked,
        ...(current.stage31.existingPlanText ?
          {existing_plan_text: current.stage31.existingPlanText} : {})
      };
      // The user must explicitly click; no automatic requests or auto-approval.
      const job = await readJson(await fetch('/v1/stage31-jobs', {
        method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body)
      }));
      // No localStorage/sessionStorage; remove visible key strings after the
      // server accepted the job. The server holds credentials in memory only.
      $('stage31-openai-key').value = '';
      $('stage31-deepseek-key').value = '';
      body.api_keys = {};
      stage31SetJob(job.job_id);
      stage31Observe();
    } catch (error) {
      setError('input-error', error.message);
      stage31Status(error.message);
    }
  });
  $('stage31-resume').addEventListener('click', async () => {
    const id = current.stage31.id;
    if (!IS_LOCAL || !id || !current.stage31.sourceHash) return;
    if (!$('stage31-consent').checked) {
      setError('input-error', 'Renewed API billing consent is required for recovery.');
      return;
    }
    $('stage31-resume').disabled = true;
    try {
      const api_keys = {
        ...($('stage31-openai-key').value.trim() ?
          {openai:$('stage31-openai-key').value.trim()} : {}),
        ...($('stage31-deepseek-key').value.trim() ?
          {deepseek:$('stage31-deepseek-key').value.trim()} : {}),
      };
      await readJson(await fetch('/v1/stage31-jobs/' + id + '/resume', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body:JSON.stringify({
          acknowledge_api_billing:true,
          source_sha256:current.stage31.sourceHash,
          api_keys,
        }),
      }));
      $('stage31-openai-key').value = '';
      $('stage31-deepseek-key').value = '';
      setError('input-error', '');
      stage31Status('Recovery authorized. Checking the saved checkpoint.');
      stage31Observe();
    } catch (error) {
      $('stage31-resume').disabled = false;
      setError('input-error', error.message);
      stage31Status(error.message);
    }
  });
  $('stage31-edit').addEventListener('click', () => {
    const artifact = current.stage31.artifact;
    if (!artifact || artifact.name !== 'dimensions') return;
    $('stage31-edit-json').value = JSON.stringify(artifact.data, null, 2);
    $('stage31-artifact').hidden = true;
    $('stage31-edit-panel').hidden = false;
    $('stage31-approve').disabled = true;
  });
  $('stage31-cancel-edit').addEventListener('click', () => {
    $('stage31-edit-panel').hidden = true;
    $('stage31-artifact').hidden = false;
    $('stage31-approve').disabled = false;
  });
  $('stage31-save-edit').addEventListener('click', async () => {
    const artifact = current.stage31.artifact;
    if (!artifact || artifact.name !== 'dimensions') return;
    $('stage31-save-edit').disabled = true;
    try {
      const edited = JSON.parse($('stage31-edit-json').value);
      const saved = await readJson(await fetch(
        '/v1/stage31-jobs/' + current.stage31.id + '/dimensions', {
          method:'POST', headers:{'Content-Type':'application/json'},
          body:JSON.stringify({sha256: artifact.sha256, data:edited})
        }));
      stage31RenderArtifact(saved);
      setError('input-error', '');
    } catch (error) {
      setError('input-error', error.message);
    } finally {
      $('stage31-save-edit').disabled = false;
    }
  });
  $('stage31-approve').addEventListener('click', async () => {
    const job = current.stage31, artifact = job.artifact;
    if (!job.id || !artifact) return;
    $('stage31-approve').disabled = true;
    try {
      await readJson(await fetch('/v1/stage31-jobs/' + job.id + '/approve', {
        method:'POST', headers:{'Content-Type':'application/json'},
        body: JSON.stringify({phase: artifact.name, sha256: artifact.sha256, confirm: true})
      }));
      job.artifact = null;
      $('stage31-review').hidden = true;
      stage31Observe();
    } catch (error) {
      $('stage31-approve').disabled = false;
      setError('input-error', error.message);
    }
  });
  $('stage31-cancel').addEventListener('click', async () => {
    const id = current.stage31.id;
    if (!id) return;
    $('stage31-cancel').disabled = true;
    try {
      await readJson(await fetch('/v1/stage31-jobs/' + id + '/cancel', {
        method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}'
      }));
      $('stage31-review').hidden = true;
      stage31Status('Job cancelled. Already-sent API requests may still be billed.');
      current.stage31.id = null;
      updateStage31Button();
    } catch (error) {
      stage31Status(error.message);
      $('stage31-cancel').disabled = false;
    }
  });
  $('stage31-reconnect').addEventListener('click', () => {
    if (!IS_LOCAL) { stage31Status('Stage 3.1 jobs require the localhost server.'); return; }
    const id = $('stage31-jobid').value.trim();
    if (!/^[0-9a-f]{32}$/.test(id)) {
      setError('input-error', 'Enter the full 32-character Stage 3.1 job ID.');
      return;
    }
    stage31SetJob(id);
    stage31Observe();
  });
  $('stage31-download').addEventListener('click', () => {
    if (current.stage31.screened.length) {
      downloadFile('screened.jsonl', current.stage31.screened.map(x => JSON.stringify(x)).join('\n') + '\n',
        'application/x-ndjson');
    }
  });
  $('stage31-audit-download').addEventListener('click', () => {
    if (current.stage31.audit) {
      downloadFile('audit.json', JSON.stringify(current.stage31.audit, null, 2) + '\n', 'application/json');
    }
  });

  function meaningfulReviewNote(note) {
    if (typeof note !== 'string' || note.trim().length < 16) return false;
    const chars = [...note.toLocaleLowerCase()].filter(ch => /[\p{L}\p{N}]/u.test(ch));
    if (new Set(chars).size < 6) return false;
    const words = note.toLocaleLowerCase().match(/[\p{L}\p{N}_]+/gu) || [];
    return !(words.length > 1 && new Set(words).size === 1);
  }
  const verdict = (row) => row.human_review && meaningfulReviewNote(row.human_review.note);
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
    $('download-diagnostics').disabled = t.total === 0;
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
    if (row.verifier?.disposition) checks.push('Verifier disposition: ' + row.verifier.disposition + '.');
    if (Array.isArray(row.verifier?.violations) && row.verifier.violations.length) checks.push('Violations: ' + row.verifier.violations.join('; '));
    if (Array.isArray(row.verifier?.diagnostic_findings)) {
      for (const issue of row.verifier.diagnostic_findings) {
        checks.push(String(issue.severity || 'ungraded') + ' ' +
          String(issue.kind || 'issue') + ': ' + String(issue.evidence || '') +
          ' Suggested: ' + String(issue.recommendation || ''));
      }
    }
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
        try { return JSON.parse(line); }
        catch (_) { throw new Error('Invalid JSONL on line ' + (index+1)); }
      });
      installCandidates(rows);
    } catch (error) { setError('review-error',error.message || 'Could not import candidate file.'); }
  });
  function installCandidates(rows) {
    if (!Array.isArray(rows) || !rows.length || rows.length > MAX_EXAMPLES) {
      throw new Error('Import 1–250 example records per review session.');
    }
    const cleaned = rows.map((obj, index) => {
      if (!obj || typeof obj !== 'object' || Array.isArray(obj) ||
          typeof obj.prompt !== 'string' || !obj.prompt.trim() ||
          typeof obj.response !== 'string' || !obj.response.trim()) {
        throw new Error(`Example ${index+1} must have nonempty prompt and response strings.`);
      }
      if (obj.human_review && (typeof obj.human_review !== 'object' || Array.isArray(obj.human_review))) throw new Error(`Invalid human_review in example ${index+1}`);
      if (obj.human_review && 'note' in obj.human_review && typeof obj.human_review.note !== 'string') throw new Error(`Invalid review note in example ${index+1}`);
      if (obj.human_review?.approved === true &&
          !meaningfulReviewNote(obj.human_review?.note)) {
        throw new Error(`Example ${index+1} has a placeholder or missing review rationale; reset its approval before importing.`);
      }
      if (obj.human_review?.approved === true &&
          (obj.verifier?.passed !== true || obj.quality_screen?.passed === false)) {
        throw new Error(`Example ${index+1} is marked approved despite a missing/failed verifier or failed quality screen.`);
      }
      return { ...obj, id: obj.id ?? `candidate-${index+1}`,
        human_review: {approved: obj.human_review?.approved === true, note: obj.human_review?.note || ''}};
    });
    const ids = cleaned.map((r) => String(r.id));
    if (new Set(ids).size !== ids.length) throw new Error('Duplicate example IDs; import rejected.');
    current.records = cleaned;
    current.selected = 0;
    $('review-empty').hidden = true;
    $('review-workspace').hidden = false;
    renderReview();
  }
  function decide(approved) {
    const row = current.records[current.selected];
    if (!row) return;
    if (approved && isFlagged(row)) { setError('review-error','This record lacks a passing verifier or failed the quality screen.'); return; }
    const note = $('review-note').value.trim();
    if (!meaningfulReviewNote(note)) { setError('review-error','Write a specific rationale (at least 16 characters); repeated characters or placeholder text are not accepted.'); $('review-note').focus(); return; }
    setError('review-error','');
    row.human_review = {approved, note};
    if (current.selected < current.records.length - 1) current.selected++;
    renderReview();
  }
  $('approve-candidate').addEventListener('click', () => decide(true));
  $('reject-candidate').addEventListener('click', () => decide(false));
  $('download-diagnostics').addEventListener('click', () => {
    if (!current.records.length) return;
    // This is a diagnostic snapshot, not a reviewed training artifact. Drop
    // any in-progress/previous human decisions so nobody can confuse a quick
    // debugging export with individual training-data approval.
    const rows = current.records.map(row => ({
      ...row,
      human_review: {approved:false, note:''},
      diagnostic_export: {status:'unreviewed_for_debugging_only'}
    }));
    downloadFile('stage31-diagnostic.jsonl',
      rows.map(row => JSON.stringify(row)).join('\n') + '\n',
      'application/x-ndjson');
  });
  $('download-reviewed').addEventListener('click', () => {
    const t = reviewTotals();
    if (t.total && t.reviewed === t.total) downloadFile('review.jsonl', current.records.map((row) => JSON.stringify(row)).join('\n')+'\n', 'application/x-ndjson');
  });
})();
