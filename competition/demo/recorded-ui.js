/* Read-only rendering of independently reviewed raw DEV traces. No fetch/model calls. */
(() => {
  'use strict';
  const replay = window.ledgerPeRecorded;
  if (!replay || replay.schema !== 1 || replay.kind !== 'reviewed_recorded_development_run' ||
      replay.verified !== true || replay.examples.length !== 3 ||
      JSON.stringify(replay.roles) !== JSON.stringify(['base', 'current', 'candidate'])) return;
  const byId = id => document.getElementById(id);
  const root = byId('recordedPanel');
  root.tabIndex = -1;
  const labels = {onramp:'On-ramp', offramp:'Off-ramp', swap:'Swap'};
  const number = value => Number.isSafeInteger(value) ? new Intl.NumberFormat('en-US').format(value) : String(value);
  let exampleIndex = 0, role = 'base', shown = 0;
  function node(tag, text, className) {
    const item = document.createElement(tag);
    if (text !== undefined) item.textContent = text;
    if (className) item.className = className;
    return item;
  }
  function details(parent, title, value) {
    const block = node('details');
    block.append(node('summary', title), node('pre', typeof value === 'string' ? value : JSON.stringify(value, null, 2)));
    parent.append(block);
    return block;
  }
  function button(text, active, callback) {
    const item = node('button', text, 'replay-choice');
    item.setAttribute('aria-pressed', String(active));
    item.onclick = callback;
    return item;
  }
  function arithmeticFlag(leg, claims) {
    if (!claims.length) return ['unchecked', 'Arithmetic not checked: no model balance reported.'];
    if (claims.length !== 1) return ['unchecked', 'Arithmetic not checked: duplicate model balances for this leg.'];
    if (![leg.amount_minor, leg.fee_minor].every(Number.isSafeInteger)) {
      return ['unchecked', 'Arithmetic not checked: contract amounts exceed exact display precision.'];
    }
    const claim = claims[0];
    if (![claim.confirmed_minor, claim.remaining_minor].every(value => typeof value === 'string' && value.trim() === value && /^(0|[1-9]\d*)$/.test(value))) {
      return ['unchecked', 'Arithmetic not checked: exact nonnegative model integer strings are unavailable.'];
    }
    const total = BigInt(claim.confirmed_minor) + BigInt(claim.remaining_minor);
    const net = BigInt(leg.amount_minor) - BigInt(leg.fee_minor);
    return total === net
      ? ['consistent', 'Arithmetic only: reported amounts sum to contract net.']
      : ['inconsistent', 'Arithmetic only: model amounts do not sum to contract net ('+total.toString()+' reported; '+net.toString()+' contract).'];
  }
  function mode(recorded) {
    root.hidden = !recorded;
    byId('workspace').hidden = recorded;
    byId('skip').href = recorded ? '#recordedPanel' : '#workspace';
    byId('rulesMode').setAttribute('aria-pressed', String(!recorded));
    byId('recordedMode').setAttribute('aria-pressed', String(recorded));
    byId('announcement').textContent = recorded ? 'Recorded development run selected. No live model is running.' : 'Rules tour selected.';
    const note = document.querySelector('.hero-note');
    note.replaceChildren(node('strong', recorded ? '3 preregistered DEV examples' : '3 training examples'), node('br'), node('span', 'Local data / No external calls'));
  }
  byId('modePicker').hidden = false;
  byId('rulesMode').onclick = () => mode(false);
  byId('recordedMode').onclick = () => mode(true);
  function render() {
    const example = replay.examples[exampleIndex], record = example.roles[role], c = example.case;
    root.replaceChildren();
    const notice = node('div', undefined, 'recorded-notice');
    const synthetic = replay.provenance.synthetic_unit_fixture === true;
    notice.append(node('strong', synthetic ? 'Synthetic UI test fixture' : 'Recorded development run'), node('span', synthetic ? 'Synthetic data exercises the replay interface; not a live model or an actual product result. No actual DEV output is loaded in this test.' : 'Actual saved requests and responses, not a live model or production integration. These DEV examples are not an independent test. Failures and incorrect model claims are retained.'));
    root.append(notice);
    const cases = node('div', undefined, 'replay-pickers');
    cases.setAttribute('aria-label', 'Recorded incident flow');
    replay.examples.forEach((item, index) => cases.append(button(labels[item.case.flow], index === exampleIndex, () => {
      exampleIndex = index; shown = 0; render();
      root.querySelectorAll('[aria-label="Recorded incident flow"] button')[index].focus();
    })));
    root.append(cases);
    const roles = node('div', undefined, 'replay-pickers');
    roles.setAttribute('aria-label', 'Recorded model role');
    replay.roles.forEach((name, index) => roles.append(button(name[0].toUpperCase()+name.slice(1), name === role, () => {
      role = name; shown = 0; render();
      root.querySelectorAll('[aria-label="Recorded model role"] button')[index].focus();
    })));
    root.append(roles);
    const controls = node('div', undefined, 'replay-controls');
    const next = node('button', shown === record.steps.length ? 'End of recorded trace' : 'Reveal next recorded turn →', 'primary');
    next.id = 'replayNext'; next.disabled = shown === record.steps.length;
    next.onclick = () => { shown++; render(); const target = byId('replayNext'); (target.disabled ? byId('replayReset') : target).focus(); };
    const reset = node('button', 'Reset replay', 'reset'); reset.id = 'replayReset';
    reset.onclick = () => { shown = 0; render(); byId('replayReset').focus(); };
    controls.append(next, reset, node('p', shown+' / '+record.steps.length+' recorded turns revealed · seed '+replay.provenance.seed));
    root.append(controls);
    const grid = node('div', undefined, 'replay-grid'); root.append(grid);
    const left = node('section', undefined, 'panel'), right = node('section', undefined, 'panel'); grid.append(left, right);
    const heading = node('div', undefined, 'panel-head'); heading.append(node('h2', labels[c.flow]+' · Recorded evidence')); left.append(heading);
    const evidenceSection = node('div', undefined, 'replay-section'); left.append(evidenceSection);
    evidenceSection.append(node('p', 'Case '+c.case_id), node('p', 'Order '+c.order_id));
    details(evidenceSection, 'Original disclosed case', c);
    const evidence = new Map(c.initial_evidence.map(item => [item.evidence_id, item]));
    let diagnosis = null, finishRaw = null;
    record.steps.slice(0, shown).forEach(stage => {
      stage.observations.forEach(observation => observation.evidence.forEach(item => evidence.set(item.evidence_id, item)));
      if (stage.diagnosis) { diagnosis = stage.diagnosis; finishRaw = stage.request.response; }
    });
    evidenceSection.append(node('h3', 'Observed evidence · '+evidence.size));
    const evidenceNodes = new Map();
    evidence.forEach((item, id) => {
      const card = node('article', undefined, 'replay-evidence'); card.tabIndex = -1;
      card.append(node('strong', item.source+' · '+id), node('p', 'Record '+item.record_id));
      const full = details(card, 'Inspect original record', item);
      evidenceSection.append(card); evidenceNodes.set(id, {card, full});
    });
    const traceSection = node('div', undefined, 'replay-section'); left.append(traceSection);
    traceSection.append(node('h3', 'Recorded turns'));
    if (!shown) traceSection.append(node('p', 'Reveal a turn to inspect the exact request, raw response and lookup observation.'));
    record.steps.slice(0, shown).forEach((stage, index) => {
      const turn = node('div'); turn.append(node('h3', 'Turn '+(index+1)+' · request '+stage.request.request_index));
      details(turn, 'Exact request messages and parameters', stage.request);
      turn.append(node('p', 'Raw model response'), node('pre', stage.request.response === null ? '(No text response recorded)' : stage.request.response, 'replay-raw'));
      if (stage.observations.length) details(turn, 'Actual lookup observation', stage.observations);
      if (stage.failure) turn.append(node('div', 'Recorded failure: '+stage.failure.kind, 'replay-audit failed'));
      turn.append(node('p', stage.lookups_used+' lookups used / '+c.lookup_budget+' · '+stage.budget_violations+' budget violations'));
      traceSection.append(turn);
    });
    const result = node('div', undefined, 'replay-section'); right.append(result);
    result.append(node('h3', 'Model-reported conclusion'));
    result.append(node('p', 'Alias: '+replay.provenance.sources[role].served_alias));
    result.append(node('div', diagnosis ? diagnosis.disposition : 'No parsed finish action revealed', 'status'));
    if (diagnosis) {
      result.append(node('p', diagnosis.rationale), node('p', 'Model next action: '+diagnosis.next_action));
      details(result, 'Original finish action JSON', finishRaw);
    }
    result.append(node('h3', 'Per-leg model-reported balances'));
    result.append(node('p', 'Integer asset minor units. Model claims below are not corrected or endorsed.'));
    result.append(node('p', 'Arithmetic flags check confirmed + remaining = gross − fee only. They do not establish evidence support or model accuracy.'));
    c.legs.forEach(leg => {
      const claims = diagnosis ? diagnosis.settlements.filter(item => item.leg_id === leg.leg_id) : [];
      const balance = claims[0];
      result.append(node('div', leg.leg_id+' · '+leg.asset+' / '+leg.network, 'replay-leg-label'));
      const amounts = node('div', undefined, 'replay-amount');
      [['Contract net', leg.amount_minor-leg.fee_minor], ['Model confirmed', balance ? balance.confirmed_minor : 'Not reported'], ['Model remaining', balance ? balance.remaining_minor : 'Not reported']].forEach(([label, value]) => {
        const item = node('div', label); item.append(node('b', number(value))); amounts.append(item);
      });
      result.append(amounts, node('p', number(leg.amount_minor)+' gross − '+number(leg.fee_minor)+' fee'));
      const [arithmeticStatus, arithmeticMessage] = arithmeticFlag(leg, claims);
      const flag = node(arithmeticStatus === 'unchecked' ? 'p' : 'div', arithmeticMessage,
        'replay-arithmetic'+(arithmeticStatus === 'unchecked' ? '' : ' replay-audit'+(arithmeticStatus === 'inconsistent' ? ' failed' : '')));
      flag.dataset.arithmetic = arithmeticStatus;
      result.append(flag);
    });
    if (diagnosis) {
      const knownLegs = new Set(c.legs.map(leg => leg.leg_id));
      const claims = diagnosis.settlements;
      const unmatched = claims.filter(claim => !knownLegs.has(claim.leg_id) || claims.filter(other => other.leg_id === claim.leg_id).length > 1);
      if (unmatched.length) {
        const unsupported = node('div', undefined, 'replay-audit failed');
        unsupported.append(node('strong', 'Unsupported / unmatched or duplicate leg claims'));
        unmatched.forEach(claim => unsupported.append(node('p', claim.leg_id+' · model confirmed '+claim.confirmed_minor+' · model remaining '+claim.remaining_minor)));
        result.append(unsupported);
      }
    }
    result.append(node('h3', 'Model citations'));
    if (!diagnosis || !diagnosis.evidence_ids.length) result.append(node('p', 'No citations in a revealed parsed finish action.'));
    if (diagnosis) diagnosis.evidence_ids.forEach(id => {
      const target = evidenceNodes.get(id);
      if (!target) { result.append(node('span', 'Unverified / not observed: '+id, 'replay-unverified')); return; }
      const cite = node('button', id, 'cite replay-citation');
      cite.onclick = () => { target.full.open = true; target.card.focus(); target.card.scrollIntoView({block:'nearest'}); };
      result.append(cite);
    });
    result.append(node('h3', 'Canonical audit'));
    if (shown !== record.steps.length) result.append(node('p', 'Reveal the full recorded trace to inspect its final audit.'));
    else {
      const audit = record.audit;
      const message = audit.completed ? (audit.task_success ? 'Passed the fixed canonical rubric' : 'Completed, but failed the fixed canonical rubric') : 'Incomplete investigation · '+(audit.failure ? audit.failure.kind : 'No finish');
      result.append(node('div', message, 'replay-audit'+(audit.task_success ? '' : ' failed')));
      details(result, 'Original canonical audit fields', audit);
    }
    const provenance = node('details', undefined, 'replay-provenance');
    provenance.append(node('summary', 'Sample rule and source / weight / report provenance'), node('p', replay.criterion), node('pre', JSON.stringify(replay.provenance, null, 2)));
    root.append(provenance);
  }
  render();
})();
