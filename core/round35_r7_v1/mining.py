"""Bounded, auditable generation of private date-level research candidates."""
from hashlib import sha256

import numpy as np
import pandas as pd

from coalpha.factor import Factor, Sandbox
from coalpha.llm import settings
from coalpha.prompts import parse_json
from coalpha.routing import FAMILIES, SYSTEM, definition, formula_id, mask_missing, prompt, verified_values
from coalpha.state import Blocked
from core.round27.io import write_json, write_parquet, write_text
from core.round30_r7_v1.baseline import read
from core.round34_r7_v1 import history

from . import router
from .contract import DEVELOPMENT, MAX_API_ATTEMPTS, MAX_FORMULAS, ORACLE_FLOOR, PILOT

ROLE = 'round35_state'
MODEL = 'deepseek-v4-pro'


class AttemptLimit:
    def __init__(self, ledger):
        self.ledger = ledger

    def __getattr__(self, name):
        return getattr(self.ledger, name)

    def start(self, role, key, reservation, concurrency):
        if self.ledger.summary()[role]['calls'] >= MAX_API_ATTEMPTS:
            raise Blocked('REQUEST_LIMIT', 'The fixed transport-attempt limit has been reached')
        return self.ledger.start(role, key, reservation, concurrency)


def _novelty(memory, spec, series, state, prior):
    historical = history.duplicate(memory, spec)
    if historical:
        return historical, {}
    other = [key for key, fields in FAMILIES.items() if set(spec.fields).issubset(fields)]
    if not other:
        return 'Input family is not recognized', {}
    joined = state.merge(series, on='date', how='inner', validate='one_to_one')
    earlier = history.normalize(spec.mechanism)
    if len(earlier) < 8:
        return 'An explicit mechanism is required', {}
    checks = {column: joined[['value', column]] for column in
              ('recent_edge', 'recent_sign', 'trend20', 'volatility20', 'ecology20')}
    for row in prior:
        path = row.get('values_path')
        if row.get('ast_hash') == spec.ast_hash:
            return 'An earlier candidate has the same normalized AST', {}
        if path:
            prev = pd.read_parquet(path)
            checks[row['factor_id']] = series.merge(prev, on='date', validate='one_to_one',
                                                    suffixes=('', '_old'))[['value', 'value_old']]
    correlations = {}
    for key, panel in checks.items():
        clean = panel.dropna()
        if len(clean) >= 120:
            rho = clean.iloc[:, 0].corr(clean.iloc[:, 1], method='spearman')
            if np.isfinite(rho):
                correlations[key] = float(rho)
    duplicates = [key for key, corr in correlations.items() if abs(corr) >= .95]
    return ('Equivalent on the development dates: ' + ', '.join(duplicates) if duplicates else None), correlations


def _history(repo, root):
    target = root / 'audit/novelty_history.json'
    if target.is_file():
        return read(target)
    snapshot = history.evidence(repo, repo.parents[1], target)
    # Reviewed mechanisms with no one-for-one counterpart in the original stock-factor archive.
    snapshot['state_comparators'] = {
        'Round4': ['first-board advancement', 'auction breadth', 'gap median', 'breadth'],
        'Round17': ['matured opportunity success rates', 'size-group prior', 'stock prior'],
        'Round34': ['allocation timing', 'rank margin', 'raw OHLCV features'],
    }
    write_json(target, snapshot)
    return snapshot


def registry(root, entries):
    data = [{k: v for k, v in item.items() if k not in ('definition', 'private_response', 'values_path')}
            for item in entries]
    table = pd.DataFrame(data, columns=['slot', 'attempt', 'family', 'factor_id', 'status', 'reason',
                                      'ast_hash', 'source_sha256', 'historical_warmup', 'fields', 'levels',
                                      'clock', 'development_gate', 'dev_excess_cny'])
    write_text(root / 'state_factor_registry.csv', table.to_csv(index=False))
    write_text(root / 'novelty_audit.csv', pd.DataFrame([
        {k: x.get(k) for k in ('slot', 'attempt', 'family', 'factor_id', 'status', 'reason', 'correlations')}
        for x in entries]).to_csv(index=False))


def _capture(root, client, family, slot, attempt, feedback, repair):
    path = root / 'private/generation' / f'{slot:02d}-{attempt}.json'
    if path.is_file():
        return read(path)
    outcome, receipt = client.chat(SYSTEM, prompt(family, feedback, repair),
                                   ['head_pool_routing_v1', family, slot, attempt],
                                   temperature=.35, max_tokens=min(4096, client.config.generation_max_tokens),
                                   json_mode=True)
    if receipt.get('model', '').lower() != MODEL or not receipt.get('response_id'):
        raise Blocked('BLOCKED_API_IDENTITY', 'The generation response did not verify the requested model and response ID')
    record = {'complete': outcome['complete'], 'response': outcome['text'], 'receipt': receipt}
    write_json(path, record)
    return record


def _trial(root, sandbox, client, family, slot, feedback, entries, state, memory):
    repair = None
    for attempt in range(2):
        received = _capture(root, client, family, slot, attempt, feedback, repair)
        record = {'slot': slot, 'attempt': attempt, 'family': family, 'status': 'GENERATED',
                  'levels': ['VI', 'III'] if family == 'payoff_location' else ['VI', 'IV'],
                  'private_response': f'{slot:02d}-{attempt}.json'}
        entries.append(record)
        try:
            if not received['complete']:
                raise ValueError('Incomplete generation')
            candidate = parse_json(received['response'])
            spec = definition(candidate, family)
            key = formula_id(spec, family)
            record |= {'factor_id': key, 'definition': spec.registered(), 'ast_hash': spec.ast_hash,
                       'source_sha256': sha256(spec.code.encode()).hexdigest(),
                       'fields': list(spec.fields), 'historical_warmup': spec.window, 'status': 'STATIC_VALID',
                       'clock': 'PREVIOUS_CONFIRMED_CLOSE'}
            values, coverage = verified_values(sandbox, spec, state[['date', *spec.fields]])
            novelty, correlations = _novelty(memory, spec, values, state, entries[:-1])
            record['correlations'] = correlations
            if novelty:
                record |= {'status': 'DUPLICATE', 'reason': novelty}
                return None
            output = root / 'private/generation' / f'{key}-development.parquet'
            write_parquet(output, values)
            record |= {'status': 'NUMERIC_PIT_VALID', 'values_path': str(output), 'coverage': coverage}
            return key, values
        except (ValueError, TypeError, KeyError, SyntaxError, AssertionError, ArithmeticError) as error:
            reason = str(error).splitlines()[0][:200] if str(error) else type(error).__name__
            record |= {'status': 'REJECTED_STATIC' if record['status'] == 'GENERATED' else 'REJECTED_NUMERIC_PIT',
                       'reason': reason}
            repair = {'previous_definition': record.get('definition'), 'reason': reason}
        finally:
            write_json(root / 'private/state_trials.json', entries)
    return None


def mine(repo, root, framework, replay, common, proxy):
    dev = replay.state.loc[replay.state.date.between(*DEVELOPMENT)]
    memory = _history(repo, root)
    sandbox = Sandbox(framework)
    entries, outcomes, development_nav = [], {}, []
    api = root / 'audit/api_summary.json'
    if not proxy['proxy_pass']:
        write_json(api, {'status': 'SKIPPED_PROXY_GATE', 'calls': 0})
        registry(root, entries)
        return entries, outcomes, 'PROXY_UNVERIFIED'
    try:
        sandbox.probe()
        client = settings(framework, ROLE, discover=False, role_cap=('COALPHA_R35_BUDGET_CNY', 20))
        if client.config.model.lower() != MODEL:
            raise Blocked('BLOCKED_API_IDENTITY', 'Configure the requested text model in the private gateway settings')
        client.ledger = AttemptLimit(client.ledger)
    except Blocked as exc:
        write_json(api, {'status': exc.status, 'reason': exc.reason, 'calls': 0})
        registry(root, entries)
        return entries, outcomes, exc.status
    try:
        state = 'PILOT_REJECTED'
        for slot in range(MAX_FORMULAS):
            family = tuple(FAMILIES)[slot % len(FAMILIES)]
            feedback = [{'status': row['status'], 'family': row['family'],
                         'outcome': 'passed development comparison' if row.get('dev_pass') else 'unqualified'}
                        for row in entries if row['family'] == family]
            trial = _trial(root, sandbox, client, family, slot, feedback, entries, dev, memory)
            candidate_pass = False
            if trial:
                key, values = trial
                passed, rows = router.screen(replay, {key: values}, common, development=True)
                development_nav.extend(row for row in rows if row['code'].startswith(key))
                active = entries[-1]
                actual_delta = next(row['delta_vs_controls'] for row in rows if row['code'].startswith(key))
                active |= {'status': 'DEV_EVALUATED', 'dev_pass': key in passed, 'dev_excess_cny': actual_delta,
                           'development_gate': 'PASS' if key in passed else 'BELOW_COMPARATOR'}
                candidate_pass = key in passed
                if candidate_pass:
                    outcomes[key] = active
                write_json(root / 'private/state_trials.json', entries)
                write_text(root / 'development_factor_accounts.csv', pd.DataFrame(development_nav).to_csv(index=False))
            if slot == 0 and not (candidate_pass and proxy['oracle_supports_expansion']):
                state = 'NO_PILOT_INCREMENT' if not candidate_pass else 'NO_MEANINGFUL_ORACLE_SPACE'
                break
            state = 'DEVELOPMENT_COMPLETE'
    except Blocked as exc:
        state = exc.status
        write_json(root / 'audit/api_error.json', {'status': exc.status, 'reason': exc.reason})
    registry(root, entries)
    write_json(api, {'status': state, 'model': MODEL, 'calls': client.ledger.summary()[ROLE],
                     'generated': len(entries), 'logical_candidates_max': MAX_FORMULAS,
                     'transport_attempts_max': MAX_API_ATTEMPTS,
                     'response_receipts': [read(p)['receipt'] for p in sorted((root / 'private/generation').glob('*-?.json'))]})
    return entries, outcomes, state


def extend(root, framework, outcomes, state, last):
    sandbox = Sandbox(framework)
    result = {}
    for key, candidate in outcomes.items():
        spec = Factor.from_dict(candidate['definition'])
        panel = state.loc[state.date.le(last), ['date', *spec.fields]]
        computed = mask_missing(spec, panel, sandbox.compute(spec, panel))
        prefix = pd.read_parquet(candidate['values_path']).set_index('date').value
        extended = computed.set_index('date').value.reindex(prefix.index)
        if not np.allclose(prefix, extended, equal_nan=True, rtol=1e-8, atol=1e-10):
            raise ValueError(f'Decision-state historical prefix changed for {key}')
        result[key] = computed
    return result
