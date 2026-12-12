"""Orchestration and reproducible reporting for the Round35 research stages."""
import pandas as pd

from coalpha.state import freeze
from core.round27.io import write_json, write_text
from core.round30_r7_v1.baseline import read
from core.round30_r7_v1.contract import COSTS
from core.stock_readonly import sha256_file

from . import mining, pairs, router, states
from .contract import (DEVELOPMENT, E0, E1, EXTENSION, FRAMEWORK_V2, FREQUENCIES, HORIZON,
                       ORACLE_FLOOR, PILOT, REVIEW, S0, SELECTION, STAGES)


def _controls(state):
    return {f'control_{field}': state[['date', field]].rename(columns={field: 'value'})
            for field in states.CONTROL_FIELDS}


def _static_choice(replay):
    codes = {f'{expert}__fixed': replay.static(expert, 'fixed') for expert in (E0, E1)}
    stage = 'development_static'
    replay.books({stage: DEVELOPMENT}, codes)
    best = max((E0, E1), key=lambda key: router.results(replay.root, stage, f'{key}__fixed')['terminal_nav'])
    write_json(replay.root / 'audit/development_static.json', {'selected': best, 'bounds': DEVELOPMENT,
              'nav': {code: router.results(replay.root, stage, code)['terminal_nav'] for code in codes}})
    return best


def _static_results(root):
    rows = []
    for stage in STAGES:
        for fee in COSTS:
            for risk in ('fixed', 'top2'):
                for expert in (E0, E1):
                    code = f'{expert}__{risk}'
                    summary = router.results(root, stage, code, fee)
                    rows.append({'stage': stage, 'fee': fee, 'risk': risk, 'expert': expert,
                                 **{k: summary[k] for k in ('terminal_nav', 'max_dd', 'sharpe',
                                                            'turnover', 'trading_costs', 'rejected_orders')}})
    write_text(root / 'static_expert_comparison.csv', pd.DataFrame(rows).to_csv(index=False))


def _risk_reference(root):
    earlier = root.parent / 'round33_r7_v1'
    inherited = read(root / 'audit/inherited_data.json')
    previous = read(earlier / 'audit/inherited_data.json')
    if previous['data_version'] != inherited['data_version']:
        raise ValueError('Risk diagnostic reference has a different data version')
    codes = ('R32_E0_R7V1', 'R32_DIAG_CONST_HALF', 'R32_DIAG_ON_OFF_ONLY', 'R31_DIAG_E0_NO_CLEAN_RISK')
    rows = []
    for stage in STAGES:
        for code in codes:
            folder = earlier / stage / 'books' / S0 / code
            summary = read(folder / 'summary.json')
            nav_hash = sha256_file(folder / 'nav.parquet')
            if nav_hash != summary['books']['nav.parquet']['sha256']:
                raise ValueError(f'Risk-only reference changed: {code}')
            rows.append({'stage': stage, 'diagnostic': code, 'fee': S0, 'source_round': 33,
                         'nav_sha256': nav_hash, 'data_version': inherited['data_version'],
                         **{k: summary[k] for k in ('terminal_nav', 'max_dd', 'sharpe', 'turnover')}})
    write_text(root / 'risk_only_reference.csv', pd.DataFrame(rows).to_csv(index=False))


def _report(root, status, proxy, experiment, trials):
    frozen = read(root / 'audit/frozen_router.json')['formula_ids']
    audit = read(root / 'audit/router_verdict.json')
    api = read(root / 'audit/api_summary.json')
    calls = api.get('calls')
    count = calls if isinstance(calls, int) else calls['calls']
    pilot = root / 'development_factor_accounts.csv'
    detail = []
    if pilot.is_file():
        runs = pd.read_csv(pilot)
        for row in runs.itertuples(index=False):
            detail.append(f'- 先导 `{row.code}` 终值 {row.nav:,.2f} 元，较开发期最佳固定专家及简单对照'
                          f' {row.delta_vs_controls:+,.2f} 元，选择 E1 的日期数为 {row.e1_dates}。')
    lines = [
        '# Round35 前置因子池选择', '',
        'E0 为原 R7 Baseline V1。E1 只从 Five 删除大单净额占比并重训，Ten 使用原模型。'
        '两阶段沿用各自 30 万元初始资金、原交易规则和四档费用。', '',
        f'- E0 完成 8 项原生对账。逐项重训覆盖 27 个头／字段组合。',
        f"- 配对影子队列共 {proxy['pairs']} 个，{proxy['matured_pairs']} 个成熟。"
        f"开发期代理与原生静态账户的月差 Spearman 为 {proxy['reconciliation']['monthly_spearman']:.3f}。",
        f'- 生成阶段状态为 `{status}`，登记 {len(trials)} 个公式或修复版本，记录 {count} 次模型请求。',
        f'- 筛选后冻结 {len(frozen)} 个新状态公式。路由结论为 `{experiment}`，'
        f"四费档及对照共产生 {audit['rows']} 条比较记录。", *detail, '',
        '2018–2021 为开发，2022–2023 为筛选，2024–2025 为锁定后的历史复核，2026 截至 11 月 30 日为既有数据延伸复核。'
        '2026 数据只进入向前回放和事后诊断。', '',
        '日截面秩 IC 沿用至少三只股票的口径。Top2 和成交样本保留收益分布、覆盖率和样本数。', '',
        '[单因子年度](factor_head_year_metrics.csv) · [单因子月度](factor_head_month_metrics.csv)'
        ' · [消融账本](factor_head_ablation_returns.csv) · [配对标签](matured_pair_manifest.json)'
        ' · [27 项状态消融](factor_state_ablation.csv) · [两专家配对状态](expert_state_effects.csv)'
        ' · [频率结果](frequency_comparison.csv)'
        ' · [固定专家](static_expert_comparison.csv) · [纯风险历史对照](risk_only_reference.csv)'
        ' · [路由决策](router_decisions.csv)',
    ]
    write_text(root / 'REPORT.md', '\n'.join(lines) + '\n')
    write_text(root / 'REPRODUCE.md', f'''# Round35 复现入口

在 Quant Round 的 `round35_r7_v1_regime` 检出中运行
`PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 scripts/run_round35_r7_v1.py --stage all --workers 22 --resume`。

日期级因子代码来自 CoAlpha `因子_v2` 提交 `{FRAMEWORK_V2}`，在 CoAlpha 的 `.local/public-factor-v2` 独立检出使用。密钥从原私有配置读取。

原输入以 Round34 审计哈希校验。顺序为 `baseline`、`ablations`、`diagnostics`、`pairs`、`mine`、`evaluate`。
生成请求使用私有回执按原逻辑请求恢复。所有实际候选保存原生成记录，原生账本来自 Stock 执行器。
''')
    write_json(root / 'audit/run_summary.json', {'mining': status, 'verdict': experiment,
                                                'frozen': frozen, 'review': REVIEW, 'extension': EXTENSION})


def run(repo, root, framework, args):
    freeze(root / 'audit/round35_protocol.json', {
        'development': DEVELOPMENT, 'pilot': PILOT, 'selection': SELECTION, 'review': REVIEW, 'extension': EXTENSION,
        'frequencies': FREQUENCIES, 'primary': 'monthly', 'horizon': HORIZON, 'oracle_floor': ORACLE_FLOOR,
        'fixed_experts': (E0, E1), 'budget_scope': 'reuse existing authorized credential and spending policy',
    })
    if not (root / 'audit/ablations_complete.json').exists():
        raise FileNotFoundError('Complete the native ablation and fixed E1 books first')
    pair = pairs.run(root, args.workers)
    if args.stage == 'pairs':
        return
    state = states.run(root)
    targets = pd.read_parquet(root / 'private/router_targets.parquet')
    replay = router.Replay(root, state, targets, args.workers, args.resume)
    controls = _controls(state)
    done = root / 'private/development_state_outcomes.json'
    if args.stage == 'evaluate' and done.is_file():
        cache = read(done)
        trials, outcomes, status = cache['trials'], cache['outcomes'], cache['status']
    else:
        trials, outcomes, status = mining.mine(repo, root, framework, replay, controls, pair['reconciliation'])
        write_json(done, {'trials': trials, 'outcomes': outcomes, 'status': status})
    if args.stage == 'mine':
        return
    selection = mining.extend(root, framework, outcomes, state, SELECTION[1])
    passed, rows = router.screen(replay, selection, controls, development=False)
    write_text(root / 'selection_factor_accounts.csv', pd.DataFrame(rows).to_csv(index=False))
    best = max(sorted(passed), key=passed.get, default=None)
    finalists = {best: outcomes[best]} if best else {}
    freeze(root / 'audit/frozen_router.json', {
        'formula_ids': list(finalists), 'formula_hashes': [row['ast_hash'] for row in finalists.values()],
        'selection_cutoff': SELECTION[1], 'monthly_net_gain': passed, 'retrospective': True,
    })
    for row in trials:
        if row.get('factor_id') in finalists:
            row['status'] = 'FROZEN'
    mining.registry(root, trials)
    full = mining.extend(root, framework, finalists, state, EXTENSION[1])
    router.diagnostic_effects(root, state)
    choice = _static_choice(replay)
    verdict = router.compare(replay, finalists, full, controls, choice)
    _static_results(root)
    _risk_reference(root)
    proof = []
    for stage in STAGES:
        for fee in COSTS:
            folder = root / stage / 'books' / fee
            for expert in (E0, E1):
                fixed = folder / f'{expert}__fixed'
                original = folder / expert
                for name in ('nav', 'trades', 'orders', 'costs', 'sleeve_states'):
                    pd.testing.assert_frame_equal(pd.read_parquet(fixed / f'{name}.parquet'),
                                                  pd.read_parquet(original / f'{name}.parquet'), check_exact=True)
                proof.append({'stage': stage, 'fee': fee, 'expert': expert, 'status': 'EXACT'})
    write_json(root / 'audit/forced_expert_parity.json', proof)
    _report(root, status, pair, verdict, trials)
