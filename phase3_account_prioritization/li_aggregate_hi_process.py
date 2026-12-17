#!/usr/bin/env python3
"""Adapt Fan-in execution summaries and rich features to each dataset."""
import hashlib, json, sys, types, runpy
from pathlib import Path
import pandas as pd

R = Path(__file__).resolve().parents[1]
O = R / 'outputs/amlworld_li_small_validation_v1'
E = O / '15_fanin_executions'
N = 82865


def sha(p):
    """Hash an input without loading it into memory."""
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def replace(s, a, b, count=1):
    """Require the expected number of adapter substitution sites."""
    assert s.count(a) == count, (a, s.count(a))
    return s.replace(a, b)


def all_batches():
    """Verify contiguous account batches and their witness hashes."""
    batches = []
    expected = 1
    anchors = 0
    unresolved = 0
    for d in sorted((E / 'batches').iterdir()):
        if not d.is_dir():
            continue
        m = json.loads((d / 'LI_BATCH_DONE.json').read_text())
        assert m['start'] == expected and m['accounts'] == m['end'] - m['start'] + 1
        for n, h in m['hashes'].items():
            assert sha(d / n) == h, (d, n)
        expected = m['end'] + 1
        anchors += m['anchors']
        unresolved += m['unresolved_anchors']
        batches.append(d)
    assert expected == N + 1
    if O.name != 'amlworld_hi_medium_validation_v1':
        overlay = O / '19_empty_witness_overlays'
        assert json.loads((overlay / 'MANIFEST.json').read_text())['status'] == 'PASS'
        batches = [overlay / b.name if (overlay / b.name).is_dir() else b for b in batches]
    return batches, anchors, unresolved


def roster():
    """Preserve the original account roster and rank metadata."""
    p = E / 'roster/GLOBAL_ROSTER_LABEL_FREE.parquet'
    if not p.exists():
        a = pd.read_parquet(E / 'roster/fan_in_first_compare_v1/oof_predictions.parquet')
        assert len(a) == N and a.account_id.is_unique
        a['phase3_rank'] = range(1, N + 1)
        a[['candidate_id', 'account_id', 'phase3_rank', 'validation_fold']].to_parquet(
            p, index=False
        )
    return p


def run_v2():
    """Compute the account-level execution summaries."""
    batches, anchors, unresolved = all_batches()
    ro = roster()
    src = R / 'src/ocpm_labelblind_eda.py'
    s = src.read_text()
    s = replace(
        s,
        "O=R/'outputs/amlworld_ocpm_eda_features_v2_labelblind_v1'",
        'O=Path(' + repr(str(O / '16_fanin_v2')) + ')',
    )
    a = s.index(' master=R/')
    b = s.index(" files=lambda name:", a)
    s = s[:a] + ' batches=[Path(p) for p in ' + repr([str(p) for p in batches]) + ']\n' + s[b:]
    s = replace(
        s,
        "R/'outputs/amlworld_ocpm_global_generation_plan_v2/GLOBAL_ROSTER_LABEL_FREE.parquet'",
        'Path(' + repr(str(ro)) + ')',
    )
    s = replace(
        s,
        "R/'outputs/amlworld_account_event_ocel_v1/full/transaction_edges.parquet'",
        'Path(' + repr(str(O / '02_ocel_graph/transaction_edges.parquet')) + ')',
    )
    s = replace(
        s,
        "R/'outputs/amlworld_phase3_first_paired_v1/fan_in_context_v1/fi_episode_tx_evidence.parquet'",
        'Path(' + repr(str(O / '10_fanin_context/fi_episode_tx_evidence.parquet')) + ')',
    )
    s = s.replace('2022-09-18 16:19:00', '2022-09-17 15:29:00').replace(
        '2022-09-18 16:18:00', '2022-09-17 15:28:00'
    )
    s = replace(s, '(1293733,60663)', f'({anchors},{N})')
    s = replace(s, '(60663,60663)', f'({N},{N})')
    s = replace(s, "'accounts':60663,'anchors':1293733", f"'accounts':{N},'anchors':{anchors}")
    s = s.replace('scratch/ocpm_labelblind_eda_v2', 'scratch/li_ocpm_labelblind_eda_v2')
    mod = types.ModuleType('li_537')
    mod.__file__ = str(src)
    exec(compile(s, str(src), 'exec'), mod.__dict__)
    mod.main()
    print('V2_UNRESOLVED_ANCHORS', unresolved, flush=True)


def run_rich():
    """Build keyed rich features and validate all outbound links."""
    batches, anchors, unresolved = all_batches()
    ro = roster()
    src = R / 'src/build_ocpm_rich_features.py'
    s = src.read_text()
    s = replace(
        s,
        "O=R/'outputs/amlworld_ocpm_rich_v3_features_v1'",
        'O=Path(' + repr(str(O / '17_fanin_rich_v2_memory_recovery')) + ')',
    )
    a = s.index("roots=['amlworld_ocpm_global_segment")
    b = s.index("files=lambda n:", a)
    s = s[:a] + 'batches=[Path(p) for p in ' + repr([str(p) for p in batches]) + ']\n' + s[b:]
    s = replace(
        s,
        "R/'outputs/amlworld_account_event_ocel_v1/full/transaction_edges.parquet'",
        'Path(' + repr(str(O / '02_ocel_graph/transaction_edges.parquet')) + ')',
    )
    s = replace(
        s,
        "R/'outputs/amlworld_ocpm_eda_features_v2_labelblind_v1/ACCOUNT_CANDIDATES.parquet'",
        'Path(' + repr(str(O / '16_fanin_v2/ACCOUNT_CANDIDATES.parquet')) + ')',
    )
    s = replace(
        s,
        "R/'data/amlworld/HI-Small_accounts.csv'",
        'Path(' + repr(str(R / 'data/amlworld/LI-Small_accounts.csv')) + ')',
    )
    s = replace(
        s,
        "R/'outputs/amlworld_ocpm_global_generation_plan_v2/GLOBAL_ROSTER_LABEL_FREE.parquet'",
        'Path(' + repr(str(ro)) + ')',
    )
    s = replace(
        s,
        "assert c.execute('select count(*),count(*) filter(where lag_min<=0) from transitions').fetchone()==(6021930,0)",
        "assert c.execute('select count(*) filter(where lag_min<=0) from transitions').fetchone()[0]==0",
    )
    # The original fixed reference total applies to HI-Small alone.
    # Every dataset checks each triple against the execution witnesses.
    if O.name != 'amlworld_hi_small_validation_v1':
        s = replace(
            s, "assert verified_links == 27695324",
            "assert verified_links == c.execute('SELECT count(*) FROM links').fetchone()[0]",
        )
    s = replace(s, '(60663,60663)', f'({N},{N})')
    s = s.replace("memory_limit='4GB'", "memory_limit='48GB'")
    s = s.replace('scratch/ocpm_rich_v3', 'scratch/li_ocpm_rich_v3_recovery')
    mod = types.ModuleType('li_555')
    mod.__file__ = str(src)
    exec(compile(s, str(src), 'exec'), mod.__dict__)


def assemble():
    """Join the three feature blocks in the frozen model order."""
    batches, anchors, unresolved = all_batches()
    ledger_check = json.loads((E / 'LEDGER_CHECK.json').read_text())
    assert ledger_check['status'] == 'PASS'
    ro = pd.read_parquet(roster())
    v = pd.read_parquet(O / '16_fanin_v2/ACCOUNT_CANDIDATES.parquet')
    e = pd.read_parquet(O / '14_fanin_e123/PROCESS_EVIDENCE.parquet')
    rich = pd.read_parquet(O / '17_fanin_rich_v2_memory_recovery/EXTRA_FEATURES_82.parquet')
    want = json.loads(
        (R / 'outputs/amlworld_ocpm_rich_v3_development_results_v1/FROZEN_INPUTS.json').read_text()
    )['features'][870:]
    assert len(want) == 100 and len(rich) == len(v) == len(e) == len(ro) == N
    merge_process = runpy.run_path(str(R / 'src/rich_integrity.py'))['merge_process']
    a = merge_process(ro, e, v, rich, want)
    assert len(a) == N and a.account_id.is_unique and list(a.columns) == ['account_id'] + want
    out = O / '14_fanin_process'
    assert not out.exists()
    out.mkdir()
    a[['account_id'] + want].to_parquet(out / 'PROCESS_FEATURES.parquet', index=False)
    validation = {
        'status': 'PASS',
        'accounts': len(a),
        'features': len(want),
        'anchors': anchors,
        'unresolved_anchors': unresolved,
        'inputs': [
            str((O / '14_fanin_e123/PROCESS_EVIDENCE.parquet').relative_to(R)),
            str((O / '16_fanin_v2/ACCOUNT_CANDIDATES.parquet').relative_to(R)),
            str((O / '17_fanin_rich_v2_memory_recovery/EXTRA_FEATURES_82.parquet').relative_to(R)),
        ],
        'input_hashes': {
            str(p.relative_to(R)): sha(p)
            for p in [
                O / '14_fanin_e123/PROCESS_EVIDENCE.parquet',
                O / '16_fanin_v2/ACCOUNT_CANDIDATES.parquet',
                O / '17_fanin_rich_v2_memory_recovery/EXTRA_FEATURES_82.parquet',
            ]
        },
        'e123_ledger_check': json.loads(
            (O / '14_fanin_e123/FEATURE_VERIFICATION.json').read_text()
        ),
        'role_ledger_check': ledger_check,
        'physical_tx_checks': 'Validated witness references and batch file hashes',
        'null_policy': 'original HI definitions, no added imputation',
        'algorithm': 'Shared Fan-in feature definitions; DuckDB memory 48GB',
        'source_sha256': {
            p.name: sha(p)
            for p in [
                R / 'src/ocpm_labelblind_eda.py',
                R / 'src/build_ocpm_rich_features.py',
                Path(__file__),
            ]
        },
        'feature_file_sha256': sha(out / 'PROCESS_FEATURES.parquet'),
    }
    (out / 'VALIDATION.json').write_text(
        json.dumps(validation, indent=2, ensure_ascii=False) + '\n'
    )
    print('ASSEMBLED', len(a), len(want), 'unresolved', unresolved, flush=True)


if __name__ == '__main__':
    {'v2': run_v2, 'rich': run_rich, 'assemble': assemble}[sys.argv[1]]()
