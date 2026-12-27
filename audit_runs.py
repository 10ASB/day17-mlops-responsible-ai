"""Run python audit_runs.py after practical.py. Read local MLflow SQLite results only."""
from contextlib import closing
from math import isclose, isfinite
from pathlib import Path
import sqlite3


def audit(metrics):
    values = [metrics[f'recall_zone_{i}'] for i in range(5)]
    if not all(0 <= v <= 1 for v in values):
        raise ValueError('Invalid recall')
    gap = max(values) - min(values)
    if not isclose(gap, metrics['recall_gap'], abs_tol=1e-8):
        raise ValueError('Logged recall gap disagrees with zone scores')
    drift = metrics['distance_shift_sd']
    if not isfinite(drift):
        raise ValueError('Invalid drift measurement')
    return {'lowest_recall_zone': values.index(min(values)), 'gap_pp': round(100*gap,2),
            'distance_shift_sd': round(drift,3)}


def history(path):
    with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)) as db:
        runs = db.execute("""
            SELECT r.run_uuid FROM runs r JOIN experiments e
            ON r.experiment_id=e.experiment_id WHERE e.name='synthetic-deliveries'
            AND r.status='FINISHED' AND r.lifecycle_stage='active'
            ORDER BY r.start_time DESC
        """).fetchall()
        if not runs:
            raise ValueError('No completed synthetic delivery experiments')
        for (run_id,) in runs:
            metrics = dict(db.execute('SELECT key,value FROM latest_metrics WHERE run_uuid=?', (run_id,)))
            yield run_id, audit(metrics)


if __name__ == '__main__':
    for identifier, report in history(Path('demo_runs.db')):
        print(identifier, report)
