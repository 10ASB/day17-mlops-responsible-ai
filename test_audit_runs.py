"""SQLite integration test for run selection and partial metric histories."""
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from audit_runs import history


class HistoryTests(unittest.TestCase):
    def test_incomplete_run_does_not_hide_older_results(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'runs.db'
            with closing(sqlite3.connect(path)) as db:
                db.executescript("""
                    CREATE TABLE experiments(experiment_id, name);
                    INSERT INTO experiments VALUES (1,'synthetic-deliveries'), (2,'other');
                    CREATE TABLE runs(run_uuid, experiment_id, status, lifecycle_stage, start_time);
                    INSERT INTO runs VALUES ('old',1,'FINISHED','active',1),
                        ('malformed',1,'FINISHED','active',6), ('partial',1,'FINISHED','active',2), ('failed',1,'FAILED','active',3),
                        ('deleted',1,'FINISHED','deleted',4), ('other',2,'FINISHED','active',5);
                    CREATE TABLE latest_metrics(run_uuid, key, value);
                """)
                metrics = {f'recall_zone_{i}': 1-i/10 for i in range(5)}
                metrics.update(recall_gap=.4, distance_shift_sd=.25)
                db.executemany("INSERT INTO latest_metrics VALUES ('old', ?, ?)", metrics.items())
                metrics['recall_zone_0'] = 'bad'
                db.executemany("INSERT INTO latest_metrics VALUES ('malformed', ?, ?)", metrics.items())
                db.commit()
            rows = list(history(path))
            key, report = rows.pop(0)
            self.assertEqual(key, 'malformed')
            self.assertIn('Invalid', report['error'])
            self.assertEqual([key for key, _ in rows], ['partial', 'old'])
            self.assertIn('Missing metrics', rows[0][1]['error'])
            self.assertEqual(rows[1][1], dict(lowest_recall_zone=4, gap_pp=40, distance_shift_sd=.25))


if __name__ == '__main__':
    unittest.main()
