"""inputs: relocated scripts. outputs: import and path portability checks."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ProjectPathTests(unittest.TestCase):
    def test_relocated_scripts_load_from_another_working_directory(self):
        """inputs: copied source directory. outputs: checked command entry points and paths."""
        with tempfile.TemporaryDirectory() as directory:
            checkout = Path(directory) / 'checkout'
            shutil.copytree(ROOT / 'src', checkout / 'src', ignore=shutil.ignore_patterns('__pycache__'))
            for name in ['process_irs', 'download_state_rents', 'prepare_model_data',
                         'model_random_forest', 'prepare_visualization']:
                result = subprocess.run([sys.executable, str(checkout / 'src' / f'{name}.py'), '--help'],
                                        cwd=directory, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
            code = '''import json, sys
sys.path.insert(0, sys.argv[1])
import project_paths as paths
import prepare_visualization
print(json.dumps([str(paths.ROOT), str(paths.LOGS), 'model_random_forest' in sys.modules]))
'''
            result = subprocess.run([sys.executable, '-c', code, str(checkout / 'src')],
                                    cwd=directory, capture_output=True, text=True, check=True)
            root, logs, training_imported = json.loads(result.stdout)
            self.assertEqual(Path(root), checkout.resolve())
            self.assertEqual(Path(logs), checkout.resolve() / 'data/logs')
            self.assertFalse(training_imported)


if __name__ == '__main__':
    unittest.main()
