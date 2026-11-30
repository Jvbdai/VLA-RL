"""Catch integration drift at the guided scripts' shared wrapper boundary."""
import ast
import inspect
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from vla_rl.residual import ResidualEnv


class HybridIntegrationTests(unittest.TestCase):
    def test_guided_wrapper_calls_match_the_shared_constructor(self):
        signature = inspect.signature(ResidualEnv)
        for name in ('train_hybrid', 'eval_hybrid', 'record_interventions'):
            tree = ast.parse((ROOT / 'scripts' / f'{name}.py').read_text(encoding='utf-8'))
            calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Name) and node.func.id == 'ResidualEnv']
            self.assertTrue(calls, name)
            for call in calls:
                with self.subTest(script=name):
                    signature.bind(*[None for _ in call.args],
                                   **{kw.arg: None for kw in call.keywords})
