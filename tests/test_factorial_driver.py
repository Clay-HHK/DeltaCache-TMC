import unittest
from types import SimpleNamespace
from unittest.mock import patch

from deltacache.execution import window_driver as runner


class FactorialRoutingTests(unittest.TestCase):
    def test_each_factorial_arm_selects_independent_switches(self):
        for arm, view, launch in [('v4b',False,False), ('context_only',True,False),
                                 ('launch_only',False,True), ('transactional',True,True),
                                 ('legacy_parallel',False,False)]:
            with self.subTest(arm=arm):
                pool = SimpleNamespace(eager_start=None)
                def inspect(*args, **kwargs):
                    self.assertIs(runner.native.ColdPrefixDeltaCache,
                        runner.TransactionalColdPrefixDeltaCache if view else runner.ORIGINAL_CONTROLLER)
                    self.assertEqual(args[4], 'legacy_parallel' if arm=='legacy_parallel' else 'optimized_delta')
                    self.assertEqual(pool.eager_start, launch)
                    return 'checked'
                with patch.object(runner.native,'execute',side_effect=inspect):
                    self.assertEqual(runner.execute(None,None,[],[],arm,pool),'checked')
                self.assertIs(runner.native.ColdPrefixDeltaCache,runner.ORIGINAL_CONTROLLER)

    def test_controller_is_restored_on_failed_execution(self):
        with patch.object(runner.native,'execute',side_effect=RuntimeError('failed trial')):
            with self.assertRaises(RuntimeError):
                runner.execute(None,None,[],[],'transactional',SimpleNamespace())
        self.assertIs(runner.native.ColdPrefixDeltaCache,runner.ORIGINAL_CONTROLLER)


if __name__=='__main__':
    unittest.main()
