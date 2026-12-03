"""Exercise the guest type and weight checks at their real WASM boundary."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from typed_policy_repl import BOOL, DAY, DAYS, Repl, build, instructions


class TypedPolicyReplTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as directory:
            cls.module, _ = build(Path(directory) / "checker.wasm")

    def setUp(self):
        self.repl = Repl(self.module)
        self.inputs = (20, 50, 20, 2, 1)

    def test_distinguishes_encoded_i32_values(self):
        for expr in ("(add start asof)", "(eq scope 2)", "(if scope start expiry)",
                     "(if (eq scope team) start boost)"):
            with self.subTest(expr=expr):
                result = self.repl.evaluate(instructions(expr), DAY, self.inputs)
                self.assertEqual(result["error"], "type mismatch")
        self.assertEqual(self.repl.evaluate(instructions("(add start 7)"), DAY, self.inputs), {"value": 27})
        self.assertEqual(self.repl.evaluate(instructions("(le start asof)"), BOOL, self.inputs), {"value": 1})

    def test_types_allow_semantically_wrong_code(self):
        code = instructions("(lt start asof)")
        self.assertNotIn("error", self.repl.check(code, BOOL))
        self.assertEqual(self.repl.evaluate(code, BOOL, self.inputs), {"value": 0})

    def test_guest_rejects_invalid_instructions_and_overflow(self):
        self.assertEqual(self.repl.check([(65535, 0)], DAY)["error"], "unknown opcode")
        self.assertEqual(self.repl.check([(24, 0)], DAY)["error"], "missing operand")
        bad = instructions("(add start 2147483647)")
        self.assertEqual(self.repl.evaluate(bad, DAY, self.inputs)["error"], "integer overflow")
        self.assertEqual(self.repl.state(), {"revision": 0, "boost": 1_000_000})

    def test_invalid_weight_updates_do_not_change_state(self):
        before = self.repl.state()
        for args in ((DAY, 60, 0), (DAYS, 13, 0), (DAYS, 60, 1)):
            self.assertIn("error", self.repl.install(*args))
            self.assertEqual(self.repl.state(), before)
        self.assertEqual(self.repl.install(DAYS, 60, 0), {"revision": 1, "boost": 60})
        self.assertEqual(self.repl.evaluate(instructions("(add start boost)"), DAY, self.inputs), {"value": 80})
        self.assertIn("error", self.repl.install(DAYS, 0, 0))
        self.assertEqual(self.repl.state(), {"revision": 1, "boost": 60})


if __name__ == "__main__":
    unittest.main()
