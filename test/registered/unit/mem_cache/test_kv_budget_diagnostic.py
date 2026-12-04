"""CPU-only checks of the KV profiling branch, with device queries stubbed."""

import ast
import math
import unittest
from pathlib import Path
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def profile_budget():
    # Exercise the production method without importing the runtime or loading
    # accelerator libraries. The Mamba allocator is stubbed at its boundary.
    source = (
        Path(__file__).resolve().parents[4]
        / "python/sglang/srt/mem_cache/kv_cache_configurator.py"
    )
    module = ast.parse(source.read_text(), filename=str(source))
    [method] = [
        node
        for node in ast.walk(module)
        if isinstance(node, ast.FunctionDef) and node.name == "_profile_available_bytes"
    ]
    compiled = compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec")

    def profile(
        *,
        available=25.72,
        pre_load=95.88,
        fraction=0.90,
        mm=100 / 1024,
        mamba=None,
        draft_ring=0,
        unified=False,
    ):
        def subtract_mamba(available_budget):
            assert not unified
            return available_budget - mamba

        scope = {
            "gc": SimpleNamespace(collect=lambda: None),
            "math": math,
            "get_available_gpu_memory": lambda *args, **kwargs: available,
            "get_parallel": lambda: SimpleNamespace(
                launch_world_size=1, world_group=SimpleNamespace(cpu_group=None)
            ),
            "get_schedule": lambda: SimpleNamespace(
                mem_fraction_static=fraction, prefill_max_requests=None
            ),
            "get_exec": lambda: SimpleNamespace(
                graph=SimpleNamespace(
                    cuda_graph_config=SimpleNamespace(
                        prefill=SimpleNamespace(full_prefill_max_req=None)
                    )
                )
            ),
            "get_disagg": lambda: SimpleNamespace(disaggregation_mode="null"),
            "get_mm": lambda: SimpleNamespace(mm_feature_transport=None),
            "mm_runtime_reservation_gb": lambda **kwargs: mm,
            "get_memory": lambda: SimpleNamespace(enable_unified_memory=unified),
        }
        exec(compiled, scope)
        configurator = SimpleNamespace(
            device="cpu",
            gpu_id=0,
            mambaish_config=object() if mamba is not None else None,
            model_config=SimpleNamespace(is_multimodal=True),
            post_capture_kv_active=False,
            _handle_max_mamba_cache=subtract_mamba,
            _dflash_draft_kv_ring_bytes=lambda: draft_ring,
        )
        return scope["_profile_available_bytes"](configurator, pre_load)

    return profile


class TestKVBudgetDiagnostic(unittest.TestCase):
    def setUp(self):
        self.profile = profile_budget()

    def test_qwen4_state_budget_exhaustion(self):
        for mamba in (19.04, 27.25):
            with self.subTest(mamba=mamba):
                with self.assertRaisesRegex(
                    ValueError, "Mamba/SSM state reservation"
                ) as exc:
                    self.profile(mamba=mamba)
                message = str(exc.exception)
                self.assertIn("16.03 GiB was available", message)
                self.assertIn(f"{mamba:.2f} GiB", message)
                self.assertIn("--max-running-requests", message)
                self.assertNotIn("Raise --mem-fraction-static", message)

    def test_state_reservation_exactly_exhausts_budget(self):
        with self.assertRaisesRegex(ValueError, "Mamba/SSM state reservation"):
            self.profile(available=10, pre_load=20, fraction=1, mm=0, mamba=10)

    def test_budget_already_exhausted_before_state_reservation(self):
        for mamba in (None, 1):
            with self.subTest(mamba=mamba):
                with self.assertRaisesRegex(
                    ValueError, "Loaded weights leave no GPU memory"
                ):
                    self.profile(
                        available=1, pre_load=20, fraction=0.9, mm=0, mamba=mamba
                    )

    def test_draft_ring_only_exhaustion_is_not_attributed_to_mamba(self):
        with self.assertRaisesRegex(ValueError, "Loaded weights leave no GPU memory"):
            self.profile(
                available=10, pre_load=20, fraction=1, mm=0, mamba=8, draft_ring=2 << 30
            )

    def test_positive_budget_preserves_byte_count(self):
        for unified, expected_gib in ((False, 2), (True, 5)):
            with self.subTest(unified=unified):
                self.assertEqual(
                    self.profile(
                        available=8,
                        pre_load=20,
                        fraction=1,
                        mm=1,
                        mamba=3,
                        draft_ring=2 << 30,
                        unified=unified,
                    ),
                    expected_gib << 30,
                )


if __name__ == "__main__":
    unittest.main()
