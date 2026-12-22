"""CPU regression tests for Agent-RL rewards, validation, retries and cleanup."""

from __future__ import annotations

import copy
import asyncio
import importlib.util
import json
import os
import signal
import socket
import sys
import tempfile
import unittest
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from Train import LangChain_Agent_RL as rl
from Train import reset_stage2
from Train.LangChain_Agent_RL import (
    ART_MODEL_NAME,
    ART_PROJECT,
    PROCESS_RESTART_ENV,
    SCRIPT_PATH,
    Stage1StabilityConfig,
    Stage2TrainingConfig,
    _append_scalar_metrics,
    _assert_local_port_available,
    _build_multimodal_trajectory_tokenizer,
    _checkpoint_references,
    _evaluate_and_record,
    _export_adapter_snapshot,
    _gather_groups,
    _history_image_urls,
    _is_better_evaluation,
    _load_train_config,
    _migrate_stage1_selection,
    _observe_stage1_stability,
    _pareto_frontier,
    _promote_checkpoint,
    _raise_on_rollout_infrastructure_errors,
    _remove_langgraph_rollout_logs,
    _replace_stage1_candidate_step,
    _restart_training_process,
    _restore_training_state,
    _save_training_state,
    _select_stage1_candidates,
    _terminate_local_port_listeners,
    _vision_pack_requires_cold_vllm_restart,
    _wait_for_remote_tool_services,
    _wrap_rollout_with_cleanup,
    configure_runtime_environment,
    stage2_reward,
)
from Utils.config import (
    agent_settings,
    eval_mode,
    evaluation_agent_settings,
)
from Utils.Langchain_Agent import (
    RecentTcropAImagesMiddleware,
    agent_llm_kwargs,
    agent_recursion_limit,
    run_langchain_agent,
)


def evaluation(*, accuracy: float, reward: float, invalid: float = 0.0):
    return {
        "classification_accuracy": accuracy,
        "mean_performance_reward": reward,
        "invalid_rollout_rate": invalid,
        "mean_brier_score": 0.2,
        "mean_localization_iou": 0.3,
        "mean_defect_type_score": 0.4,
    }


class Stage2BackendNumericsTests(unittest.TestCase):
    """Exercise gradients and ART's real packing on CPU, without a model download."""

    @classmethod
    def setUpClass(cls):
        import torch
        from Train import rl_backend

        cls.torch = torch
        cls.backend = rl_backend

    @staticmethod
    def tokenized(advantage, *, token_count=4, assistant_count=2, weight=1.0):
        from art.preprocessing.tokenize import TokenizedResult

        return TokenizedResult(
            advantage=advantage, chat="", token_ids=list(range(token_count)),
            input_pos=list(range(token_count)),
            assistant_mask=[0] * (token_count - assistant_count) + [1] * assistant_count,
            logprobs=[-1.0] * token_count, pixel_values=None, image_grid_thw=None,
            trajectory=None, choice_offsets=[], extra_logprobs={}, _tokenizer=None,
            weight=weight, prompt_id=17, prompt_length=token_count - assistant_count,
        )

    def packed(self, results, *, seq_len=8, advantage_balance=0.0):
        from art.preprocessing.pack import packed_tensors_from_tokenized_results

        return packed_tensors_from_tokenized_results(
            results, seq_len=seq_len, truncate_long_results=False,
            pack_results=False, advantage_balance=advantage_balance, verbosity=0,
        )

    @unittest.skipUnless(importlib.util.find_spec("art"), "ART training environment required")
    def test_tiny_reward_difference_stays_tiny_after_art_packing(self):
        results = [self.tokenized(-0.0001), self.tokenized(0.0001)]
        packed = self.packed(results)
        mask = packed["assistant_mask"]
        # ART normally scales even this tiny difference up to +/- 1.
        self.assertAlmostEqual(packed["advantages"][mask].abs().mean().item(), 1.0)
        self.backend.restore_raw_advantages(packed, results, seq_len=8)
        actual = packed["advantages"][mask].abs()
        self.assertTrue(self.torch.allclose(actual, self.torch.full_like(actual, .0001)))
        self.assertTrue(self.torch.equal(packed["advantages"][~mask], self.torch.zeros_like(packed["advantages"][~mask])))

    @unittest.skipUnless(importlib.util.find_spec("art"), "ART training environment required")
    def test_weighted_raw_advantages_survive_shuffle_and_skipped_rollouts(self):
        results = [
            self.tokenized(-.003, assistant_count=1, weight=2.0),
            self.tokenized(.007, assistant_count=3, weight=.5),
            self.tokenized(100.0, token_count=12),
            self.tokenized(100.0, assistant_count=0),
        ]
        packed = self.packed(results)
        self.backend.restore_raw_advantages(packed, results, seq_len=8)
        actual = sorted(packed["advantages"][packed["assistant_mask"]].tolist())
        expected = [-.003, .007, .007, .007]
        for value, wanted in zip(actual, expected, strict=True):
            self.assertAlmostEqual(value, wanted, places=7)

    @unittest.skipUnless(importlib.util.find_spec("art"), "ART training environment required")
    def test_zero_reward_difference_does_not_produce_nan(self):
        results = [self.tokenized(0.0), self.tokenized(0.0)]
        packed = self.packed(results)
        self.backend.restore_raw_advantages(packed, results, seq_len=8)
        self.assertTrue(self.torch.isfinite(packed["advantages"]).all().item())
        self.assertEqual(packed["advantages"].abs().sum().item(), 0.0)

    def test_microbatch_gradients_match_one_combined_update(self):
        torch = self.torch
        initial = torch.tensor(.3, dtype=torch.float64)
        streamed = torch.nn.Parameter(initial.clone())
        combined = torch.nn.Parameter(initial.clone())
        optimizer = torch.optim.SGD([streamed], lr=.1)
        reference_optimizer = torch.optim.SGD([combined], lr=.1)
        chunks = [torch.tensor([1.0], dtype=torch.float64), torch.tensor([-.5, .2, .8], dtype=torch.float64)]
        with patch.object(optimizer, "step", wraps=optimizer.step) as step:
            self.backend.accumulate_pack_gradients(
                [(target, len(target)) for target in chunks],
                lambda target: (streamed - target).square().mean(), optimizer,
                max_grad_norm=100.0, parameters=[streamed],
            )
        reference_optimizer.zero_grad()
        (combined - torch.cat(chunks)).square().mean().backward()
        reference_optimizer.step()
        step.assert_called_once()
        self.assertAlmostEqual(streamed.item(), combined.item(), places=12)

    def test_failed_microbatch_never_commits_partial_gradients(self):
        torch = self.torch
        parameter = torch.nn.Parameter(torch.tensor(.3))
        optimizer = torch.optim.SGD([parameter], lr=.1)

        def compute_loss(index):
            if index == 1:
                raise RuntimeError("second pack failed")
            return parameter.square()

        with patch.object(optimizer, "step", wraps=optimizer.step) as step:
            with self.assertRaisesRegex(RuntimeError, "second pack failed"):
                self.backend.accumulate_pack_gradients(
                    [(0, 1), (1, 2)], compute_loss, optimizer,
                    max_grad_norm=1.0, parameters=[parameter],
                )
        step.assert_not_called()
        self.assertAlmostEqual(parameter.item(), .3, places=6)
        self.assertTrue(parameter.grad is None or parameter.grad.abs().sum().item() == 0.0)

    def test_failure_keeps_cached_pack_details_and_original_error_when_zero_grad_fails(self):
        torch = self.torch
        packed = {
            "tokens": torch.zeros((1, 16), dtype=torch.long),
            "pixel_values": [torch.zeros((12, 4))],
            "image_grid_thw": [torch.ones((2, 3), dtype=torch.long)],
        }
        diagnostics = self.backend._capture_pack_diagnostics(packed, 0, torch.device("cpu"))
        original = RuntimeError("CUDA error: unknown error; forward failed")
        cleanup = RuntimeError("CUDA error: unknown error; zero_grad failed")
        optimizer = SimpleNamespace(zero_grad=Mock(side_effect=[None, cleanup]), step=Mock())

        def compute_loss(_):
            self.backend._set_pack_phase("policy_forward")
            raise original

        token = self.backend._PACK_DIAGNOSTICS.set(diagnostics)
        try:
            with patch.object(torch.cuda, "mem_get_info") as memory:
                with self.assertRaises(RuntimeError) as caught:
                    self.backend.accumulate_pack_gradients(
                        [(0, 2)], compute_loss, optimizer, max_grad_norm=1.0, parameters=[],
                    )
                memory.assert_not_called()
        finally:
            self.backend._PACK_DIAGNOSTICS.reset(token)
        self.assertIs(caught.exception, original)
        notes = original.__notes__
        prefix = "[Stage-2 pack failure] "
        recorded = json.loads(next(note.removeprefix(prefix) for note in notes if note.startswith(prefix)))
        self.assertEqual(recorded, {
            "pack_offset": 0, "sequence_length": 16, "image_patch_rows": 12,
            "image_count": 2, "phase": "policy_forward",
        })
        self.assertTrue(any("zero_grad failed" in note for note in notes))
        optimizer.step.assert_not_called()

    def test_independent_kl_has_gradient_for_a_single_sequence(self):
        torch = self.torch
        current = torch.tensor([[-.4, -.8, -.2]], requires_grad=True)
        reference = torch.tensor([[-.7, -.6, -.9]], requires_grad=True)
        mask = torch.tensor([[True, True, False]])
        loss = self.backend.sampled_reference_kl(current, reference, mask)
        loss.backward()
        self.assertGreater(loss.item(), 0.0)
        self.assertGreater(current.grad[mask].abs().sum().item(), 0.0)
        self.assertEqual(current.grad[~mask].abs().sum().item(), 0.0)
        self.assertIsNone(reference.grad)

    def test_kl_is_zero_when_policies_match(self):
        torch = self.torch
        current = torch.tensor([[-.4, -.8]], requires_grad=True)
        loss = self.backend.sampled_reference_kl(current, current.detach().clone(), torch.ones_like(current, dtype=torch.bool))
        loss.backward()
        self.assertEqual(loss.item(), 0.0)
        self.assertEqual(current.grad.abs().sum().item(), 0.0)


class Stage2ReferenceAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from Train import rl_backend

        cls.torch = torch
        cls.backend = rl_backend

    def model(self):
        torch = self.torch

        class AdapterModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.adapters = torch.nn.ParameterDict({"default": torch.nn.Parameter(torch.tensor(.3))})
                self.frozen_base = torch.nn.Parameter(torch.tensor(1.0), requires_grad=False)
                self.dropout = torch.nn.Dropout(.5)
                self.dropout.eval()
                self.active_adapter = "default"
                self.peft_config = {"default": object()}
                self.loaded_paths = []

            def load_adapter(self, path, adapter_name, **kwargs):
                self.adapters[adapter_name] = torch.nn.Parameter(torch.tensor(.1), requires_grad=kwargs.get("is_trainable", False))
                self.peft_config[adapter_name] = object()
                self.loaded_paths.append(path)

            def set_adapter(self, adapter_name):
                self.active_adapter = adapter_name
                for name, parameter in self.adapters.items():
                    parameter.requires_grad_(name == adapter_name)

            def forward(self):
                return self.adapters[self.active_adapter].square()

        return AdapterModel()

    def test_reference_is_frozen_and_restores_active_adapter_and_mixed_modes(self):
        model = self.model()
        original_modes = {name: module.training for name, module in model.named_modules()}
        original_parameter = model.adapters["default"].detach().clone()
        with self.backend.reference_adapter(model, "/tmp/fixed-stage1-adapter"):
            self.assertNotEqual(model.active_adapter, "default")
            self.assertFalse(any(parameter.requires_grad for parameter in model.parameters()))
            self.assertFalse(model().requires_grad)
            self.assertFalse(model.training)
        self.assertEqual(model.active_adapter, "default")
        self.assertTrue(model.adapters["default"].requires_grad)
        self.assertFalse(model.frozen_base.requires_grad)
        for name, was_training in original_modes.items():
            self.assertEqual(dict(model.named_modules())[name].training, was_training)
        self.assertTrue(self.torch.equal(model.adapters["default"].detach(), original_parameter))
        self.assertTrue(all(not parameter.requires_grad for name, parameter in model.adapters.items() if name != "default"))

    def test_reference_is_reused_and_restored_after_forward_failure(self):
        model = self.model()
        with self.assertRaisesRegex(RuntimeError, "reference forward failed"):
            with self.backend.reference_adapter(model, "/tmp/fixed-stage1-adapter"):
                raise RuntimeError("reference forward failed")
        self.assertEqual(model.active_adapter, "default")
        self.assertTrue(model.training)
        self.assertFalse(model.dropout.training)
        self.assertTrue(model.adapters["default"].requires_grad)
        with self.backend.reference_adapter(model, "/tmp/fixed-stage1-adapter"):
            pass
        self.assertEqual(len(model.loaded_paths), 1)


class Stage2BackendIntegrationTests(unittest.IsolatedAsyncioTestCase):
    @unittest.skipUnless(importlib.util.find_spec("art"), "ART training environment required")
    async def test_scoped_hooks_preserve_stage1_and_restore_after_failure(self):
        from Train import rl_backend
        from art.preprocessing import pack as pack_module

        original_pack = pack_module.packed_tensors_from_tokenized_results
        original_calls = []

        async def original_runner(*args, **kwargs):
            original_calls.append((args, kwargs))
            yield {"original_stage1": 1.0}

        fake_backend = SimpleNamespace(packed_tensors_from_tokenized_results=original_pack)
        fake_train = SimpleNamespace(run_unsloth_rl_training=original_runner)
        fake_service = SimpleNamespace(run_unsloth_rl_training=original_runner)
        modules = {
            "art.local.backend": fake_backend,
            "art.unsloth.train": fake_train,
            "art.unsloth.service": fake_service,
            "art.preprocessing.pack": pack_module,
        }
        results = [Stage2BackendNumericsTests.tokenized(-.0001), Stage2BackendNumericsTests.tokenized(.0001)]
        kwargs = dict(seq_len=8, truncate_long_results=False, pack_results=False, verbosity=0)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(rl_backend.importlib, "import_module", side_effect=modules.__getitem__),
            patch.object(pack_module, "packed_tensors_from_tokenized_results", original_pack),
            patch.object(rl_backend, "_run_stage2_training", AsyncMock(return_value={"batched_stage2": 1.0})) as stage2_runner,
        ):
            adapter = checkpoint(Path(directory), 1)
            rl_backend.install_stage2_backend()
            stage1 = fake_backend.packed_tensors_from_tokenized_results(results, **kwargs)
            self.assertAlmostEqual(stage1["advantages"][stage1["assistant_mask"]].abs().mean().item(), 1.0)
            before = [item async for item in fake_service.run_unsloth_rl_training(None, {}, None, {})]
            with self.assertRaisesRegex(RuntimeError, "scope failure"):
                with rl_backend.stage2_training_scope(adapter, .02):
                    stage2 = fake_backend.packed_tensors_from_tokenized_results(results, **kwargs)
                    self.assertAlmostEqual(stage2["advantages"][stage2["assistant_mask"]].abs().mean().item(), .0001, places=8)
                    during = [item async for item in fake_service.run_unsloth_rl_training(None, {}, None, {})]
                    raise RuntimeError("scope failure")
            after = [item async for item in fake_service.run_unsloth_rl_training(None, {}, None, {})]
            self.assertIsNone(rl_backend._CONTROLS.get())
        self.assertEqual(before, [{"original_stage1": 1.0}])
        self.assertEqual(after, before)
        self.assertEqual(during, [{"batched_stage2": 1.0}])
        self.assertEqual(len(original_calls), 2)
        stage2_runner.assert_awaited_once()

    @unittest.skipUnless(importlib.util.find_spec("art"), "ART training environment required")
    async def test_complete_batch_finishes_without_waiting_for_queue_results(self):
        import torch
        from Train import rl_backend
        from art.preprocessing import pack as pack_module

        model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(.3)
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        trainer = SimpleNamespace(
            model=model, optimizer=optimizer,
            args=SimpleNamespace(fp16=False, max_grad_norm=100.0),
            accelerator=SimpleNamespace(num_processes=1),
            state=SimpleNamespace(global_step=4),
        )
        context = SimpleNamespace(
            trainer=trainer, warmup_pending=True,
            stop_background_training=AsyncMock(),
            inputs_queue=asyncio.Queue(), results_queue=asyncio.Queue(),
        )
        packed = {
            "tokens": torch.tensor([[0, 1, 0, 0], [0, 2, 0, 0]]),
            "assistant_mask": torch.tensor([[False, True, False, False], [False, True, True, True]]),
            "pixel_values": [None, None], "image_grid_thw": [None, None],
        }
        train_module = SimpleNamespace(
            _reset_optimizer_if_mode_changed=Mock(),
            _get_trainer_optimizer=lambda _: optimizer,
        )
        targets = []

        def compute(_, inputs, *args):
            target = float(inputs["tokens"][0, 1])
            targets.append(target)
            return (model.weight - target).square().mean(), {}

        with (
            patch.object(rl_backend.importlib, "import_module", return_value=train_module),
            patch.object(pack_module, "packed_tensors_from_dir", return_value=packed),
            patch.object(rl_backend, "_compute_stage2_loss", side_effect=compute),
            patch.object(optimizer, "step", wraps=optimizer.step) as step,
        ):
            result = await asyncio.wait_for(
                rl_backend._run_stage2_training(
                    context, {}, SimpleNamespace(kl_penalty_coef=0, learning_rate=.1),
                    {"scale_rewards": False},
                    rl_backend.Stage2TrainingControls("unused-reference", .02),
                ), timeout=2.0,
            )
        context.stop_background_training.assert_awaited_once()
        step.assert_called_once()
        self.assertEqual(targets, [1.0, 2.0])
        self.assertEqual(trainer.state.global_step, 5)
        self.assertEqual(result["data/stage2_microbatches"], 2.0)
        self.assertEqual(result["data/step_num_gradient_steps"], 1.0)
        self.assertTrue(context.inputs_queue.empty())
        self.assertTrue(context.results_queue.empty())
        self.assertFalse(context.warmup_pending)
        # Gradients use the 1:3 token ratio; ART's weight decay is 0.1.
        expected = .3 - .1 * (2 * (.3 - 1) / 4 + 2 * (.3 - 2) * 3 / 4 + .1 * .3)
        self.assertAlmostEqual(model.weight.item(), expected, places=6)

    async def test_scope_rejects_negative_or_nonfinite_reference_protection(self):
        from Train import rl_backend

        with tempfile.TemporaryDirectory() as directory:
            adapter = checkpoint(Path(directory), 1)
            for coefficient in (-.02, float("nan"), float("inf")):
                with self.subTest(coefficient=coefficient):
                    with self.assertRaisesRegex(ValueError, "finite and"):
                        with rl_backend.stage2_training_scope(adapter, coefficient):
                            self.fail("invalid controls entered training")
            self.assertIsNone(rl_backend._CONTROLS.get())

    @unittest.skipUnless(importlib.util.find_spec("art"), "ART training environment required")
    async def test_zero_coefficient_uses_original_policy_loss_without_reference_forward(self):
        import torch
        from Train import rl_backend
        from art.loss import loss_fn

        current = torch.tensor([[-.4, -.8, 0.0, 0.0]], requires_grad=True)
        inputs = {
            "tokens": torch.tensor([[0, 1, 2, 3]]),
            "assistant_mask": torch.tensor([[False, True, True, False]]),
            "group_ids": torch.tensor([[1, 2, 2, -1]]),
            "parent_ids": torch.tensor([[1, 1, 1, -1]]),
            "weights": torch.tensor([[0.0, 1.0, 1.0, 0.0]]),
            "advantages": torch.tensor([[0.0, .0001, .0001, 0.0]]),
            "logprobs": torch.tensor([[float("nan"), -.7, -.5, float("nan")]]),
            "pixel_values": [None], "image_grid_thw": [None],
        }
        model = SimpleNamespace(get_output_embeddings=lambda: torch.nn.Embedding(4, 2))
        trainer = SimpleNamespace(
            model=model,
            accelerator=SimpleNamespace(device="cpu", unwrap_model=lambda model, **kwargs: model),
        )
        train_module = SimpleNamespace(
            _get_dtype_for_autocasting=lambda _: torch.float32,
            calculate_attn_bias=Mock(return_value=None),
            calculate_logprobs=Mock(return_value=(current, None)),
        )
        config = {"logprob_calculation_chunk_size": 4, "ppo": True, "importance_sampling_level": "sequence"}
        expected = loss_fn(inputs, current, None, None, config).policy_loss
        with patch.object(rl_backend, "reference_adapter", side_effect=AssertionError("reference must be skipped")):
            actual, metrics = rl_backend._compute_stage2_loss(
                SimpleNamespace(trainer=trainer), inputs,
                SimpleNamespace(learning_rate=.1), config,
                rl_backend.Stage2TrainingControls("unused-reference", 0.0), train_module,
            )
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(metrics["loss/stage1_kl_penalty"], 0.0)
        self.assertEqual(metrics["loss/kl_policy_ref"], 0.0)
        self.assertEqual(train_module.calculate_logprobs.call_count, 1)


class RuntimeEnvironmentTests(unittest.TestCase):
    def test_direct_script_loads_sibling_backend_despite_tips_train_module(self):
        import subprocess

        code = r'''
import importlib.util
from pathlib import Path
import runpy
import sys
import tempfile
from types import ModuleType

script = Path(sys.argv[1])
namespace = runpy.run_path(str(script), run_name="startup_import_test")
# Reproduce the actual ambiguous name without executing the tool's trainer.
assert Path(importlib.util.find_spec("Train").origin).name == "Train.py"
shadow = ModuleType("Train")
sys.modules["Train"] = shadow
backend = namespace["stage2_backend"]
assert Path(backend.__file__).resolve() == script.with_name("rl_backend.py")
with tempfile.TemporaryDirectory() as directory:
    path = Path(directory)
    (path / "adapter_config.json").write_text("{}")
    (path / "adapter_model.safetensors").write_bytes(b"test adapter")
    with backend.stage2_training_scope(path, 0.02):
        assert backend._CONTROLS.get().kl_coefficient == 0.02
    assert backend._CONTROLS.get() is None
assert sys.modules["Train"] is shadow
assert "torch" not in sys.modules and "transformers" not in sys.modules
print("Direct-script backend import: OK")
'''
        result = subprocess.run(
            [sys.executable, "-c", code, str(SCRIPT_PATH)],
            cwd=SCRIPT_PATH.parent.parent.parent,
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Direct-script backend import: OK", result.stdout)

    def test_loopback_http_endpoints_bypass_proxy(self):
        environment = {
            "PATH": "/usr/bin",
            "HTTP_PROXY": "http://127.0.0.1:7890",
            "NO_PROXY": "",
            "no_proxy": "10.*,127.*",
        }
        with patch.dict(os.environ, environment, clear=True):
            configure_runtime_environment()

            self.assertEqual(os.environ["NO_PROXY"], os.environ["no_proxy"])
            bypasses = os.environ["NO_PROXY"].split(",")
            self.assertIn("10.*", bypasses)
            self.assertIn("127.0.0.1", bypasses)
            self.assertIn("localhost", bypasses)
            self.assertIn("::1", bypasses)

    def test_occupied_runtime_port_fails_before_model_loading(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            port = int(listener.getsockname()[1])

            with self.assertRaisesRegex(SystemExit, f"runtime.port {port}"):
                _assert_local_port_available(port)

    def test_runtime_port_bind_failure_keeps_os_error_and_reservation_hint(self):
        for error in (
            OSError(98, "Address already in use"),
            PermissionError(13, "Permission denied"),
        ):
            with self.subTest(error=error), patch(
                "Train.LangChain_Agent_RL.socket.socket"
            ) as socket_factory:
                socket_factory.return_value.__enter__.return_value.bind.side_effect = error
                with self.assertRaises(SystemExit) as raised:
                    _assert_local_port_available(8001)
                message = str(raised.exception)
                self.assertIn(str(error), message)
                self.assertIn("Windows/WSL", message)
                self.assertIn("without a listener PID", message)
                self.assertIs(raised.exception.__cause__, error)

    def test_runtime_port_listener_is_terminated_before_startup(self):
        with (
            patch(
                "Train.LangChain_Agent_RL._local_port_listener_pids",
                return_value=[12345],
            ),
            patch(
                "Train.LangChain_Agent_RL._port_is_available", return_value=True
            ),
            patch("Train.LangChain_Agent_RL.os.kill") as kill,
        ):
            _terminate_local_port_listeners(8001)

        kill.assert_called_once_with(12345, signal.SIGTERM)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux TCP TIME_WAIT semantics")
    def test_closed_server_connections_do_not_block_restart(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            port = int(listener.getsockname()[1])
            with socket.create_connection(("127.0.0.1", port), timeout=2) as client:
                connection, _ = listener.accept()
                # Server actively closes first, leaving its port in TIME_WAIT.
                connection.close()
                self.assertEqual(client.recv(1), b"")

        # A bare bind rejects this port even though the listener has exited.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            with self.assertRaises(OSError):
                probe.bind(("127.0.0.1", port))
        _assert_local_port_available(port)


class TrainingProcessRestartTests(unittest.TestCase):
    def test_restart_keeps_virtualenv_config_and_remaining_budget(self):
        config_path = Path("Train/train.json").resolve()
        with (
            patch.dict(os.environ, {"EXISTING_SETTING": "keep"}, clear=True),
            patch("Train.LangChain_Agent_RL.os.execve") as execute,
        ):
            _restart_training_process(config_path, 17)
            self.assertNotIn(PROCESS_RESTART_ENV, os.environ)

        executable, arguments, environment = execute.call_args.args
        self.assertEqual(executable, sys.executable)
        self.assertEqual(arguments, [sys.executable, str(SCRIPT_PATH)])
        self.assertEqual(environment["EXISTING_SETTING"], "keep")
        self.assertEqual(
            json.loads(environment[PROCESS_RESTART_ENV]),
            {"config_path": str(config_path), "remaining_batches": 17},
        )

    def test_unlimited_restart_does_not_introduce_a_run_cap(self):
        with patch("Train.LangChain_Agent_RL.os.execve") as execute:
            _restart_training_process(Path("Train/train.json"), None)
        environment = execute.call_args.args[2]
        self.assertIsNone(
            json.loads(environment[PROCESS_RESTART_ENV])["remaining_batches"]
        )

    def test_exhausted_budget_never_restarts(self):
        with patch("Train.LangChain_Agent_RL.os.execve") as execute:
            with self.assertRaisesRegex(ValueError, "exhausted"):
                _restart_training_process(Path("Train/train.json"), 0)
        execute.assert_not_called()


class RemoteToolRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_waiter_pauses_until_every_remote_service_recovers(self):
        with (
            patch(
                "Train.LangChain_Agent_RL._remote_tool_health_failures",
                side_effect=[["recognition service unavailable"], []],
            ),
            patch(
                "Train.LangChain_Agent_RL._remote_tool_retry_seconds",
                return_value=15.0,
            ),
            patch(
                "Train.LangChain_Agent_RL.asyncio.sleep", new=AsyncMock()
            ) as sleep,
        ):
            await _wait_for_remote_tool_services()

        sleep.assert_awaited_once_with(15.0)

    async def test_only_failed_sample_group_is_retried(self):
        successful_first = SimpleNamespace(
            trajectories=[SimpleNamespace(metrics={"remote_tool_failures": 0})]
        )
        failed_first = SimpleNamespace(
            trajectories=[SimpleNamespace(metrics={"remote_tool_failures": 1})]
        )
        successful_retry = SimpleNamespace(
            trajectories=[SimpleNamespace(metrics={"remote_tool_failures": 0})]
        )

        class FakeTrajectoryGroup:
            def __init__(self, awaitables, metadata):
                self.awaitables = tuple(awaitables)
                self.metadata = metadata

        class FakeArt:
            TrajectoryGroup = FakeTrajectoryGroup

            def __init__(self):
                self.group_counts = []
                self.attempt = 0

            async def gather_trajectory_groups(self, groups, **kwargs):
                del kwargs
                groups = list(groups)
                self.group_counts.append(len(groups))
                # This test does not execute rollout coroutines; close them so
                # asyncio does not report an unawaited-coroutine warning.
                for group in groups:
                    for awaitable in group.awaitables:
                        awaitable.close()
                self.attempt += 1
                if self.attempt == 1:
                    return [successful_first, failed_first]
                return [successful_retry]

        samples = [
            SimpleNamespace(sample_id="a", image_path="a.jpg"),
            SimpleNamespace(sample_id="b", image_path="b.jpg"),
        ]
        runtime = SimpleNamespace(rollout_concurrency=1)
        fake_art = FakeArt()
        with (
            patch(
                "Train.LangChain_Agent_RL._wrap_rollout_with_cleanup",
                return_value=AsyncMock(),
            ),
            patch(
                "Train.LangChain_Agent_RL._wait_for_remote_tool_services",
                new=AsyncMock(),
            ),
            patch(
                "Train.LangChain_Agent_RL._remote_tool_retry_seconds",
                return_value=15.0,
            ),
            patch("Train.LangChain_Agent_RL.asyncio.sleep", new=AsyncMock()),
        ):
            result = await _gather_groups(
                fake_art,
                SimpleNamespace(),
                samples,
                runtime,
                None,
                rollouts_per_group=1,
            )

        self.assertEqual(fake_art.group_counts, [2, 1])
        self.assertEqual(result, [successful_first, successful_retry])


class SelectiveVllmColdRestartTests(unittest.TestCase):
    def test_strictly_above_threshold_uses_cold_restart(self):
        self.assertFalse(
            _vision_pack_requires_cold_vllm_restart([1200, 4500], 4500)
        )
        self.assertTrue(
            _vision_pack_requires_cold_vllm_restart([1200, 4501], 4500)
        )

    def test_null_threshold_disables_cold_restart(self):
        self.assertFalse(
            _vision_pack_requires_cold_vllm_restart([999999], None)
        )

    def test_inference_404_fails_before_cursor_commit(self):
        trajectory = SimpleNamespace(
            metadata={
                "error": "NotFoundError: model qwen3-vl@406 does not exist"
            }
        )
        group = SimpleNamespace(trajectories=[trajectory])
        with self.assertRaisesRegex(RuntimeError, "refusing to advance"):
            _raise_on_rollout_infrastructure_errors([group])

    def test_model_output_error_is_not_infrastructure_failure(self):
        trajectory = SimpleNamespace(
            metadata={"error": "ValueError: structured_response missing"}
        )
        group = SimpleNamespace(trajectories=[trajectory])
        _raise_on_rollout_infrastructure_errors([group])


class DynamicInferenceAliasTests(unittest.IsolatedAsyncioTestCase):
    async def test_each_rollout_resolves_latest_checkpoint_alias(self):
        model = SimpleNamespace(
            inference_base_url="http://127.0.0.1:8000/v1",
            inference_api_key="default",
            get_inference_name=Mock(return_value="qwen3-vl@408"),
        )
        trajectory = SimpleNamespace()

        async def rollout(*args, **kwargs):
            del args, kwargs
            return trajectory

        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "rollout"
            art_module = ModuleType("art")
            langgraph_module = ModuleType("art.langgraph")
            llm_wrapper_module = ModuleType("art.langgraph.llm_wrapper")
            add_thread = Mock(return_value=str(log_path))
            llm_wrapper_module.add_thread = add_thread
            llm_wrapper_module.create_messages_from_logs = Mock(
                return_value="converted"
            )
            with patch.dict(
                sys.modules,
                {
                    "art": art_module,
                    "art.langgraph": langgraph_module,
                    "art.langgraph.llm_wrapper": llm_wrapper_module,
                },
            ):
                wrapped = _wrap_rollout_with_cleanup(model, rollout)
                result = await wrapped()

        self.assertEqual(result, "converted")
        model.get_inference_name.assert_called_once_with()
        self.assertEqual(add_thread.call_args.args[3], "qwen3-vl@408")


class Stage1SelectionTests(unittest.TestCase):
    def test_accuracy_floor_rejects_high_reward(self):
        incumbent = evaluation(accuracy=0.80, reward=0.90)
        candidate = evaluation(accuracy=0.79, reward=1.00)
        self.assertFalse(_is_better_evaluation(candidate, incumbent))

    def test_reward_breaks_accuracy_tie(self):
        incumbent = evaluation(accuracy=0.80, reward=0.60)
        candidate = evaluation(accuracy=0.80, reward=0.61)
        self.assertTrue(_is_better_evaluation(candidate, incumbent))

    def test_reward_wins_within_half_percentage_point(self):
        incumbent = evaluation(accuracy=0.80, reward=0.60)
        candidate = evaluation(accuracy=0.795, reward=0.62)
        self.assertTrue(_is_better_evaluation(candidate, incumbent))
        self.assertFalse(_is_better_evaluation(incumbent, candidate))

    def test_historical_floor_does_not_drift_with_selected_accuracy(self):
        state = {}
        config = Stage1StabilityConfig()
        for step, accuracy, reward in [(1, .80, .60), (2, .796, .62), (3, .792, .64)]:
            _select_stage1_candidates(state, state.get("selection_candidates", []) + [
                {**evaluation(accuracy=accuracy, reward=reward), "checkpoint_step": step}
            ], config)
        self.assertEqual(state["best_checkpoint_step"], 2)
        self.assertEqual(state["accuracy_reference"], .80)
        self.assertEqual(state["accuracy_reference_checkpoint_step"], 1)

    def test_rising_floor_reselects_retained_middle_candidate(self):
        state = {}
        config = Stage1StabilityConfig()
        for step, accuracy, reward in [(1, .800, .64), (2, .804, .62), (3, .808, .60)]:
            _select_stage1_candidates(state, state.get("selection_candidates", []) + [
                {**evaluation(accuracy=accuracy, reward=reward), "checkpoint_step": step}
            ], config)
        self.assertEqual(state["best_checkpoint_step"], 2)
        self.assertEqual({p["checkpoint_step"] for p in state["selection_candidates"]}, {2, 3})

    def test_frontier_is_protected_from_pruning_and_follows_promotion(self):
        state = {}
        _select_stage1_candidates(state, [
            {**evaluation(accuracy=.800, reward=.64), "checkpoint_step": 1},
            {**evaluation(accuracy=.804, reward=.62), "checkpoint_step": 2},
        ], Stage1StabilityConfig())
        _replace_stage1_candidate_step(state, 1, 4)
        state["best_checkpoint_step"] = 4
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "stage1_state.json").write_text(json.dumps(state))
            self.assertEqual(_checkpoint_references(root), {2, 4})

    def test_reward_only_degradation_triggers_rollback(self):
        state = {"best_validation": evaluation(accuracy=.80, reward=.60), "accuracy_reference": .80}
        decisions = [_observe_stage1_stability(
            state, evaluation(accuracy=.80, reward=.58), step,
            Stage1StabilityConfig(), improved=False,
        ) for step in (1, 2, 3)]
        self.assertEqual(decisions, [False, False, True])
        self.assertEqual(state["validation_history"][-1]["rollback_reasons"], ["reward"])

    def test_reward_improvement_cannot_mask_accuracy_violation(self):
        state = {"best_validation": evaluation(accuracy=.80, reward=.60), "accuracy_reference": .80}
        decisions = [_observe_stage1_stability(
            state, evaluation(accuracy=.79, reward=.65), step,
            Stage1StabilityConfig(), improved=True,
        ) for step in (1, 2, 3)]
        self.assertEqual(decisions, [False, False, True])
        self.assertEqual(state["validation_history"][-1]["rollback_reasons"], ["accuracy"])

    def test_small_reward_fluctuations_do_not_trigger_rollback(self):
        state = {"best_validation": evaluation(accuracy=.80, reward=.60)}
        for step in range(10):
            self.assertFalse(_observe_stage1_stability(
                state, evaluation(accuracy=.799, reward=.595), step,
                Stage1StabilityConfig(), improved=False,
            ))

    def test_reward_recovery_clears_consecutive_degradation(self):
        state = {"best_validation": evaluation(accuracy=.80, reward=.60)}
        for step, reward in enumerate([.58, .60, .58]):
            self.assertFalse(_observe_stage1_stability(
                state, evaluation(accuracy=.80, reward=reward), step,
                Stage1StabilityConfig(), improved=False,
            ))
        self.assertEqual(state["consecutive_reward_degraded_validations"], 1)

    def test_legacy_migration_keeps_promoted_copy_and_training_progress(self):
        config = Stage1StabilityConfig()
        state = {
            "best_checkpoint_step": 9,
            "best_validation": evaluation(accuracy=.80, reward=.60),
            "last_validation_step": 9,
            "last_validation": evaluation(accuracy=.80, reward=.60),
            "coverage_cursor": 3000, "completed_batches": 3000,
            "current_learning_rate": 6.25e-7,
            "restart_required_after_rollback": True,
            "consecutive_degraded_validations": 3,
            "pending": {"batch": 1},
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "checkpoints" / "0009").mkdir(parents=True)
            (root / "pareto_history.jsonl").write_text(json.dumps({
                **evaluation(accuracy=.80, reward=.60), "checkpoint_step": 4, "stage": 1,
            }) + "\n")
            self.assertTrue(_migrate_stage1_selection(state, root, config))
            migrated = json.loads(json.dumps(state))
            self.assertFalse(_migrate_stage1_selection(state, root, config))
            self.assertEqual(state, migrated)
        self.assertEqual(state["best_checkpoint_step"], 9)
        self.assertEqual(state["coverage_cursor"], 3000)
        self.assertEqual(state["completed_batches"], 3000)
        self.assertEqual(state["current_learning_rate"], 6.25e-7)
        self.assertTrue(state["restart_required_after_rollback"])
        self.assertEqual(state["pending"], {"batch": 1})
        self.assertEqual(state["consecutive_degraded_validations"], 0)

    def test_migration_refuses_unavailable_historical_floor(self):
        state = {"best_validation": evaluation(accuracy=.90, reward=.60), "best_checkpoint_step": 1}
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "No retained"):
                _migrate_stage1_selection(state, Path(directory), Stage1StabilityConfig())

    def test_migration_allows_only_policy_related_legacy_setting_changes(self):
        config = Stage1StabilityConfig()
        from dataclasses import asdict
        legacy = {k: v for k, v in asdict(config).items() if k != "reward_drop_tolerance"}
        legacy["accuracy_drop_tolerance"] = .01
        with tempfile.TemporaryDirectory() as directory:
            state = {"stability_config": legacy}
            self.assertTrue(_migrate_stage1_selection(state, Path(directory), config))
            state = {"stability_config": {**legacy, "degradation_patience": 99}}
            with self.assertRaises(SystemExit):
                _migrate_stage1_selection(state, Path(directory), config)

    def test_stage1_and_stage2_have_independent_accuracy_tolerances(self):
        config = _load_train_config(SCRIPT_PATH.parent / "train.json")
        self.assertEqual(config["stage1_stability"]["accuracy_drop_tolerance"], .005)
        self.assertEqual(config["stage1_stability"]["reward_drop_tolerance"], .01)
        self.assertEqual(config["stage2"]["min_accuracy"], .75)

    def test_single_validation_dip_does_not_trigger_rollback(self):
        state = {
            "best_validation": evaluation(accuracy=0.90, reward=0.60),
            "validation_accuracy_ewma": 0.90,
        }
        config = Stage1StabilityConfig(degradation_patience=3)
        triggered = _observe_stage1_stability(
            state,
            evaluation(accuracy=0.88, reward=0.55),
            4,
            config,
            improved=False,
        )
        self.assertFalse(triggered)
        self.assertEqual(state["consecutive_degraded_validations"], 1)

    def test_three_persistent_dips_trigger_rollback(self):
        state = {
            "best_validation": evaluation(accuracy=0.90, reward=0.60),
            "validation_accuracy_ewma": 0.90,
        }
        config = Stage1StabilityConfig(degradation_patience=3)
        decisions = [
            _observe_stage1_stability(
                state,
                evaluation(accuracy=0.88, reward=0.55),
                step,
                config,
                improved=False,
            )
            for step in (4, 5, 6)
        ]
        self.assertEqual(decisions, [False, False, True])


class ValidationQualityGateTests(unittest.IsolatedAsyncioTestCase):
    async def test_invalid_attempt_is_retried_and_only_success_is_recorded(self):
        failed = {
            **evaluation(accuracy=0.0, reward=-1.0, invalid=1.0),
            "mean_tool_calls": 0.0,
        }
        accepted = {
            **evaluation(accuracy=0.8, reward=0.6, invalid=0.1),
            "mean_tool_calls": 2.0,
        }
        runtime = SimpleNamespace(
            validation_max_attempts=3,
            validation_max_invalid_rollout_rate=0.25,
        )
        model = SimpleNamespace(get_step=AsyncMock(return_value=12))
        with (
            patch(
                "Train.LangChain_Agent_RL._evaluate_model",
                AsyncMock(side_effect=[([], failed), ([], accepted)]),
            ) as evaluate_model,
            patch("Train.LangChain_Agent_RL._append_scalar_metrics") as append,
            patch("Train.LangChain_Agent_RL._record_pareto_point") as record,
        ):
            result, step = await _evaluate_and_record(
                None,
                model,
                [],
                runtime,
                SimpleNamespace(),
                stage=1,
                event_name="stage1",
            )

        self.assertEqual(evaluate_model.await_count, 2)
        self.assertEqual(result, accepted)
        self.assertEqual(step, 12)
        append.assert_called_once()
        record.assert_called_once()

    async def test_repeated_invalid_attempts_fail_without_publishing(self):
        failed = {
            **evaluation(accuracy=0.0, reward=-1.0, invalid=1.0),
            "mean_tool_calls": 0.0,
        }
        runtime = SimpleNamespace(
            validation_max_attempts=2,
            validation_max_invalid_rollout_rate=0.25,
        )
        with (
            patch(
                "Train.LangChain_Agent_RL._evaluate_model",
                AsyncMock(side_effect=[([], failed), ([], failed)]),
            ),
            patch("Train.LangChain_Agent_RL._append_scalar_metrics") as append,
            patch("Train.LangChain_Agent_RL._record_pareto_point") as record,
        ):
            with self.assertRaisesRegex(RuntimeError, "validation failed after 2"):
                await _evaluate_and_record(
                    None,
                    SimpleNamespace(),
                    [],
                    runtime,
                    SimpleNamespace(),
                    stage=1,
                    event_name="stage1",
                )

        append.assert_not_called()
        record.assert_not_called()

    def test_pareto_frontier_excludes_invalid_validation_points(self):
        valid = {
            "event_id": "valid",
            "classification_accuracy": 0.8,
            "mean_tool_calls": 2.0,
            "invalid_rollout_rate": 0.1,
        }
        invalid = {
            "event_id": "invalid",
            "classification_accuracy": 0.0,
            "mean_tool_calls": 0.0,
            "invalid_rollout_rate": 1.0,
        }

        frontier = _pareto_frontier(
            [valid, invalid], max_invalid_rollout_rate=0.25
        )

        self.assertEqual(frontier, [valid])


class Stage2FixedPenaltyConfigTests(unittest.TestCase):
    def test_fixed_penalty_defaults_to_five(self):
        config = Stage2TrainingConfig()
        config.validate()
        self.assertEqual(config.error_penalty, 5.0)
        self.assertFalse(hasattr(rl, "_stage2_accuracy_update"))

    def test_full_validation_runs_every_ten_percent(self):
        self.assertEqual(Stage2TrainingConfig().validation_markers(4160),
                         (416, 832, 1248, 1664, 2080, 2496, 2912, 3328, 3744, 4160))
        self.assertEqual(Stage2TrainingConfig().validation_markers(2), (1, 2))

    def test_config_rejects_invalid_fixed_parameters(self):
        for name in ("learning_rate", "error_penalty"):
            for value in (0.0, -.1, float("nan"), float("inf")):
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                    replace(Stage2TrainingConfig(), **{name: value}).validate()
        for fractions in ((), (.5, .4, 1.), (.5,), (float("nan"), 1.)):
            with self.subTest(fractions=fractions), self.assertRaises(ValueError):
                Stage2TrainingConfig(validation_fractions=fractions).validate()

    def test_pending_batch_commit_advances_once_without_controller_state(self):
        state = {"sample_cursor": 0, "completed_batches": 0,
            "pending": {"checkpoint_step": 1, "next_cursor": 416, "validation_due": True,
                "validation_index": 0, "validation_fraction": .1, "error_penalty": 5.0}}
        state = json.loads(json.dumps(state))
        self.assertEqual(rl._reconcile_stage2_pending(state, latest_checkpoint_step=2), "committed")
        self.assertEqual(state["sample_cursor"], 416)
        self.assertEqual(state["completed_batches"], 1)
        self.assertEqual(state["validation_pending"]["error_penalty"], 5.0)
        self.assertNotIn("recent_correctness", state)
        self.assertIsNone(rl._reconcile_stage2_pending(state, latest_checkpoint_step=2))
        self.assertEqual(state["completed_batches"], 1)

    def test_failed_optimizer_commit_does_not_advance_data(self):
        state = {"sample_cursor": 0, "completed_batches": 0,
                 "pending": {"checkpoint_step": 1, "next_cursor": 8}}
        self.assertEqual(rl._reconcile_stage2_pending(state, latest_checkpoint_step=1), "retry")
        self.assertEqual(state["sample_cursor"], 0)
        self.assertEqual(state["completed_batches"], 0)
        self.assertIsNone(state["pending"])


class CheckpointPromotionTests(unittest.TestCase):
    def test_selected_checkpoint_is_copied_to_monotonic_latest_step(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = SimpleNamespace(art_path=Path(directory))
            root = (
                runtime.art_path
                / ART_PROJECT
                / "models"
                / ART_MODEL_NAME
                / "checkpoints"
            )
            source = root / "0003"
            current = root / "0007"
            source.mkdir(parents=True)
            current.mkdir()
            (source / "adapter_model.safetensors").write_bytes(b"safe")
            (source / "optimizer.pt").write_bytes(b"optimizer")
            (source / "scheduler.pt").write_bytes(b"scheduler")
            (current / "adapter_model.safetensors").write_bytes(b"rejected")

            promoted = _promote_checkpoint(runtime, source_step=3, current_step=7)

            self.assertEqual(promoted, 8)
            self.assertEqual(
                (root / "0008" / "adapter_model.safetensors").read_bytes(), b"safe"
            )
            self.assertEqual(
                (current / "adapter_model.safetensors").read_bytes(), b"rejected"
            )
            self.assertEqual(
                (root / "0008" / "optimizer.pt").read_bytes(), b"optimizer"
            )
            self.assertEqual(
                (root / "0008" / "scheduler.pt").read_bytes(), b"scheduler"
            )

    def test_stage_exports_are_portable_and_exclude_optimizer_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = SimpleNamespace(art_path=root / "art", model_dir=root / "base")
            checkpoint = (
                runtime.art_path
                / ART_PROJECT
                / "models"
                / ART_MODEL_NAME
                / "checkpoints"
                / "0007"
            )
            checkpoint.mkdir(parents=True)
            (checkpoint / "adapter_model.safetensors").write_bytes(b"adapter")
            (checkpoint / "adapter_config.json").write_text(
                '{"r": 16}', encoding="utf-8"
            )
            (checkpoint / "optimizer.pt").write_bytes(b"large optimizer")
            export_root = root / "exports"
            with patch("Train.LangChain_Agent_RL.ADAPTER_EXPORT_ROOT", export_root):
                exported = _export_adapter_snapshot(
                    runtime,
                    stage=1,
                    checkpoint_step=7,
                    metrics={"classification_accuracy": 0.8},
                )
            self.assertEqual(exported, export_root / "stage1")
            self.assertTrue((exported / "adapter_model.safetensors").is_file())
            self.assertTrue((exported / "export_manifest.json").is_file())
            self.assertFalse((exported / "optimizer.pt").exists())


class TrainingStatePersistenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_optimizer_state_is_saved_and_restored(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = SimpleNamespace(art_path=Path(directory))
            checkpoint = (
                runtime.art_path
                / ART_PROJECT
                / "models"
                / ART_MODEL_NAME
                / "checkpoints"
                / "0002"
            )
            checkpoint.mkdir(parents=True)

            class Context:
                trainer = SimpleNamespace(lr_scheduler=None)

                def __init__(self):
                    self.loaded = None

                def save_optimizer_state(self, target):
                    (Path(target) / "optimizer.pt").write_bytes(b"state")

                async def load_optimizer_state(self, target):
                    self.loaded = Path(target)

            context = Context()
            backend = SimpleNamespace(
                _get_service=lambda model: SimpleNamespace(_state=context)
            )

            class Model:
                async def get_step(self):
                    return 2

            model = Model()
            await _save_training_state(backend, model, runtime, 2)
            restored = await _restore_training_state(backend, model, runtime)
            self.assertTrue(restored)
            self.assertEqual(context.loaded, checkpoint)

    def test_best_and_safe_state_steps_are_retained(self):
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            (model_dir / "stage1_state.json").write_text(
                '{"best_checkpoint_step": 4, "baseline_checkpoint_step": 0}',
                encoding="utf-8",
            )
            (model_dir / "stage2_state.json").write_text(
                '{"best_safe_checkpoint_step": 9, "rollback_source_checkpoint_step": 4}',
                encoding="utf-8",
            )
            self.assertEqual(_checkpoint_references(model_dir), {0, 4, 9})

    def test_historical_validation_steps_do_not_disable_pruning(self):
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            (model_dir / "stage2_state.json").write_text(
                """{
                    "last_checkpoint_step": 20,
                    "best_safe_checkpoint_step": 18,
                    "validation_history": [
                        {"checkpoint_step": 2},
                        {"checkpoint_step": 5},
                        {"checkpoint_step": 11}
                    ]
                }""",
                encoding="utf-8",
            )
            (model_dir / "pareto_frontier.json").write_text(
                '{"points": [{"checkpoint_step": 3}]}', encoding="utf-8"
            )
            self.assertEqual(_checkpoint_references(model_dir), {18, 20})

    def test_scalar_metrics_log_drops_multimodal_payloads(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = SimpleNamespace(art_path=Path(directory))
            _append_scalar_metrics(
                runtime,
                split="val",
                step=3,
                metrics={
                    "accuracy": 0.75,
                    "image_payload": "data:image/png;base64,huge",
                },
            )
            metrics_path = (
                runtime.art_path
                / ART_PROJECT
                / "models"
                / ART_MODEL_NAME
                / "training_metrics.jsonl"
            )
            content = metrics_path.read_text(encoding="utf-8")
            self.assertIn('"accuracy": 0.75', content)
            self.assertNotIn("image_payload", content)

    def test_temporary_langgraph_rollout_logs_are_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "rollout-id"
            log_path.write_bytes(b"events")
            Path(f"{log_path}.pkl").write_bytes(b"images")

            _remove_langgraph_rollout_logs(log_path)

            self.assertFalse(log_path.exists())
            self.assertFalse(Path(f"{log_path}.pkl").exists())


class AgentFlowUtilsTests(unittest.TestCase):
    """Unified agent-flow helpers now live in Utils/Langchain_Agent.py."""

    def test_agent_llm_kwargs_come_from_merged_settings(self):
        settings = agent_settings()
        kwargs = agent_llm_kwargs()
        self.assertEqual(
            kwargs["temperature"], float(settings["validation_temperature"])
        )
        self.assertEqual(kwargs["top_p"], float(settings["top_p"]))
        self.assertEqual(
            kwargs["presence_penalty"], float(settings["presence_penalty"])
        )
        self.assertEqual(kwargs["max_tokens"], int(settings["max_completion_tokens"]))
        self.assertEqual(kwargs["logprobs"], bool(settings.get("logprobs", False)))
        self.assertEqual(kwargs["extra_body"]["top_k"], int(settings["top_k"]))
        self.assertFalse(kwargs["extra_body"]["enable_thinking"])
        self.assertEqual(kwargs["model_kwargs"], {"parallel_tool_calls": False})

    def test_agent_llm_kwargs_overrides(self):
        kwargs = agent_llm_kwargs({"temperature": 0.9, "logprobs": True})
        self.assertEqual(kwargs["temperature"], 0.9)
        self.assertTrue(kwargs["logprobs"])

    def test_agent_recursion_limit_derived_from_budget(self):
        self.assertEqual(
            agent_recursion_limit(),
            int(agent_settings()["max_tool_calls"]) * 3 + 6,
        )

    def test_window_middleware_validation(self):
        with self.assertRaises(ValueError):
            RecentTcropAImagesMiddleware(0)
        self.assertEqual(RecentTcropAImagesMiddleware(6).max_images, 6)

    def test_run_langchain_agent_uses_recursion_limit_and_fresh_thread(self):
        from unittest.mock import Mock

        class FakeImage:
            def save(self, buffer, format):
                buffer.write(b"png")

        agent = Mock()
        agent.invoke.return_value = {
            "structured_response": {
                "is_anomaly": False,
                "confidence": 0.9,
                "defect_type": None,
                "regions": [],
            }
        }
        answer = run_langchain_agent(agent, [FakeImage()])
        self.assertFalse(answer.is_anomaly)
        invoke_config = agent.invoke.call_args.kwargs["config"]
        self.assertEqual(invoke_config["recursion_limit"], agent_recursion_limit())
        self.assertIn("thread_id", invoke_config["configurable"])

    def test_eval_base_profile_uses_original_decoding(self):
        self.assertEqual(eval_mode(), "base")
        settings = evaluation_agent_settings()
        self.assertEqual(int(settings["recent_tcrop_a_images"]), 0)
        kwargs = agent_llm_kwargs(settings=settings)
        for key in ("top_p", "presence_penalty", "logprobs", "max_tokens"):
            self.assertNotIn(key, kwargs)
        self.assertNotIn("top_k", kwargs["extra_body"])
        self.assertEqual(kwargs["temperature"], 0.0)

    def test_rl_profile_keeps_rl_decoding(self):
        rl_kwargs = agent_llm_kwargs(settings=agent_settings())
        self.assertEqual(
            rl_kwargs["extra_body"]["top_k"], int(agent_settings()["top_k"])
        )
        self.assertEqual(
            rl_kwargs["max_tokens"], int(agent_settings()["max_completion_tokens"])
        )
        self.assertEqual(
            rl_kwargs["presence_penalty"], float(agent_settings()["presence_penalty"])
        )


class MultimodalHistoryTokenizationTests(unittest.TestCase):
    def test_each_tokenized_result_keeps_its_own_history_images(self):
        primary = SimpleNamespace(
            messages_and_choices=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "primary.png"}}
                    ],
                }
            ]
        )
        additional = SimpleNamespace(
            messages_and_choices=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "primary.png"}}
                    ],
                },
                {
                    "role": "tool",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "crop.png"}}
                    ],
                },
            ]
        )
        self.assertEqual(_history_image_urls(primary), ["primary.png"])
        self.assertEqual(_history_image_urls(additional), ["primary.png", "crop.png"])

        original = Mock(side_effect=[SimpleNamespace(), SimpleNamespace()])
        attach = Mock()
        wrapper = _build_multimodal_trajectory_tokenizer(
            original,
            SimpleNamespace(min_pixels=1024, max_pixels=2048),
        )
        with patch("Train.LangChain_Agent_RL._attach_qwen3_vl_inputs", attach):
            first = wrapper("tokenizer", "processor", primary, 1.0, False, "traj")
            second = wrapper("tokenizer", "processor", additional, 1.0, False, "traj")

        self.assertIs(original.call_args_list[0].args[2], primary)
        self.assertIs(original.call_args_list[1].args[2], additional)
        self.assertIsNone(original.call_args_list[0].args[1])
        self.assertIsNone(original.call_args_list[1].args[1])
        self.assertIs(attach.call_args_list[0].args[0], first)
        self.assertIs(attach.call_args_list[0].args[3], primary)
        self.assertIs(attach.call_args_list[1].args[0], second)
        self.assertIs(attach.call_args_list[1].args[3], additional)


def metrics(accuracy=0.8, calls=2.0):
    return {
        "classification_accuracy": accuracy,
        "mean_tool_calls": calls,
        "mean_performance_reward": 0.6,
        "invalid_rollout_rate": 0.0,
        "sample_count": 4.0,
    }


def checkpoint(root, step, weight=b"safe"):
    path = root / f"{step:04d}"
    path.mkdir(parents=True, exist_ok=True)
    (path / "adapter_model.safetensors").write_bytes(weight)
    (path / "adapter_config.json").write_text("{}")
    (path / "optimizer.pt").write_bytes(b"optimizer-" + weight)
    (path / "scheduler.pt").write_bytes(b"scheduler-" + weight)
    return path


def policy_point(*, accuracy=.80, reward=.60, calls=2.0, samples=780.0):
    return {
        "classification_accuracy": accuracy,
        "mean_performance_reward": reward,
        "mean_tool_calls": calls,
        "sample_count": samples,
    }


class Stage2ValidationScheduleTests(unittest.TestCase):
    def fixture(self, cursor=1968):
        old_policy = {
            "reward_policy": "tool_calls_fixed_error_penalty_v6", "min_accuracy": .75,
            "training_config": json.loads(json.dumps(asdict(Stage2TrainingConfig(
                validation_fractions=(.1, .25, .5, .75, 1.))))),
            "reference": {"weight_sha256": "fixed-stage1"}, "kl_coefficient": .02,
        }
        state = {
            "policy_config": old_policy, "sample_cursor": cursor,
            "completed_batches": 246, "last_checkpoint_step": 4391,
            "best_safe_checkpoint_step": 4275, "best_safe_validation": metrics(),
            "next_validation_index": 2, "validation_pending": None, "pending": None,
            "validation_history": [{"sample_cursor": 416}, {"sample_cursor": 1040}],
        }
        expected = copy.deepcopy(old_policy)
        expected["training_config"]["validation_fractions"] = list(rl.STAGE2_VALIDATION_FRACTIONS)
        return state, expected

    def test_schedule_change_preserves_all_training_progress_and_skips_past_nodes(self):
        state, expected = self.fixture()
        before = copy.deepcopy(state)
        self.assertTrue(rl._migrate_stage2_validation_schedule(state, expected, total_samples=4160))
        self.assertEqual(state["next_validation_index"], 4)
        self.assertEqual(state["validation_schedule_history"][-1]["next_validation_cursor"], 2080)
        for key, value in before.items():
            if key not in ("policy_config", "next_validation_index"):
                self.assertEqual(state[key], value, key)
        after = copy.deepcopy(state)
        self.assertFalse(rl._migrate_stage2_validation_schedule(state, expected, total_samples=4160))
        self.assertEqual(state, after)

    def test_pending_old_validation_is_preserved_even_if_removed_from_new_plan(self):
        state, expected = self.fixture(cursor=1040)
        marker = {"sample_cursor": 1040, "checkpoint_step": 4391,
                  "validation_fraction": .25, "validation_index": 1, "error_penalty": 5.0}
        state["validation_pending"] = copy.deepcopy(marker)
        rl._migrate_stage2_validation_schedule(state, expected, total_samples=4160)
        self.assertEqual(state["validation_pending"], marker)
        self.assertEqual(state["next_validation_index"], 2)
        self.assertEqual(state["validation_schedule_history"][-1]["next_validation_cursor"], 1248)

    def test_pending_batch_must_be_reconciled_before_schedule_migration(self):
        state, expected = self.fixture(cursor=1032)
        state["pending"] = {
            "checkpoint_step": 4391, "next_cursor": 1040, "validation_due": True,
            "validation_index": 1, "validation_fraction": .25, "error_penalty": 5.0,
        }
        before = copy.deepcopy(state)
        with self.assertRaisesRegex(RuntimeError, "Reconcile"):
            rl._migrate_stage2_validation_schedule(state, expected, total_samples=4160)
        self.assertEqual(state, before)
        self.assertEqual(rl._reconcile_stage2_pending(state, latest_checkpoint_step=4392), "committed")
        rl._migrate_stage2_validation_schedule(state, expected, total_samples=4160)
        self.assertEqual(state["sample_cursor"], 1040)
        self.assertNotIn("recent_correctness", state)
        self.assertEqual(state["validation_pending"]["checkpoint_step"], 4392)
        self.assertEqual(state["next_validation_index"], 2)

    def test_validation_change_does_not_allow_training_or_reference_changes(self):
        state, expected = self.fixture()
        changes = [
            ("min_accuracy", .76), ("kl_coefficient", .03),
            ("reward_policy", "different"), ("reference", {"weight_sha256": "changed"}),
        ]
        for key, value in changes:
            candidate = copy.deepcopy(expected);candidate[key] = value
            with self.subTest(key=key):
                self.assertFalse(rl._stage2_policy_allows_schedule_change(state["policy_config"], candidate))
                with self.assertRaisesRegex(SystemExit, "beyond the validation schedule"):
                    rl._migrate_stage2_validation_schedule(state, candidate, total_samples=4160)
        for key in ("learning_rate", "error_penalty"):
            candidate = copy.deepcopy(expected);candidate["training_config"][key] *= 2
            with self.subTest(key=key):
                self.assertFalse(rl._stage2_policy_allows_schedule_change(state["policy_config"], candidate))
        self.assertFalse(rl._stage2_policy_allows_schedule_change(None, expected))

    def test_exact_current_node_is_not_replayed(self):
        state, expected = self.fixture(cursor=2080)
        rl._migrate_stage2_validation_schedule(state, expected, total_samples=4160)
        self.assertEqual(state["next_validation_index"], 5)
        self.assertEqual(state["validation_schedule_history"][-1]["next_validation_cursor"], 2496)


class Stage2FinalSelectionTests(unittest.TestCase):
    def test_completed_selection_journal_is_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = SimpleNamespace(art_path=Path(directory))
            model_dir = rl._model_art_dir(runtime)
            checkpoint(model_dir / "checkpoints", 1)
            checkpoint(model_dir / "checkpoints", 3)
            path = model_dir / rl.STAGE2_STATE_FILE
            state = {"selection_pending": {
                "source_checkpoint_step": 1, "rejected_checkpoint_step": 2,
                "target_checkpoint_step": 3,
                "state_updates": {"complete": True, "outcome": "no_improvement"}}}
            with patch.object(rl, "_promote_checkpoint") as promote:
                rl._finish_stage2_selection(runtime, state, path)
                rl._finish_stage2_selection(runtime, state, path)
            promote.assert_not_called()
            self.assertTrue(state["complete"])
            self.assertNotIn("selection_pending", json.loads(path.read_text()))

    def test_pruning_keeps_fixed_reference_and_selected_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            (model_dir / rl.STAGE2_STATE_FILE).write_text(json.dumps({
                "stage1_checkpoint_step": 1, "last_checkpoint_step": 20,
                "best_safe_checkpoint_step": 18}))
            self.assertEqual(rl._checkpoint_references(model_dir), {1, 18, 20})


class Stage2EntryPointTests(unittest.TestCase):
    def test_original_entry_point_dispatches_only_stage2_with_new_config_without_starting_services(self):
        samples = [rl.InspectionSample(f"{i}.jpg", "part", i % 2, sample_id=str(i)) for i in range(4)]
        train = AsyncMock(return_value=(False, 0))
        config = rl._load_train_config(rl.DEFAULT_TRAIN_CONFIG)
        config["paths"]["model_dir"] = self.enterContext(tempfile.TemporaryDirectory())
        with (
            patch.object(rl, "_load_train_config", return_value=config),
            patch.object(rl, "_require_runtime_dependencies"),
            patch.object(rl, "configure_runtime_environment"),
            patch.object(rl, "_terminate_local_port_listeners"),
            patch.object(rl, "_assert_local_port_available"),
            patch.object(rl, "_automatic_stage_sequence", return_value=(2,)),
            patch.object(rl, "_load_samples", return_value=samples),
            patch.object(rl, "run_train_command", train),
        ):
            self.assertEqual(rl.main(), 0)
        train.assert_awaited_once()
        args, kwargs = train.call_args
        self.assertIsInstance(args[4], rl.Stage2TrainingConfig)
        self.assertEqual(args[4].error_penalty, 5.0)
        self.assertEqual(kwargs["stage"], 2)
        self.assertEqual(kwargs["groups_per_step"], 8)
        self.assertEqual(kwargs["min_accuracy"], .75)
        self.assertNotIn("stage2_stability", kwargs)


class Stage2TrainingFlowTests(unittest.IsolatedAsyncioTestCase):
    def assert_fixed_penalty(self, state):
        self.assertEqual(state["policy_config"]["training_config"]["error_penalty"], 5.0)
        for key in ("error_penalty", "recent_accuracy", "recent_correctness"):
            self.assertNotIn(key, state)

    async def simulate(self, *, cap=None, no_improvement=False, change_reference_on_resume=None, training_failures=0, comparable_rollouts=False, change_baseline_on_resume=False, interrupt_final_selection=False, full_accuracy=.8, full_reward=.6, candidate_calls=1.8, resume_after_pause=False, no_variance=False, new_validation_fractions=None, pause_validation=False):
        with tempfile.TemporaryDirectory() as directory:
            runtime = replace(
                rl._runtime_from_json_config(rl._load_train_config(rl.DEFAULT_TRAIN_CONFIG)),
                art_path=Path(directory),
            )
            model_dir = rl._model_art_dir(runtime)
            root = model_dir / "checkpoints"
            checkpoint(root, 1)
            samples = [rl.InspectionSample(f"{i}.jpg", "part", i % 2, sample_id=str(i)) for i in range(4)]
            performance = rl.PerformanceRewardConfig()
            summary = {
                "model_name": rl.ART_MODEL_NAME, "checkpoint_step": 1,
                "classification_accuracy": .8, "validation_metrics": metrics(),
                "validation_sample_ids": [s.sample_id for s in samples],
                "performance_reward_config": asdict(performance),
                "adapter_config": {
                    "base_model": str(runtime.model_dir), "lora_rank": runtime.lora_rank,
                    "lora_alpha": runtime.lora_alpha, "lora_dropout": runtime.lora_dropout,
                    "lora_target_modules": list(runtime.lora_target_modules),
                    "max_sequence_length": runtime.max_sequence_length,
                    "packed_sequence_length": runtime.packed_sequence_length,
                    "load_in_4bit": runtime.load_in_4bit,
                    "load_in_8bit": runtime.load_in_8bit,
                    "load_in_16bit": runtime.load_in_16bit,
                },
            }
            (model_dir / rl.STAGE1_SUMMARY_FILE).write_text(json.dumps(summary))
            traces, rates, full_calls = [], [], []
            self.trained_groups = []
            self.promotions = []
            self.final_crash_state = None
            original_promote = rl._promote_checkpoint
            original_write = rl._write_json_atomic
            selection_crashed = False
            attempt = 0
            latest = 1
            remaining_training_failures = training_failures
            runtime_restarts = 0
            validation_paused = False

            def promote(*args, **kwargs):
                self.promotions.append(copy.deepcopy(kwargs))
                return original_promote(*args, **kwargs)

            def write_state(path, data):
                nonlocal selection_crashed
                if (
                    interrupt_final_selection and not selection_crashed
                    and data.get("completion_reason") == "single_epoch_complete"
                    and data.get("complete") and "selection_pending" not in data
                ):
                    selection_crashed = True
                    raise RuntimeError("simulated crash after final checkpoint promotion")
                return original_write(path, data)

            async def get_step():
                return latest

            model = SimpleNamespace(
                get_step=get_step, inference_base_url="http://test.invalid",
                get_inference_name=lambda: "test-adapter",
            )

            async def register(_):
                nonlocal latest, attempt
                latest = max(int(p.name) for p in root.iterdir() if p.name.isdigit())
                attempt += 1
                return None, backend, model

            async def train(*args, **kwargs):
                nonlocal latest, remaining_training_failures
                rates.append(kwargs["learning_rate"])
                self.trained_groups.extend(copy.deepcopy(args[1]))
                if remaining_training_failures:
                    remaining_training_failures -= 1
                    raise RuntimeError("CUDA error: unknown error")
                latest += 1
                path = checkpoint(root, latest, b"candidate")
                return SimpleNamespace(step=latest, checkpoint_path=path, metrics={
                    "data/step_num_gradient_steps": 1.0,
                    "train/raw_advantages": 1.0,
                })

            backend = SimpleNamespace(train=train, close=AsyncMock())

            async def gather(art, model, batch, runtime, reward, **kwargs):
                traces.append((attempt, [s.sample_id for s in batch]))
                if comparable_rollouts:
                    groups = []
                    for sample in batch:
                        prediction = {"is_anomaly": bool(sample.label), "confidence": .9, "regions": []}
                        answers = []
                        for calls in (3, 2):
                            result = reward(sample.reward_payload(), prediction, {"tool_calls": calls})
                            answers.append(SimpleNamespace(
                                reward=result["reward"],
                                metrics={**result["metrics"], "tool_calls": calls}, metadata={},
                            ))
                        groups.append(SimpleNamespace(trajectories=answers))
                    return groups
                groups = []
                for sample in batch:
                    answers = []
                    for correct in (True, True if no_variance else False):
                        prediction = {"is_anomaly": bool(sample.label if correct else 1 - sample.label),
                                      "confidence": .9, "regions": []}
                        result = reward(sample.reward_payload(), prediction, {"tool_calls": 2})
                        answers.append(SimpleNamespace(reward=result["reward"],
                            metrics={**result["metrics"], "tool_calls": 2}, metadata={}))
                    groups.append(SimpleNamespace(trajectories=answers))
                return groups

            async def evaluate(*args, **kwargs):
                nonlocal validation_paused
                if pause_validation and not validation_paused:
                    validation_paused = True
                    raise RuntimeError("simulated pause before validation")
                self.assertEqual([s.sample_id for s in args[2]], [s.sample_id for s in samples])
                full_calls.append((attempt, kwargs["event_name"]))
                return {**metrics(full_accuracy, 2.0 if no_improvement else candidate_calls), "mean_performance_reward": full_reward}, latest

            with ExitStack() as stack:
                stack.enter_context(patch.object(rl, "ADAPTER_EXPORT_ROOT", Path(directory) / "exports"))
                for name, value in {
                    "_register_model": register, "_gather_groups": gather,
                    "_evaluate_and_record": evaluate,
                    "_save_training_state": AsyncMock(),
                    "_promote_checkpoint": promote, "_write_json_atomic": write_state,
                    "_append_scalar_metrics": lambda *a, **k: None,
                }.items():
                    stack.enter_context(patch.object(rl, name, side_effect=value))
                outcomes = []
                for _ in range(4):
                    try:
                        outcome = await rl.run_train_command(
                            samples, samples, runtime, performance,
                            rl.Stage2TrainingConfig(validation_fractions=(
                                new_validation_fractions if _ > 0 and new_validation_fractions is not None
                                else (.5, 1.0)
                            )),
                            stage=2, max_steps_per_run=cap, groups_per_step=1,
                            rollouts_per_group=2, seed=7, validation_samples=None,
                            validation_seed=9, validate_every_epochs=1, coverage_epochs=1,
                            hard_mining_epochs=1, hard_fraction=.25,
                            stage1_stability=rl.Stage1StabilityConfig(), min_accuracy=.75,
                        )
                    except rl._TrainingProcessRestart:
                        runtime_restarts += 1
                        interrupted = json.loads((model_dir / rl.STAGE2_STATE_FILE).read_text())
                        self.assertEqual(interrupted["training_runtime_restart_count"], runtime_restarts)
                        self.assertEqual(interrupted["sample_cursor"], 0)
                        self.assertEqual(interrupted["completed_batches"], 0)
                        self.assertEqual(interrupted["pending"]["checkpoint_step"], 1)
                        continue
                    except RuntimeError as error:
                        if str(error) == "simulated pause before validation":
                            continue
                        if str(error) != "simulated crash after final checkpoint promotion":
                            raise
                        self.final_crash_state = json.loads((model_dir / rl.STAGE2_STATE_FILE).read_text())
                        target = root / f"{self.final_crash_state['selection_pending']['target_checkpoint_step']:04d}"
                        self.assertEqual((target / "adapter_model.safetensors").read_bytes(), b"safe")
                        self.assertTrue((target / "optimizer.pt").is_file())
                        continue
                    outcomes.append(outcome)
                    state = json.loads((model_dir / rl.STAGE2_STATE_FILE).read_text())
                    if change_reference_on_resume and len(outcomes) == 1:
                        (root / "0001" / change_reference_on_resume).write_bytes(b"changed-reference")
                        continue
                    if change_baseline_on_resume and len(outcomes) == 1:
                        changed_summary = copy.deepcopy(summary)
                        changed_summary["validation_metrics"]["mean_tool_calls"] = 2.2
                        (model_dir / rl.STAGE1_SUMMARY_FILE).write_text(json.dumps(changed_summary))
                        self.assertEqual((root / "0001/adapter_model.safetensors").read_bytes(), b"safe")
                        continue
                    if outcome[0] or not resume_after_pause:
                        break
                exported = Path(directory) / "exports/stage2"
                self.export_manifest = (
                    json.loads((exported / "export_manifest.json").read_text())
                    if (exported / "export_manifest.json").is_file() else None
                )
                self.exported_weight = (
                    (exported / "adapter_model.safetensors").read_bytes()
                    if (exported / "adapter_model.safetensors").is_file() else None
                )
                return copy.deepcopy((state, traces, rates, full_calls, outcomes))

    async def test_fixed_call_and_error_costs_reach_optimizer(self):
        state, _, rates, full_calls, outcomes = await self.simulate(comparable_rollouts=True)
        self.assertEqual(outcomes, [(True, 4)])
        self.assertEqual(rates, [5e-7] * 4)
        self.assertEqual(len(full_calls), 2)
        self.assert_fixed_penalty(state)
        self.assertTrue(all(item.metrics["error_penalty"] == 5.0
            for group in self.trained_groups for item in group.trajectories))
        for group in self.trained_groups:
            expensive, cheap = group.trajectories
            self.assertAlmostEqual(cheap.reward - expensive.reward, 1.0)
            self.assertEqual(cheap.metrics["classification_error_penalty"], 0.0)
            self.assertEqual(cheap.reward, -2.0)

    async def test_fixed_error_penalty_does_not_change_on_low_accuracy_batches(self):
        state, _, _, _, outcomes = await self.simulate()
        self.assertEqual(outcomes, [(True, 4)])
        self.assert_fixed_penalty(state)
        errors = [item for group in self.trained_groups for item in group.trajectories
                  if item.metrics["classification_correct"] == 0]
        correct = [item for group in self.trained_groups for item in group.trajectories
                   if item.metrics["classification_correct"] == 1]
        self.assertEqual(len(errors), 4)
        self.assertEqual({item.reward for item in errors}, {-7.0})
        self.assertEqual({item.reward for item in correct}, {-2.0})
        self.assertEqual({item.metrics["error_penalty"] for item in errors + correct}, {5.0})

    async def test_75_percent_is_accepted_despite_lower_composite_score(self):
        state, _, _, _, outcomes = await self.simulate(full_accuracy=.75, full_reward=.2)
        self.assertEqual(outcomes, [(True, 4)])
        self.assertTrue(state["improvement_achieved"])
        self.assertEqual(state["final_validation"]["classification_accuracy"], .75)
        self.assertEqual(self.exported_weight, b"candidate")

    async def test_below_floor_never_rewinds_reduces_lr_or_repeats_validation(self):
        state, traces, rates, full_calls, outcomes = await self.simulate(full_accuracy=.749, candidate_calls=1.0)
        self.assertEqual(outcomes, [(True, 4)])
        self.assertEqual(len(traces), 4)
        self.assertEqual(len({tuple(t[1]) for t in traces}), 4)
        self.assertEqual(rates, [5e-7] * 4)
        self.assertEqual(len(full_calls), 2)
        self.assertFalse(state["improvement_achieved"])
        self.assertEqual(state["outcome"], "no_improvement")
        self.assertTrue(all(not v["safe"] for v in state["validation_history"]))
        self.assertNotIn("rollback_history", state)
        self.assertNotIn("segment_anchor", state)
        self.assertEqual(self.exported_weight, b"safe")

    async def test_savings_smaller_than_five_percent_can_be_selected(self):
        state, _, _, _, outcomes = await self.simulate(full_accuracy=.76, candidate_calls=1.99)
        self.assertEqual(outcomes, [(True, 4)])
        self.assertTrue(state["improvement_achieved"])
        self.assertEqual(self.exported_weight, b"candidate")

    async def test_zero_variance_advances_cursor_without_optimizer(self):
        state, _, rates, full_calls, outcomes = await self.simulate(no_variance=True, no_improvement=True)
        self.assertEqual(outcomes, [(True, 4)])
        self.assertEqual(rates, [])
        self.assertEqual(state["sample_cursor"], 4)
        self.assert_fixed_penalty(state)
        self.assertEqual(len(full_calls), 2)

    async def test_fixed_penalty_and_sample_coverage_match_uninterrupted_resume(self):
        whole, traces, _, _, _ = await self.simulate()
        resumed, resumed_traces, rates, _, outcomes = await self.simulate(cap=2, resume_after_pause=True)
        self.assertEqual(outcomes, [(False, 2), (True, 2)])
        self.assert_fixed_penalty(whole)
        self.assert_fixed_penalty(resumed)
        self.assertEqual({item.metrics["error_penalty"] for group in self.trained_groups
                          for item in group.trajectories}, {5.0})
        self.assertEqual([t[1] for t in traces], [t[1] for t in resumed_traces])
        self.assertEqual(rates, [5e-7] * 4)

    async def test_validation_plan_change_resumes_without_replaying_samples(self):
        whole, original, _, _, _ = await self.simulate()
        resumed, traces, rates, checks, outcomes = await self.simulate(
            cap=2, resume_after_pause=True, new_validation_fractions=(.25, .5, .75, 1.0))
        self.assertEqual(outcomes, [(False, 2), (True, 2)])
        self.assertEqual([t[1] for t in traces], [t[1] for t in original])
        self.assertEqual(rates, [5e-7] * 4)
        self.assert_fixed_penalty(whole)
        self.assert_fixed_penalty(resumed)
        self.assertEqual([h["sample_cursor"] for h in resumed["validation_history"]], [2, 3, 4])
        self.assertEqual(len(checks), 3)
        self.assertEqual(len(resumed["validation_schedule_history"]), 1)

    async def test_removed_pending_validation_finishes_then_uses_new_next_node(self):
        state, traces, rates, checks, outcomes = await self.simulate(
            pause_validation=True, new_validation_fractions=(.75, 1.0))
        self.assertEqual(outcomes, [(True, 2)])
        self.assertEqual(len(traces), 4)
        self.assertEqual(rates, [5e-7] * 4)
        self.assertEqual([h["sample_cursor"] for h in state["validation_history"]], [2, 3, 4])
        self.assertEqual(len(checks), 3)
        self.assertTrue(state["complete"])

    async def test_cuda_retry_preserves_fixed_penalty_without_replaying_committed_data(self):
        state, traces, rates, _, outcomes = await self.simulate(training_failures=2)
        self.assertEqual(outcomes, [(True, 4)])
        self.assertEqual([t[1] for t in traces[:3]], [traces[0][1]] * 3)
        self.assertEqual(state["completed_batches"], 4)
        self.assert_fixed_penalty(state)
        self.assertEqual({item.metrics["error_penalty"] for group in self.trained_groups
                          for item in group.trajectories}, {5.0})
        self.assertNotIn("training_runtime_restart_count", state)
        self.assertEqual(rates, [5e-7] * 6)

    async def test_successful_rollouts_do_not_reset_failed_training_restart_limit(self):
        with self.assertRaisesRegex(RuntimeError, "training-runtime-errors.log"):
            await self.simulate(training_failures=3)

    async def test_resume_rejects_modified_fixed_reference_weights_or_config(self):
        for filename in ("adapter_model.safetensors", "adapter_config.json"):
            with self.subTest(filename=filename), self.assertRaisesRegex(SystemExit, "policy settings differ"):
                await self.simulate(cap=1, change_reference_on_resume=filename)

    async def test_resume_rejects_changed_stage1_validation_with_identical_weights(self):
        with self.assertRaisesRegex(SystemExit, "baseline validation changed"):
            await self.simulate(cap=1, change_baseline_on_resume=True)

    async def test_final_fallback_recovers_after_selection_write_crash(self):
        state, traces, rates, full_calls, outcomes = await self.simulate(
            no_improvement=True, interrupt_final_selection=True)
        journal = self.final_crash_state["selection_pending"]
        self.assertEqual(journal["source_checkpoint_step"], 1)
        self.assertEqual(journal["state_updates"]["outcome"], "no_improvement")
        self.assertEqual(len(self.promotions), 1)
        self.assertEqual(len(rates), 4)
        self.assertEqual(len(traces), 4)
        self.assertEqual(len(full_calls), 2)
        self.assertEqual(outcomes, [(True, 0)])
        self.assertNotIn("selection_pending", state)
        self.assertEqual(self.exported_weight, b"safe")

    async def test_no_savings_exports_explicit_stage1_fallback(self):
        state, _, _, _, outcomes = await self.simulate(no_improvement=True)
        self.assertEqual(outcomes, [(True, 4)])
        self.assertFalse(state["improvement_achieved"])
        self.assertEqual(state["final_validation"], metrics())
        self.assertEqual(state["outcome"], "no_improvement")
        self.assertEqual(self.export_manifest["selected_source_checkpoint_step"], 1)
        self.assertEqual(self.export_manifest["outcome"], "no_improvement")
        self.assertEqual(self.exported_weight, b"safe")


class Stage2FixedPenaltyRewardTests(unittest.TestCase):
    sample = {"label": 1, "bbox": [[0, 0, 100, 100]], "defect_type": ["scratch"]}
    prediction = {"is_anomaly": True, "confidence": .9, "regions": [{"bbox": [0, 0, 100, 100]}]}

    def score(self, calls, *, penalty=5.0, rollout=None, **changes):
        return stage2_reward(self.sample, {**self.prediction, **changes},
            {"tool_calls": calls, **(rollout or {})},
            performance_config=rl.PerformanceRewardConfig(), error_penalty=penalty)

    def test_every_call_costs_one_for_both_correct_and_wrong_answers(self):
        for label in (True, False):
            answers = [self.score(n, is_anomaly=label) for n in range(6)]
            for left, right in zip(answers, answers[1:]):
                self.assertEqual(left["reward"] - right["reward"], 1.0)

    def test_configured_penalty_controls_correctness_cost_tradeoff(self):
        self.assertGreater(self.score(0, penalty=1, is_anomaly=False)["reward"],
                           self.score(3, penalty=1)["reward"])
        self.assertLess(self.score(0, penalty=5, is_anomaly=False)["reward"],
                        self.score(3, penalty=5)["reward"])

    def test_localization_confidence_and_defect_match_do_not_affect_training_reward(self):
        detailed = self.score(2, confidence=.99, defect_type="scratch")
        rough = self.score(2, confidence=.5, defect_type="dent",
                           regions=[{"bbox": [200, 200, 300, 300]}])
        self.assertEqual(detailed["reward"], rough["reward"])
        self.assertNotEqual(detailed["metrics"]["performance_reward"], rough["metrics"]["performance_reward"])
        self.assertEqual(rough["metrics"]["classification_correct"], 1)

    def test_invalid_output_cannot_earn_free_zero_call_reward_even_at_zero_error_penalty(self):
        for penalty in (0.0, 1.0, 5.0):
            invalid = self.score(0, penalty=penalty, rollout={"invalid_rollout": 1})
            wrong_valid = self.score(0, penalty=penalty, is_anomaly=False)
            self.assertLess(invalid["reward"], wrong_valid["reward"])
            self.assertEqual(invalid["metrics"]["classification_correct"], 0)
            self.assertEqual(invalid["metrics"]["invalid_output_penalty"], 5.0)
        missing = stage2_reward(self.sample, None, {"tool_calls": 0},
            performance_config=rl.PerformanceRewardConfig(), error_penalty=0)
        self.assertEqual(missing["reward"], -5.0)

    def test_over_budget_is_a_failure_and_still_charges_actual_calls(self):
        result = self.score(6)
        self.assertEqual(result["reward"], -11.0)
        self.assertEqual(result["metrics"]["classification_correct"], 0)

    def test_unlabelled_is_neutral(self):
        answer = stage2_reward({"label": None}, None, {"tool_calls": 2},
            performance_config=rl.PerformanceRewardConfig(), error_penalty=5)
        self.assertEqual(answer["reward"], 0)

    def test_invalid_penalty_parameters_are_rejected(self):
        for value in (-.1, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "error_penalty"):
                self.score(0, penalty=value)


class Stage2AccuracyCostSelectionTests(unittest.TestCase):
    def test_rollout_metrics_expose_the_actual_cost_and_error_penalty(self):
        items = [SimpleNamespace(reward=-2., metrics={"tool_calls": 2, "error_penalty": 5,
                 "classification_correct": 1, "classification_error_penalty": 0}),
                 SimpleNamespace(reward=-6., metrics={"tool_calls": 1, "error_penalty": 5,
                 "classification_correct": 0, "classification_error_penalty": 5})]
        actual = rl._stage2_rollout_metrics([SimpleNamespace(trajectories=items)])
        self.assertEqual(actual["reward/raw_group_advantage_abs_mean"], 2.0)
        self.assertEqual(actual["reward/tool_calls_mean"], 1.5)
        self.assertEqual(actual["reward/error_penalty_mean"], 5.0)
        self.assertEqual(actual["reward/classification_error_penalty_mean"], 2.5)

    def test_even_tiny_savings_can_win_above_accuracy_floor(self):
        incumbent = policy_point(accuracy=.80, reward=.60, calls=2.00)
        candidate = policy_point(accuracy=.75, reward=.20, calls=1.999)
        self.assertTrue(rl._stage2_safe_candidate_is_better(candidate, incumbent))

    def test_material_tool_saving_can_win_inside_quality_guard(self):
        incumbent = policy_point(accuracy=.80, reward=.60, calls=2.00)
        candidate = policy_point(accuracy=.75, reward=.50, calls=1.90)
        self.assertTrue(rl._stage2_safe_candidate_is_better(candidate, incumbent))

    def test_quick_validation_never_replaces_full_validation_best(self):
        incumbent = policy_point(samples=780.0)
        candidate = policy_point(calls=1.0, samples=200.0)
        self.assertFalse(rl._stage2_safe_candidate_is_better(candidate, incumbent))

    def test_more_quality_cannot_qualify_without_any_savings(self):
        baseline = policy_point()
        for calls in (2.02, 2.0):
            self.assertFalse(rl._stage2_safe_candidate_is_better(
                policy_point(accuracy=.90, reward=.80, calls=calls), baseline))
        self.assertTrue(rl._stage2_safe_candidate_is_better(policy_point(calls=1.999), baseline))

    def test_savings_never_override_absolute_accuracy_floor(self):
        baseline = policy_point()
        self.assertFalse(rl._stage2_safe_candidate_is_better(
            policy_point(accuracy=.7499, calls=1.0), baseline,
        ))
        self.assertTrue(rl._stage2_safe_candidate_is_better(
            policy_point(accuracy=.75, reward=.20, calls=1.0), baseline,
        ))

    def test_selection_uses_fixed_stage1_baseline_for_savings_and_absolute_accuracy(self):
        baseline = policy_point()
        incumbent = policy_point(accuracy=.79, reward=.59, calls=1.90)
        cheaper = policy_point(accuracy=.75, reward=.45, calls=1.89)
        self.assertTrue(rl._stage2_safe_candidate_is_better(cheaper, incumbent, baseline=baseline))
        self.assertFalse(rl._stage2_safe_candidate_is_better(
            policy_point(accuracy=.749, calls=1.0), incumbent, baseline=baseline,
        ))
        self.assertFalse(rl._stage2_safe_candidate_is_better(
            policy_point(accuracy=.90, reward=.90, calls=1.91), incumbent, baseline=baseline,
        ))

    def test_equal_tool_count_uses_quality_to_break_tie(self):
        baseline = policy_point()
        incumbent = policy_point(calls=1.90)
        candidate = policy_point(reward=.61, calls=1.90)
        self.assertTrue(rl._stage2_safe_candidate_is_better(candidate, incumbent, baseline=baseline))
        self.assertFalse(rl._stage2_safe_candidate_is_better(incumbent, candidate, baseline=baseline))

    def test_missing_nonfinite_or_nonpositive_baseline_cannot_prove_improvement(self):
        baseline = policy_point()
        for key in ("mean_tool_calls", "classification_accuracy", "mean_performance_reward", "sample_count"):
            for value in (None, float("nan"), float("inf")):
                with self.subTest(key=key, value=value):
                    candidate = policy_point(calls=1.9)
                    if value is None:
                        candidate.pop(key)
                    else:
                        candidate[key] = value
                    self.assertFalse(rl._stage2_safe_candidate_is_better(candidate, baseline))
        self.assertFalse(rl._stage2_safe_candidate_is_better(
            policy_point(calls=0), policy_point(calls=0),
        ))

    def test_custom_absolute_accuracy_floor_is_used(self):
        candidate, baseline = policy_point(accuracy=.76, calls=1.8), policy_point()
        self.assertTrue(rl._stage2_safe_candidate_is_better(candidate, baseline, min_accuracy=.76))
        self.assertFalse(rl._stage2_safe_candidate_is_better(candidate, baseline, min_accuracy=.77))

    def test_config_rejects_invalid_accuracy_floor_and_fixed_penalty(self):
        for key in ("min_accuracy", "error_penalty"):
            values = (-.01, float("nan"), float("inf")) + ((1.01,) if key == "min_accuracy" else (0.0,))
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaisesRegex(SystemExit, key):
                    rl._validate_stage2_settings({"stage2": {key: value}})

    def test_json_exposes_only_current_stage2_controls(self):
        config = rl._load_train_config(rl.DEFAULT_TRAIN_CONFIG)
        stage2 = config["stage2"]
        self.assertEqual(set(stage2), {"groups_per_step", "scale_rewards", "min_accuracy",
            "learning_rate", "validation_fractions", "kl_coefficient",
            "error_penalty"})
        self.assertEqual(stage2["min_accuracy"], .75)
        self.assertEqual(stage2["error_penalty"], 5.0)
        self.assertEqual(stage2["kl_coefficient"], .02)
        self.assertEqual(config["train"]["groups_per_step"], 1)
        self.assertEqual(config["trainer"]["learning_rate"], 5e-6)


class LegacyCleanupPlanTests(unittest.TestCase):
    def test_auto_mode_does_not_silently_accept_legacy_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            state = model_dir / rl.STAGE2_STATE_FILE
            for version in (3, 4, 5, 6, 7, 8, 9, 10, 11):
                state.write_text(json.dumps({"schema_version": version, "complete": True}))
                with self.assertRaisesRegex(SystemExit, "Legacy Stage-2 artifacts"):
                    rl._automatic_stage_sequence(model_dir)
            state.write_text(json.dumps({"schema_version": rl.STAGE2_STATE_VERSION, "complete": True}))
            self.assertEqual(rl._automatic_stage_sequence(model_dir), ())

    def test_plan_preserves_stage1_and_removes_current_stage2_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_dir = root / "Train/.art/model"
            keep = checkpoint(model_dir / "checkpoints", 1)
            (keep / "adapter_config.json").write_text("{}")
            checkpoint(model_dir / "checkpoints", 0, b"stage1-history")
            checkpoint(model_dir / "checkpoints", 2, b"old-stage2")
            (model_dir / "stage1_summary.json").write_text('{"checkpoint_step": 1}')
            export = root / "exported_adapters/local/stage1"
            export.mkdir(parents=True)
            (export / "adapter_model.safetensors").write_bytes(b"safe")
            with patch.object(reset_stage2, "ROOT", root), patch.object(reset_stage2, "MODEL_DIR", model_dir):
                preserved, targets = reset_stage2.cleanup_plan()
                self.assertEqual(preserved, keep)
                self.assertEqual(targets, [model_dir / "checkpoints/0002"])
                self.assertTrue(targets[0].exists())  # Planning never deletes.
                state_path = model_dir / "stage2_state.json"
                for version in (4, 5, rl.STAGE2_STATE_VERSION):
                    state_path.write_text(json.dumps({"schema_version": version, "stage1_checkpoint_step": 1}))
                    preserved, targets = reset_stage2.cleanup_plan()
                    self.assertEqual(preserved, keep)
                    self.assertEqual(targets, [model_dir / "checkpoints/0002", state_path])
                state_path.write_text('{"stage1_checkpoint_step": 7}')
                with self.assertRaisesRegex(RuntimeError, "different Stage-1 checkpoint"):
                    reset_stage2.cleanup_plan()

    def test_shared_history_removes_only_stage2_and_rebuilds_stage1_frontier(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_dir = root / "model"
            keep = checkpoint(model_dir / "checkpoints", 1)
            (model_dir / "stage1_summary.json").write_text('{"checkpoint_step": 1}')
            stage1 = {"stage": 1, "checkpoint_step": 1, "classification_accuracy": .8, "mean_tool_calls": 2}
            stage2 = {"stage": 2, "checkpoint_step": 2, "classification_accuracy": .81, "mean_tool_calls": 1}
            (model_dir / "pareto_history.jsonl").write_text(json.dumps(stage1) + "\n" + json.dumps(stage2) + "\n")
            (model_dir / "pareto_frontier.json").write_text(json.dumps({"points": [stage2]}))
            metric_path = model_dir / "training_metrics.jsonl"
            metric_path.write_text('{"step": 1}\n{"step": 2}\n')
            with patch.object(reset_stage2, "ROOT", root), patch.object(reset_stage2, "MODEL_DIR", model_dir):
                rewrites = reset_stage2.history_rewrites(keep)
            self.assertEqual(rewrites[metric_path], '{"step": 1}\n')
            self.assertEqual(json.loads(rewrites[model_dir / "pareto_frontier.json"])["points"], [stage1])
            self.assertIn('"step": 2', metric_path.read_text())  # Planning is read-only.

    def test_plan_rejects_symlink_outside_workspace(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as outside:
            root = Path(directory)
            model_dir = root / "Train/.art/model"
            keep = checkpoint(model_dir / "checkpoints", 1)
            (keep / "adapter_config.json").write_text("{}")
            (model_dir / "stage1_summary.json").write_text('{"checkpoint_step": 1}')
            export = root / "exported_adapters/local/stage1"
            export.mkdir(parents=True)
            (export / "adapter_model.safetensors").write_bytes(b"safe")
            (model_dir / "logs").symlink_to(outside, target_is_directory=True)
            with patch.object(reset_stage2, "ROOT", root), patch.object(reset_stage2, "MODEL_DIR", model_dir):
                with self.assertRaisesRegex(RuntimeError, "Unsafe cleanup target"):
                    reset_stage2.cleanup_plan()


def trajectory(error: str | None = None):
    metadata = {} if error is None else {"error": error}
    return SimpleNamespace(metadata=metadata, metrics={})


def group(error: str | None = None):
    return SimpleNamespace(trajectories=[trajectory(error)])


class FakeArt:
    def __init__(self, rounds):
        self.rounds = list(rounds)
        self.group_sizes = []

    def TrajectoryGroup(self, awaitables, metadata):
        awaitables = tuple(awaitables)
        self.group_sizes.append(len(awaitables))
        for awaitable in awaitables:
            awaitable.close()
        return SimpleNamespace(metadata=metadata)

    async def gather_trajectory_groups(self, groups, **kwargs):
        self.batch_sizes.append(len(groups))
        return self.rounds.pop(0)

    batch_sizes = None


class RolloutInfrastructureRetryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.runtime = SimpleNamespace(rollout_concurrency=2)
        self.model = SimpleNamespace()
        self.samples = [
            rl.InspectionSample("a.jpg", "part", sample_id="a"),
            rl.InspectionSample("b.jpg", "part", sample_id="b"),
        ]

    async def gather(self, rounds):
        art = FakeArt(rounds)
        art.batch_sizes = []
        with (
            patch.object(rl, "_wrap_rollout_with_cleanup", return_value=AsyncMock()),
            patch.object(rl, "_wait_for_remote_tool_services", AsyncMock()),
            patch.object(rl.asyncio, "sleep", AsyncMock()) as sleep,
        ):
            result = await rl._gather_groups(
                art,
                self.model,
                self.samples,
                self.runtime,
                reward_function=None,
                rollouts_per_group=1,
            )
        return result, art, sleep

    async def test_retries_only_the_sample_group_with_connection_error(self):
        healthy = group()
        recovered = group()
        result, art, sleep = await self.gather(
            [
                [healthy, group("OpenAIConnectionError: Connection error.")],
                [recovered],
            ]
        )

        self.assertEqual(result, [healthy, recovered])
        self.assertEqual(art.batch_sizes, [2, 1])
        sleep.assert_awaited_once_with(1.0)
        rl._raise_on_rollout_infrastructure_errors(result)

    async def test_exhaustion_preserves_original_error_for_cursor_guard(self):
        error = "OpenAIConnectionError: Connection error."
        rounds = [[group(), group(error)]] + [
            [group(error)] for _ in range(rl.ROLLOUT_INFRASTRUCTURE_MAX_RETRIES)
        ]
        result, art, sleep = await self.gather(rounds)

        self.assertEqual(art.batch_sizes, [2, 1, 1, 1, 1])
        self.assertEqual(sleep.await_count, rl.ROLLOUT_INFRASTRUCTURE_MAX_RETRIES)
        with self.assertRaisesRegex(RuntimeError, "transient retries were exhausted"):
            rl._raise_on_rollout_infrastructure_errors(result)


class RolloutInfrastructureProcessRestartTests(unittest.TestCase):
    def test_restart_is_durable_and_keeps_the_uncommitted_batch_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / rl.STAGE2_STATE_FILE
            state = {"sample_cursor": 130, "completed_batches": 65}

            restart = rl._schedule_rollout_infrastructure_restart(
                state,
                state_path,
                RuntimeError("OpenAIConnectionError: Connection error."),
                max_steps_per_run=100,
                run_batches=7,
            )

            persisted = json.loads(state_path.read_text())
            self.assertEqual(persisted["sample_cursor"], 130)
            self.assertEqual(persisted["completed_batches"], 65)
            self.assertEqual(persisted["rollout_infrastructure_restart_count"], 1)
            self.assertEqual(restart.remaining_batches, 93)

    def test_clean_process_restart_limit_exposes_the_vllm_log(self):
        with tempfile.TemporaryDirectory() as directory:
            state_path = Path(directory) / rl.STAGE2_STATE_FILE
            state = {
                "rollout_infrastructure_restart_count": (
                    rl.ROLLOUT_INFRASTRUCTURE_MAX_PROCESS_RESTARTS
                )
            }

            with self.assertRaisesRegex(RuntimeError, "vllm-runtime.log"):
                rl._schedule_rollout_infrastructure_restart(
                    state,
                    state_path,
                    RuntimeError("connection failed"),
                    max_steps_per_run=None,
                    run_batches=0,
                )


class TrainingRuntimeRestartTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.runtime = replace(
            rl._runtime_from_json_config(rl._load_train_config(rl.DEFAULT_TRAIN_CONFIG)),
            art_path=Path(directory),
        )
        self.model_dir = rl._model_art_dir(self.runtime)
        self.root = self.model_dir / "checkpoints"
        self.saved_checkpoint = checkpoint(self.root, 4185)
        self.path = self.model_dir / rl.STAGE2_STATE_FILE
        self.state = {
            "sample_cursor": 320, "completed_batches": 40,
            "last_checkpoint_step": 4185,
            "pending": {"checkpoint_step": 4185, "next_cursor": 328, "sample_ids": ["next-image"]},
        }
        self.path.write_text(json.dumps(self.state))

    def schedule(self, error=None, **kwargs):
        return rl._schedule_training_runtime_restart(
            self.state, self.path, error or RuntimeError("CUDA error: unknown error"),
            runtime=self.runtime,
            max_steps_per_run=kwargs.get("max_steps_per_run", 100),
            run_batches=kwargs.get("run_batches", 7),
        )

    def test_only_known_transient_training_errors_are_retryable(self):
        import torch

        for error in (
            RuntimeError("CUDA error: unknown error\nKernel errors may be asynchronous"),
            torch.AcceleratorError("CUDA error: unknown error"),
            RuntimeError("cudaErrorUnknown: driver call failed"),
            rl.TrainingRuntimeError("vLLM sleep request timed out"),
        ):
            with self.subTest(error=error):
                self.assertTrue(rl._is_retryable_training_runtime_error(error))
        for error in (
            RuntimeError("CUDA out of memory"),
            RuntimeError("CUDA error: device-side assert triggered"),
            RuntimeError("incorrect tensor dimensions"),
            ValueError("CUDA error: unknown error"),
            KeyboardInterrupt(),
        ):
            with self.subTest(error=error):
                self.assertFalse(rl._is_retryable_training_runtime_error(error))

    def test_restart_preserves_durable_cursor_pending_and_remaining_budget(self):
        before = copy.deepcopy(self.state)
        runtime_log = self.model_dir / "logs" / "vllm-runtime.log"
        runtime_log.parent.mkdir()
        runtime_log.write_text("old-log-start\n" + "x" * 70000 + "\nlast-runtime-error")
        try:
            raise RuntimeError("CUDA error: unknown error; original-forward-error")
        except RuntimeError as error:
            restart = self.schedule(error)
        self.assertIsInstance(restart, rl._TrainingProcessRestart)
        self.assertEqual(restart.remaining_batches, 93)
        persisted = json.loads(self.path.read_text())
        for name, value in before.items():
            self.assertEqual(persisted[name], value)
        self.assertEqual(persisted["training_runtime_restart_count"], 1)
        self.assertIn("original-forward-error", persisted["last_training_runtime_error"])
        log = (self.model_dir / "logs" / "training-runtime-errors.log").read_text()
        self.assertIn("Traceback", log)
        self.assertIn("original-forward-error", log)
        self.assertIn("last-runtime-error", log)
        self.assertNotIn("old-log-start", log)
        tail = log.split("--- previous vLLM log tail ---\n", 1)[1]
        self.assertEqual(len(tail.encode()), 65536)

    def test_unlimited_run_stays_unlimited_and_persistent_error_stops_after_two_restarts(self):
        for expected_count in (1, 2):
            restart = self.schedule(max_steps_per_run=None, run_batches=40)
            self.assertIsNone(restart.remaining_batches)
            self.state = json.loads(self.path.read_text())
            self.assertEqual(self.state["training_runtime_restart_count"], expected_count)
        with self.assertRaisesRegex(RuntimeError, "training-runtime-errors.log"):
            self.schedule(max_steps_per_run=None)
        persisted = json.loads(self.path.read_text())
        self.assertEqual(persisted["sample_cursor"], 320)
        self.assertEqual(persisted["completed_batches"], 40)

    def test_newer_checkpoint_refuses_to_replay_a_possibly_completed_update(self):
        newer = self.root / "4186"
        newer.mkdir()
        (newer / "adapter_model.safetensors").write_bytes(b"partial save")
        before = self.path.read_bytes()
        with self.assertRaises(RuntimeError):
            self.schedule()
        self.assertEqual(self.path.read_bytes(), before)
        self.assertTrue(newer.is_dir())

    def test_missing_or_empty_resume_files_refuse_automatic_restart(self):
        for filename in ("adapter_config.json", "adapter_model.safetensors", "optimizer.pt"):
            for empty in (False, True):
                with self.subTest(filename=filename, empty=empty):
                    checkpoint(self.root, 4185)
                    target = self.saved_checkpoint / filename
                    if empty:
                        target.write_bytes(b"")
                    else:
                        target.unlink()
                    with self.assertRaises(RuntimeError):
                        self.schedule()
        self.assertEqual(json.loads(self.path.read_text())["sample_cursor"], 320)

    def test_no_pending_journal_refuses_automatic_restart(self):
        self.state.pop("pending")
        with self.assertRaises(RuntimeError):
            self.schedule()


class TrainingBackendCleanupTests(unittest.IsolatedAsyncioTestCase):
    async def test_sleep_timeout_is_labeled_for_pre_update_recovery_and_keeps_cause(self):
        import httpx

        original = httpx.ReadTimeout("sleep request stalled")
        service = SimpleNamespace(_sleep_runtime=AsyncMock(side_effect=original))
        with self.assertRaises(rl.TrainingRuntimeError) as caught:
            await rl._sleep_training_runtime(service)
        self.assertIs(caught.exception.__cause__, original)
        self.assertTrue(rl._is_retryable_training_runtime_error(caught.exception))
        service._sleep_runtime.assert_awaited_once()

    async def test_non_timeout_sleep_failure_is_not_reclassified(self):
        original = ValueError("invalid sleep parameters")
        service = SimpleNamespace(_sleep_runtime=AsyncMock(side_effect=original))
        with self.assertRaises(ValueError) as caught:
            await rl._sleep_training_runtime(service)
        self.assertIs(caught.exception, original)

    async def test_cleanup_cuda_error_never_masks_original_forward_failure(self):
        original = RuntimeError("CUDA error: unknown error; policy forward")
        cleanup = RuntimeError("CUDA error: unknown error; empty_cache")
        backend = SimpleNamespace(close=AsyncMock(side_effect=cleanup))
        with self.assertRaises(RuntimeError) as caught:
            try:
                raise original
            finally:
                await rl._close_training_backend(backend)
        self.assertIs(caught.exception, original)
        backend.close.assert_awaited_once()

    async def test_cleanup_failure_without_prior_error_is_reported(self):
        cleanup = RuntimeError("backend cleanup failed")
        backend = SimpleNamespace(close=AsyncMock(side_effect=cleanup))
        with self.assertRaises(RuntimeError) as caught:
            await rl._close_training_backend(backend)
        self.assertIs(caught.exception, cleanup)


if __name__ == "__main__":
    unittest.main()
