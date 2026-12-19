"""Unit tests for HarnessMemoryAdapter session-mode, workspace isolation, and modality parity."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from eval_framework.baselines._clients.harness_api import HarnessTarget, _normalize_session_mode
from eval_framework.datasets.schemas import Attachment, NormalizedTurn
from eval_framework.memory_adapters.harness_native import HarnessMemoryAdapter


def _make_target(
    *,
    kind: str = "openclaw_general",
    session_mode: str = "per_session",
    mm_mode: str = "text",
    runner: str = "OpenClaw_General/run_openclaw_general.py",
) -> HarnessTarget:
    return HarnessTarget(
        provider="test",
        baseline_name=f"Harness-{kind}",
        kind=kind,
        runner=runner,
        api_key="test-key",
        base_url="https://example.invalid/v1",
        codex_home=None,
        workdir=Path("/tmp"),
        model="gpt-5.4-nano",
        timeout=60,
        mm_mode=mm_mode,
        keep_isolation=False,
        show_paths=False,
        sandbox="workspace-write",
        approval_policy="never",
        ephemeral=True,
        model_context_window=1000000,
        model_auto_compact_token_limit=900000,
        model_api="openai-completions",
        session_mode=session_mode,
    )


def test_session_mode_normalization() -> None:
    assert _normalize_session_mode(None) == "per_session"
    assert _normalize_session_mode("per_session") == "per_session"
    assert _normalize_session_mode("persistent") == "persistent"
    with pytest.raises(ValueError):
        _normalize_session_mode("bogus")


def test_codex_rejects_persistent_mode() -> None:
    target = _make_target(kind="codex_exec", session_mode="persistent", runner="codex")
    with patch(
        "eval_framework.baselines._clients.harness_api.build_harness_target",
        return_value=target,
    ):
        with pytest.raises(ValueError, match="session_mode='persistent'"):
            HarnessMemoryAdapter(baseline_name="Harness-Codex")


def test_codex_isolates_and_cleans_workdir_and_forwards_images(tmp_path: Path) -> None:
    img = tmp_path / "frame.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    target = _make_target(kind="codex_exec", session_mode="per_session", mm_mode="image", runner="codex")
    captured: list[dict] = []

    def fake_codex(tgt, *, prompt, image_paths, max_images, max_image_bytes):
        captured.append(
            {
                "workdir": tgt.workdir,
                "ephemeral": tgt.ephemeral,
                "image_paths": image_paths,
                "max_images": max_images,
                "max_image_bytes": max_image_bytes,
            }
        )
        return '[{"q_index": 0, "answer": "ok"}]', {}

    with (
        patch("eval_framework.baselines._clients.harness_api.build_harness_target", return_value=target),
        patch("eval_framework.baselines._clients.harness_api._call_codex_exec_prompt", side_effect=fake_codex),
    ):
        adapter = HarnessMemoryAdapter(baseline_name="Harness-Codex")
        adapter.ingest_turn(
            NormalizedTurn(
                sample_id="sample_01",
                session_id="S01",
                turn_index=0,
                role="user",
                text="Look at frame",
                attachments=(Attachment(caption="a frame", type="image", image_id="img1", file_path=str(img)),),
            )
        )
        adapter.end_session("S01")
        ans = adapter.answer_batch(["What is in the frame?"])
        assert ans == ["ok"]
        assert len(captured) == 2
        # Isolated per-sample workdir (never shared /tmp) shared across S01 and QA of same sample
        wd = captured[0]["workdir"]
        assert wd != Path("/tmp")
        assert wd == captured[1]["workdir"]
        assert wd.exists()
        # Images forwarded on S01 when mm_mode == "image"
        assert captured[0]["image_paths"] == [str(img.resolve())]
        assert captured[0]["max_images"] >= 1
        assert captured[0]["max_image_bytes"] > 0

        # reset() cleans up the isolated workdir
        adapter.reset()
        assert not wd.exists()


def test_openclaw_per_session_uses_distinct_session_ids_on_same_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str((Path(__file__).resolve().parents[1] / "OpenClaw_General")))
    target = _make_target(kind="openclaw_general", session_mode="per_session", mm_mode="text")
    ws = tmp_path / "ws"
    ws.mkdir()
    state = tmp_path / "state"
    state.mkdir()

    fake_session = SimpleNamespace(
        workspace=ws,
        state_dir=state,
        agent_id="general",
        session_id="base-run",
        session_path=state / "agents" / "general" / "sessions" / "base-run.jsonl",
        command=("openclaw", "agent", "--local", "--agent", "general", "--session-id", "base-run", "--json"),
        env={},
    )
    seen_session_ids: list[str] = []

    def fake_run(cmd, **kwargs):
        idx = cmd.index("--session-id")
        seen_session_ids.append(cmd[idx + 1])
        return subprocess.CompletedProcess(cmd, 0, stdout='[{"q_index": 0, "answer": "yes"}]', stderr="")

    with (
        patch("eval_framework.baselines._clients.harness_api.build_harness_target", return_value=target),
        patch.object(HarnessMemoryAdapter, "_init_openclaw_session", autospec=True) as mock_init,
        patch("eval_framework.memory_adapters.harness_native.subprocess.run", side_effect=fake_run),
    ):
        def set_session(self):
            self._openclaw_session = fake_session
        mock_init.side_effect = set_session

        adapter = HarnessMemoryAdapter(baseline_name="Harness-OpenClaw-GPT")
        adapter.ingest_turn(NormalizedTurn(sample_id="sample_01", session_id="S01", turn_index=0, role="user", text="hello"))
        adapter.end_session("S01")
        adapter.ingest_turn(NormalizedTurn(sample_id="sample_01", session_id="S02", turn_index=0, role="user", text="world"))
        adapter.end_session("S02")
        ans = adapter.answer_batch(["q0"])
        assert ans == ["yes"]
        # 2 session ingests + 1 checkpoint QA = 3 distinct session IDs (obeying §3.1)
        assert len(seen_session_ids) == 3
        assert len(set(seen_session_ids)) == 3
        caps = adapter.get_capabilities()
        assert caps["session_mode"] == "per_session"
        assert caps["mm_mode"] == "text"
