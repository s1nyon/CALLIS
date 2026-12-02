#!/usr/bin/env python3
"""Offline unit tests for callis_vlm (qwen_client and recon_prompt)."""

import io
import json
import os
import socket
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import qwen_client  # noqa: E402
import recon_prompt  # noqa: E402


class _FakeResponse:
    def __init__(self, body_dict, status=200):
        self._bytes = json.dumps(body_dict).encode("utf-8")
        self.status = status

    def read(self):
        return self._bytes

    def close(self):
        pass


class _MockOpener:
    def __init__(self, response=None, exc=None):
        self.response = response
        self.exc = exc
        self.requests = []

    def open(self, request, timeout=None):
        self.requests.append((request, timeout))
        if self.exc is not None:
            raise self.exc
        return self.response


class TestQwenClientAndPrompt(unittest.TestCase):
    def test_load_api_key_from_dotenv_formats(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / "qwen.env"
            env_path.write_text(
                "# comment\nexport TEST_QWEN_KEY=\"sk-secret-123\" # inline\n",
                encoding="utf-8",
            )
            os.environ.pop("TEST_QWEN_KEY", None)
            self.assertEqual(
                qwen_client.load_api_key(env_file=str(env_path), api_key_env="TEST_QWEN_KEY"),
                "sk-secret-123",
            )

    def test_load_api_key_missing_does_not_leak(self):
        os.environ.pop("NONEXISTENT_QWEN_KEY_XYZ", None)
        with self.assertRaises(ValueError):
            qwen_client.load_api_key(env_file=None, api_key_env="NONEXISTENT_QWEN_KEY_XYZ")

    def test_extract_json_object_fenced_and_prose(self):
        raw = 'Here you go:\n```json\n{"plan":["H01"],"done":false}\n```'
        parsed = qwen_client.extract_json_object(raw)
        self.assertEqual(parsed["plan"], ["H01"])
        self.assertFalse(parsed["done"])

    def test_chat_json_llm_and_vlm_modes(self):
        cfg = qwen_client.QwenClientConfig(
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
            model="qwen3.8-flash",
            api_key="sk-test-secret-value",
            timeout_s=5.0,
        )
        fake_resp = _FakeResponse(
            {
                "choices": [
                    {
                        "message": {
                            "content": '{"plan":["H02","H01"],"skip":[],"done":false,"reason":"优先近处高增益"}'
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 25},
            }
        )
        opener = _MockOpener(response=fake_resp)
        client = qwen_client.QwenClient(cfg, opener=opener)

        res_llm = client.chat_json("sys", '{"candidates":[]}')
        self.assertTrue(res_llm.ok)
        self.assertEqual(res_llm.mode, "llm")
        self.assertEqual(res_llm.parsed["plan"], ["H02", "H01"])

        res_vlm = client.chat_json("sys", '{"candidates":[]}', image_png_bytes=b"\x89PNG\r\n\x1a\nfake")
        self.assertTrue(res_vlm.ok)
        self.assertEqual(res_vlm.mode, "vlm")
        sent_body = json.loads(opener.requests[1][0].data.decode("utf-8"))
        self.assertIsInstance(sent_body["messages"][1]["content"], list)
        self.assertEqual(sent_body["messages"][1]["content"][0]["type"], "image_url")
        self.assertFalse(sent_body["enable_thinking"])

    def test_error_containment_and_redaction(self):
        cfg = qwen_client.QwenClientConfig(
            base_url="https://example.invalid/v1/chat/completions",
            model="qwen3.8-flash",
            api_key="sk-super-secret-999",
            timeout_s=2.0,
        )
        opener_timeout = _MockOpener(exc=socket.timeout("timed out with sk-super-secret-999"))
        res = qwen_client.QwenClient(cfg, opener=opener_timeout).chat_json("sys", "{}")
        self.assertFalse(res.ok)
        self.assertNotIn("sk-super-secret-999", res.error or "")

        http_err = urllib.error.HTTPError(
            url=cfg.base_url,
            code=429,
            msg="Too Many Requests",
            hdrs=None,
            fp=io.BytesIO(b'{"error":"rate limit sk-super-secret-999"}'),
        )
        res_http = qwen_client.QwenClient(cfg, opener=_MockOpener(exc=http_err)).chat_json("sys", "{}")
        self.assertFalse(res_http.ok)
        self.assertEqual(res_http.http_status, 429)
        self.assertNotIn("sk-super-secret-999", res_http.error or "")

    def test_validate_recon_decision(self):
        valid = ["H01", "H02", "H03", "H04"]
        clean, err = recon_prompt.validate_recon_decision(
            {
                "plan": ["H02", "H99", "H02", "H01", "H03", "H04"],
                "skip": ["H04", "H01", "BOGUS"],
                "done": False,
                "reason": "先扫H02再扫H01",
            },
            valid_ids=valid,
            max_plan_length=3,
        )
        self.assertIsNone(err)
        self.assertEqual(clean["plan"], ["H02", "H01", "H03"])
        self.assertEqual(clean["skip"], ["H04"])
        self.assertFalse(clean["done"])

        bad, err_bad = recon_prompt.validate_recon_decision(
            {"plan": ["H99"], "done": False}, valid_ids=valid
        )
        self.assertIsNone(bad)
        self.assertEqual(err_bad, "empty_or_invalid_plan")

        done_ok, err_done = recon_prompt.validate_recon_decision(
            {"plan": [], "done": True, "reason": "预算用尽"}, valid_ids=valid
        )
        self.assertIsNone(err_done)
        self.assertTrue(done_ok["done"])

    def test_build_recon_prompts_includes_image_hint(self):
        sys_a, user_a = recon_prompt.build_recon_prompts({"candidates": []}, include_image=False)
        sys_b, _ = recon_prompt.build_recon_prompts({"candidates": []}, include_image=True)
        self.assertNotIn("附图为俯视语义图", sys_a)
        self.assertIn("附图为俯视语义图", sys_b)
        self.assertIn(recon_prompt.DEFAULT_MISSION_TEXT, user_a)


class TestMissionModeAndSandbox(unittest.TestCase):
    def test_sandbox_queries_without_plan_are_sanitized(self):
        clean, err = recon_prompt.validate_recon_decision(
            {
                "plan": [],
                "done": False,
                "sandbox_queries": [
                    {
                        "tool": "query_3d_view",
                        "center_x": "50",
                        "center_y": 0,
                        "radius_m": 100,
                        "view": "bogus",
                        "z_band": "bogus",
                    },
                    {
                        "tool": "query_semantic_stats",
                        "center_x": 12,
                        "center_y": -3,
                        "radius_m": 1,
                    },
                    {"tool": "delete_everything", "center_x": 1, "center_y": 2},
                    {
                        "tool": "query_3d_view",
                        "center_x": 1,
                        "center_y": 2,
                        "radius_m": 22,
                    },
                    {
                        "tool": "query_3d_view",
                        "center_x": float("nan"),
                        "center_y": 0,
                    },
                ],
            },
            valid_ids=["H01"],
            allow_sandbox_query=True,
        )
        self.assertIsNone(err)
        self.assertEqual(clean["plan"], [])
        self.assertFalse(clean["done"])
        self.assertEqual(len(clean["sandbox_queries"]), 2)

        first, second = clean["sandbox_queries"]
        self.assertEqual(first["tool"], "query_3d_view")
        self.assertAlmostEqual(first["center_x"], 50.0)
        self.assertAlmostEqual(first["center_y"], 0.0)
        self.assertAlmostEqual(first["radius_m"], 50.0)
        self.assertEqual(first["view"], "oblique")
        self.assertEqual(first["z_band"], "all")

        self.assertEqual(second["tool"], "query_semantic_stats")
        self.assertAlmostEqual(second["radius_m"], 8.0)
        self.assertNotIn("view", second)
        self.assertNotIn("z_band", second)

    def test_invalid_sandbox_queries_do_not_bypass_plan_requirement(self):
        bad_queries = {
            "plan": [],
            "done": False,
            "sandbox_queries": [
                {"tool": "unknown_tool", "center_x": 1, "center_y": 2},
                "not-a-query",
                {"tool": "query_3d_view", "center_y": 2},
            ],
        }
        clean, err = recon_prompt.validate_recon_decision(
            bad_queries, valid_ids=["H01"], allow_sandbox_query=True
        )
        self.assertIsNone(clean)
        self.assertEqual(err, "empty_or_invalid_plan")

        valid_query = {
            "tool": "query_3d_view",
            "center_x": 5,
            "center_y": 6,
            "radius_m": 22,
        }
        clean_off, err_off = recon_prompt.validate_recon_decision(
            {"plan": [], "done": False, "sandbox_queries": [valid_query]},
            valid_ids=["H01"],
            allow_sandbox_query=False,
        )
        self.assertIsNone(clean_off)
        self.assertEqual(err_off, "empty_or_invalid_plan")

        clean_plan, err_plan = recon_prompt.validate_recon_decision(
            {"plan": ["H01"], "done": False, "sandbox_queries": [valid_query]},
            valid_ids=["H01"],
            allow_sandbox_query=False,
        )
        self.assertIsNone(err_plan)
        self.assertNotIn("sandbox_queries", clean_plan)

    def test_mission_report_and_progress_are_truncated(self):
        clean, err = recon_prompt.validate_recon_decision(
            {
                "plan": ["H01"],
                "done": False,
                "mission_report": "述" * 620,
                "mission_progress": "进" * 260,
            },
            valid_ids=["H01"],
        )
        self.assertIsNone(err)
        self.assertEqual(len(clean["mission_report"]), 500)
        self.assertEqual(len(clean["mission_progress"]), 200)

        legacy_clean, legacy_err = recon_prompt.validate_recon_decision(
            {"plan": ["H01"], "done": False, "reason": "保持旧行为"},
            valid_ids=["H01"],
        )
        self.assertIsNone(legacy_err)
        self.assertEqual(set(legacy_clean), {"plan", "skip", "done", "reason"})

    def test_build_recon_prompts_sandbox_modes(self):
        sandbox_results = [
            {
                "tool": "query_3d_view",
                "center_x": 50.0,
                "center_y": 0.0,
                "radius_m": 22.0,
                "view": "oblique",
                "z_band": "all",
                "stats": {"unknown_ratio": 0.12, "vehicles": 0},
            }
        ]
        sys_results, user_results = recon_prompt.build_recon_prompts(
            {"candidates": []}, sandbox_results=sandbox_results
        )
        self.assertEqual(
            json.loads(user_results)["sandbox_results"], sandbox_results
        )
        self.assertIn("局部三维沙盘渲染图", sys_results)
        self.assertIn("不要再请求新的沙盘查询", sys_results)
        self.assertNotIn("sandbox_queries", sys_results)

        sys_query, user_query = recon_prompt.build_recon_prompts(
            {"candidates": []}, allow_sandbox_query=True
        )
        self.assertIn("sandbox_queries", sys_query)
        self.assertIn("query_3d_view", sys_query)
        self.assertIn("query_semantic_stats", sys_query)
        self.assertIn("最多 2 条", sys_query)
        self.assertNotIn("sandbox_results", json.loads(user_query))

        sys_empty_results, _ = recon_prompt.build_recon_prompts(
            {"candidates": []},
            allow_sandbox_query=True,
            sandbox_results=[],
        )
        self.assertIn("sandbox_queries", sys_empty_results)

        sys_legacy, _ = recon_prompt.build_recon_prompts({"candidates": []})
        self.assertNotIn("sandbox_queries", sys_legacy)
        self.assertNotIn("沙盘", sys_legacy)

    def test_chat_json_extra_images_png_sends_multiple_image_urls(self):
        cfg = qwen_client.QwenClientConfig(
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
            model="qwen3.8-flash",
            api_key="sk-test-secret-value",
            timeout_s=5.0,
        )
        fake_resp = _FakeResponse(
            {
                "choices": [
                    {"message": {"content": '{"plan":[],"done":true}'}}
                ]
            }
        )
        opener = _MockOpener(response=fake_resp)
        client = qwen_client.QwenClient(cfg, opener=opener)

        res = client.chat_json(
            "sys",
            '{"candidates":[]}',
            image_png_bytes=b"\x89PNG\r\n\x1a\nmain",
            extra_images_png=[
                b"\x89PNG\r\n\x1a\nsandbox-a",
                b"\x89PNG\r\n\x1a\nsandbox-b",
            ],
        )
        self.assertTrue(res.ok)
        self.assertEqual(res.mode, "vlm")

        sent_body = json.loads(opener.requests[0][0].data.decode("utf-8"))
        content = sent_body["messages"][1]["content"]
        self.assertIsInstance(content, list)
        image_urls = [
            part["image_url"]["url"]
            for part in content
            if part.get("type") == "image_url"
        ]
        self.assertEqual(len(image_urls), 3)
        self.assertTrue(
            all(url.startswith("data:image/png;base64,") for url in image_urls)
        )


if __name__ == "__main__":
    unittest.main()
