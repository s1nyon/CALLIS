#!/usr/bin/env python3
"""``web_console`` 的单元测试（仅标准库，使用 port=0 避免端口冲突）。"""

from __future__ import annotations

import base64
import http.client
import json
import sys
import tempfile
import unittest
from pathlib import Path

# 直接按文件运行时，保证能导入同目录的 web_console。
sys.path.insert(0, str(Path(__file__).resolve().parent))

from web_console import WebConsoleServer, export_trace_html  # noqa: E402

PNG_1X1 = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
    "+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


class WebConsoleServerTest(unittest.TestCase):
    """覆盖页面、状态、图片安全、POST 回调与离线导出。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.output_dir = self.root / "output"
        self.output_dir.mkdir()
        (self.output_dir / "test.png").write_bytes(PNG_1X1)
        (self.root / "secret.txt").write_text("TOP_SECRET_VALUE", encoding="utf-8")

        self.state = {
            "status": "MISSION_ACTIVE",
            "uav_position": {"x": 1.5, "y": -2.0, "z": 6.0},
            "elapsed_s": 42.5,
            "budget_s": 180.0,
            "map": {"known_voxels": 12345, "known_ratio": 0.42},
            "current_task": "检查东侧主干道",
            "rounds": [
                {
                    "round": 1,
                    "phase": "OBSERVE",
                    "task": "检查东侧主干道",
                    "elapsed_s": 4.2,
                    "sandbox_calls": [{"name": "slice_3d", "result": {"voxels": 88}}],
                    "reasoning": "先观察全局 SoM",
                    "selected_viewpoints": ["vp_1"],
                    "progress": 0.2,
                }
            ],
        }
        self.missions = []
        self.commands = []
        self.server = WebConsoleServer(
            self.output_dir,
            host="127.0.0.1",
            port=0,
            state_provider=self._provide_state,
            on_mission=self._handle_mission,
            on_command=self._handle_command,
        )
        self.server.start()

    def tearDown(self) -> None:
        self.server.stop()
        self._tmp.cleanup()

    # -- callbacks --------------------------------------------------------

    def _provide_state(self):
        return self.state

    def _handle_mission(self, mission, budget_s):
        self.missions.append((mission, budget_s))
        return {
            "ok": True,
            "accepted": True,
            "mission": mission,
            "budget_s": budget_s,
        }

    def _handle_command(self, command):
        self.commands.append(command)
        return {"ok": True, "command": command, "message": "accepted"}

    # -- HTTP helpers -----------------------------------------------------

    def _request(self, method, path, payload=None, raw_body=None):
        connection = http.client.HTTPConnection(
            "127.0.0.1", self.server.server_port, timeout=5
        )
        try:
            body = None
            headers = {}
            if payload is not None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                headers["Content-Type"] = "application/json"
            elif raw_body is not None:
                body = raw_body
                headers["Content-Type"] = "application/json"
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            data = response.read()
            return response.status, dict(response.getheaders()), data
        finally:
            connection.close()

    def _json(self, method, path, payload=None, raw_body=None):
        status, headers, body = self._request(method, path, payload, raw_body)
        return status, headers, json.loads(body.decode("utf-8"))

    # -- GET --------------------------------------------------------------

    def test_start_exposes_ephemeral_port_and_url(self) -> None:
        self.assertGreater(self.server.server_port, 0)
        self.assertEqual(
            self.server.url, "http://127.0.0.1:%d" % self.server.server_port
        )

    def test_index_page_has_bright_qwen_display_without_manual_input(self) -> None:
        status, headers, body = self._request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers["Content-Type"])
        page = body.decode("utf-8")
        for expected in (
            "Qwen VLM 主动侦察与决策输出",
            "当前轮次 Qwen 决策输出",
            "Qwen 决策输出时间轴",
            "全局 SoM 标注俯视图",
            "/api/state",
            "1500",
        ):
            self.assertIn(expected, page)
        for removed in ("mission-input", "下发任务", "停止任务回悬停"):
            self.assertNotIn(removed, page)

    def test_state_endpoint_returns_provider_data(self) -> None:
        status, _, payload = self._json("GET", "/api/state")
        self.assertEqual(status, 200)
        self.assertEqual(payload, self.state)

    def test_state_provider_exception_is_caught(self) -> None:
        def broken_provider():
            raise RuntimeError("provider exploded")

        self.server.state_provider = broken_provider
        status, _, payload = self._json("GET", "/api/state")
        self.assertEqual(status, 200)
        self.assertFalse(payload["ok"])
        self.assertIn("provider exploded", payload["error"])

    # -- images -----------------------------------------------------------

    def test_serves_png_from_output_dir(self) -> None:
        status, headers, body = self._request("GET", "/images/test.png")
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "image/png")
        self.assertEqual(body, PNG_1X1)

    def test_image_with_query_string_is_served(self) -> None:
        status, _, body = self._request("GET", "/images/test.png?cache=0")
        self.assertEqual(status, 200)
        self.assertEqual(body, PNG_1X1)

    def test_path_traversal_is_rejected(self) -> None:
        attacks = (
            "/images/../secret.txt",
            "/images/%2e%2e%2fsecret.txt",
            "/images/..%2Fsecret.txt",
        )
        for path in attacks:
            with self.subTest(path=path):
                status, _, body = self._request("GET", path)
                self.assertIn(status, (400, 404))
                self.assertNotIn(b"TOP_SECRET_VALUE", body)

    def test_subdirectory_and_non_image_are_rejected(self) -> None:
        subdir = self.output_dir / "sub"
        subdir.mkdir()
        (subdir / "test.png").write_bytes(PNG_1X1)
        (self.output_dir / "note.txt").write_text("not an image", encoding="utf-8")

        for path in ("/images/sub/test.png", "/images/note.txt"):
            with self.subTest(path=path):
                status, _, body = self._request("GET", path)
                self.assertIn(status, (400, 404))
                self.assertNotIn(b"not an image", body)

    # -- POST -------------------------------------------------------------

    def test_post_mission_triggers_callback(self) -> None:
        status, _, payload = self._json(
            "POST",
            "/api/mission",
            {"mission": "统计城内可见车辆", "budget_s": 90},
        )
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"])
        self.assertTrue(payload["accepted"])
        self.assertEqual(self.missions, [("统计城内可见车辆", 90.0)])

    def test_post_mission_default_budget(self) -> None:
        status, _, payload = self._json(
            "POST", "/api/mission", {"mission": "检查屋顶"}
        )
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"])
        self.assertEqual(self.missions, [("检查屋顶", 180.0)])

    def test_post_command_triggers_callback(self) -> None:
        for command in ("stop_mission", "return_home"):
            with self.subTest(command=command):
                status, _, payload = self._json(
                    "POST", "/api/command", {"command": command}
                )
                self.assertEqual(status, 200)
                self.assertTrue(payload["ok"])
                self.assertEqual(payload["command"], command)
        self.assertEqual(self.commands, ["stop_mission", "return_home"])

    def test_invalid_requests_return_400(self) -> None:
        cases = (
            ("POST", "/api/mission", {"mission": ""}, None),
            ("POST", "/api/mission", {}, None),
            ("POST", "/api/mission", {"mission": 123}, None),
            ("POST", "/api/mission", {"mission": "ok", "budget_s": "abc"}, None),
            ("POST", "/api/mission", {"mission": "ok", "budget_s": -1}, None),
            ("POST", "/api/command", {}, None),
            ("POST", "/api/command", {"command": "reboot"}, None),
            ("POST", "/api/mission", None, b"{not valid json"),
            ("POST", "/api/mission", None, b"[1, 2, 3]"),
        )
        for method, path, payload, raw_body in cases:
            with self.subTest(path=path, payload=payload, raw=raw_body):
                status, _, _ = self._json(
                    method, path, payload=payload, raw_body=raw_body
                )
                self.assertEqual(status, 400)
        self.assertEqual(self.missions, [])
        self.assertEqual(self.commands, [])

    def test_unknown_route_returns_404(self) -> None:
        status, _, _ = self._json("GET", "/api/nope")
        self.assertEqual(status, 404)

    # -- export -----------------------------------------------------------

    def test_export_trace_html_contains_report_and_rounds(self) -> None:
        summary = {
            "mission": "检查东侧主干道",
            "status": "DONE",
            "elapsed_s": 123.4,
            "known_voxels": 4567,
            "known_ratio": 0.62,
            "mission_report": {
                "title": "任务报告",
                "answer": "东侧主干道被两辆车辆阻断",
                "confidence": 0.93,
            },
        }
        traces = [
            {
                "round": 1,
                "phase": "OBSERVE",
                "task": "全局观察",
                "elapsed_s": 12.5,
                "prompt": "PROMPT_ROUND_ONE",
                "input_images": [
                    "som_round1.png",
                    {"path": "views/round1_view.png", "caption": "3D 视图"},
                ],
                "sandbox_calls": [
                    {
                        "name": "slice_3d",
                        "args": {"bbox": [0, 1, 2, 3]},
                        "result": {"voxels": 123, "unknown_ratio": 0.4},
                    }
                ],
                "reasoning": "东侧道路存在高置信度车辆簇",
                "selected_viewpoints": [{"id": "vp_1", "score": 0.8}],
                "progress": 0.25,
                "output": {"decision": "request_slice", "viewpoint": "vp_1"},
            },
            {
                "round": 2,
                "phase": "INSPECT",
                "task": "核验车辆",
                "elapsed_s": 8.0,
                "prompt": "PROMPT_ROUND_TWO",
                "input_images": ["som_round2.png"],
                "sandbox_calls": [{"name": "query_semantics", "result": {"cars": 2}}],
                "reasoning": "车辆已确认",
                "selected_viewpoints": ["vp_2"],
                "progress": 0.75,
                "output": {"decision": "report"},
            },
        ]

        destination = self.root / "exports" / "trace.html"
        result = export_trace_html(summary, traces, destination)

        self.assertEqual(result, destination)
        self.assertTrue(destination.is_file())
        html = destination.read_text(encoding="utf-8")
        self.assertTrue(html.startswith("<!DOCTYPE html>"))
        self.assertIn("<style>", html)
        self.assertIn("任务报告", html)
        self.assertIn("东侧主干道被两辆车辆阻断", html)
        self.assertIn("第 1 轮", html)
        self.assertIn("第 2 轮", html)
        self.assertIn("PROMPT_ROUND_ONE", html)
        self.assertIn("PROMPT_ROUND_TWO", html)
        self.assertIn("som_round1.png", html)
        self.assertIn("round1_view.png", html)
        self.assertIn("slice_3d", html)
        self.assertIn("voxels", html)
        self.assertIn("东侧道路存在高置信度车辆簇", html)
        self.assertIn("vp_2", html)
        self.assertIn("75", html)
        self.assertNotIn("cdn.", html)

    def test_fault_odom_diverged_banner_and_styles_present(self):
        status, _headers, body = self._request("GET", "/")
        self.assertEqual(status, 200)
        page = body.decode("utf-8")
        self.assertIn("fault-banner", page)
        self.assertIn("FAULT_ODOM_DIVERGED", page)
        self.assertIn("fault-reason", page)

    def test_ugv_goal_and_command_routes(self) -> None:
        # Unconfigured callbacks return 503
        status, _, payload = self._json("POST", "/api/ugv/goal", {"x": 10.0, "y": 20.0})
        self.assertEqual(status, 503)
        self.assertFalse(payload["ok"])

        status, _, payload = self._json("POST", "/api/ugv/command", {"command": "stop"})
        self.assertEqual(status, 503)
        self.assertFalse(payload["ok"])

        ugv_goals = []
        ugv_cmds = []
        self.server.on_ugv_goal = lambda p: (ugv_goals.append(p), {"ok": True, **p})[1]
        self.server.on_ugv_command = lambda c: (ugv_cmds.append(c), {"ok": True, "command": c})[1]

        # Valid coordinate goal
        status, _, payload = self._json("POST", "/api/ugv/goal", {"x": 42.0, "y": 44.0})
        self.assertEqual(status, 200)
        self.assertTrue(payload["ok"])
        self.assertEqual(ugv_goals[-1], {"x": 42.0, "y": 44.0})

        # Valid semantic mission goal
        status, _, payload = self._json("POST", "/api/ugv/goal", {"mission": "东侧主路"})
        self.assertEqual(status, 200)
        self.assertEqual(ugv_goals[-1], {"mission": "东侧主路"})

        # Invalid UGV goal (bool / empty mission)
        status, _, _ = self._json("POST", "/api/ugv/goal", {"x": True, "y": 1.0})
        self.assertEqual(status, 400)
        status, _, _ = self._json("POST", "/api/ugv/goal", {"mission": "   "})
        self.assertEqual(status, 400)

        # Valid & invalid UGV commands
        for cmd in ("stop", "resume", "return_start"):
            status, _, payload = self._json("POST", "/api/ugv/command", {"command": cmd})
            self.assertEqual(status, 200)
            self.assertEqual(payload["command"], cmd)
        self.assertEqual(ugv_cmds, ["stop", "resume", "return_start"])

        status, _, _ = self._json("POST", "/api/ugv/command", {"command": "fly_away"})
        self.assertEqual(status, 400)


if __name__ == "__main__":
    unittest.main()