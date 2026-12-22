import asyncio
import importlib.util
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch


def load_plugin():
    modules = {
        name: types.ModuleType(name)
        for name in [
            "astrbot",
            "astrbot.api",
            "astrbot.api.star",
            "astrbot.api.event",
            "astrbot.api.provider",
        ]
    }
    api = modules["astrbot.api"]
    api.logger = types.SimpleNamespace(
        **{name: lambda *_a, **_k: None for name in ["debug", "warning", "error"]}
    )
    api.AstrBotConfig = dict
    star = modules["astrbot.api.star"]

    class Star:
        def __init__(self, context):
            self.context = context

    star.Star = Star
    star.Context = object
    star.StarTools = types.SimpleNamespace(
        get_data_dir=lambda: Path(tempfile.gettempdir())
    )
    event = modules["astrbot.api.event"]
    event.AstrMessageEvent = object

    class StubCustomFilter:
        def __init__(self, raise_error=True, **kwargs):
            pass

    event.filter = types.SimpleNamespace(
        **{
            name: lambda *_a, **_k: lambda func: func
            for name in [
                "on_astrbot_loaded",
                "on_waiting_llm_request",
                "on_llm_request",
                "on_llm_response",
                "on_agent_done",
                "custom_filter",
            ]
        },
        CustomFilter=StubCustomFilter,
    )
    modules["astrbot.api.provider"].ProviderRequest = object
    modules["astrbot.api.provider"].LLMResponse = object
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "debounce_test_module", root / "main.py", submodule_search_locations=[str(root)]
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return module


debounce = load_plugin()


class Event:
    def __init__(
        self,
        text,
        message_id="1",
        platform_id="aiocqhttp",
        platform_name="aiocqhttp",
    ):
        self.message_str = text
        self.message_obj = types.SimpleNamespace(
            session_id="test", message_id=message_id
        )
        self.platform_id = platform_id
        self.platform_name = platform_name
        self.stopped = False
        self.extras = {}

    def get_extra(self, key, default=None):
        return self.extras.get(key, default)

    def set_extra(self, key, value):
        self.extras[key] = value

    def is_private_chat(self):
        return True

    def get_platform_id(self):
        return self.platform_id

    def get_platform_name(self):
        return self.platform_name

    def stop_event(self):
        self.stopped = True


class RecallEvent:
    def __init__(self, recalled_id, notice_type="group_recall", session_id="test"):
        self.message_str = ""
        self.message_obj = types.SimpleNamespace(
            session_id=session_id,
            message_id="notice-uuid",
            raw_message={
                "post_type": "notice",
                "notice_type": notice_type,
                "message_id": recalled_id,
                "group_id": session_id,
            },
        )
        self.stopped = False

    def is_private_chat(self):
        return False

    def stop_event(self):
        self.stopped = True


class ReplayEvent:
    """Event as seen after AstrBot has stripped the wake prefix."""

    def __init__(self, current, original, message_id="1", extras=None):
        self.message_str = current
        self.session_id = "test"
        self.extras = dict(extras or {})
        self.message_obj = types.SimpleNamespace(
            session_id="test",
            message_id=message_id,
            message_str=original,
            message=[],
            sender="user",
            type=types.SimpleNamespace(value="group"),
        )

    def get_self_id(self):
        return "bot"

    def get_platform_id(self):
        return "default"

    def get_group_id(self):
        return "group"

    def get_platform_name(self):
        return "aiocqhttp"

    def get_extra(self, key, default=None):
        return self.extras.get(key, default)

    def set_extra(self, key, value):
        self.extras[key] = value


class HeartflowEvent:
    """Replay event that can carry Heartflow extras."""

    def __init__(self):
        self.is_wake = False
        self.is_at_or_wake_command = False
        self.extras = {}

    def set_extra(self, key, value):
        self.extras[key] = value


def replay_stubs(captured, star_tools=None):
    class Plain:
        type = "Plain"

        def __init__(self, text):
            self.text = text

    class Reply:
        type = "Reply"

        def __init__(self, sender_nickname="", sender_id="", chain=None):
            self.sender_nickname = sender_nickname
            self.sender_id = sender_id
            self.chain = chain or []

    class FakeStarTools:
        @staticmethod
        async def create_message(**kwargs):
            captured["message"] = kwargs
            return types.SimpleNamespace(message_id=kwargs["message_id"])

        @staticmethod
        async def create_event(**kwargs):
            captured["event"] = kwargs

    modules = {
        name: types.ModuleType(name)
        for name in [
            "astrbot",
            "astrbot.core",
            "astrbot.core.star",
            "astrbot.core.star.star_tools",
            "astrbot.core.message",
            "astrbot.core.message.components",
        ]
    }
    modules["astrbot.core.star.star_tools"].StarTools = star_tools or FakeStarTools
    modules["astrbot.core.message.components"].Plain = Plain
    modules["astrbot.core.message.components"].Reply = Reply
    return modules


class JevDebounceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.plugin = debounce.DebouncePlugin(
            None, {"classifier_backend": "jev", "timeout_seconds": 0}
        )
        await self.plugin._load_classifier_async()

    async def asyncTearDown(self):
        await self.plugin.terminate()

    async def submit(self, text, message_id, images=None):
        event = Event(text, message_id)
        event.message_obj.message = images or []
        request = types.SimpleNamespace(prompt=text, image_urls=[])
        await self.plugin.on_waiting_llm_request(event)
        await self.plugin.on_llm_request(event, request)
        return event, request

    async def test_jev_loading_does_not_load_or_download_onnx(self):
        self.plugin.classifier = None
        self.plugin._download_model_from_modelscope = AsyncMock(
            side_effect=AssertionError
        )
        with patch.dict(
            sys.modules,
            {
                name: None
                for name in ["onnxruntime", "transformers", "numpy", "modelscope"]
            },
        ):
            await self.plugin._load_classifier_async()
        self.assertIsInstance(self.plugin.classifier, debounce.JevSentenceClassifier)
        self.plugin._download_model_from_modelscope.assert_not_called()

    async def test_incomplete_fragments_keep_merging_until_complete(self):
        client = self.plugin.classifier.client
        client.evaluate = AsyncMock(
            side_effect=[
                {"complete": {"noul": 0.1}},
                {"complete": {"noul": 0.2}},
                {"complete": {"noul": 0.95}},
            ]
        )
        first, _ = await self.submit("如果明天", "1")
        second, _ = await self.submit("不下雨", "2")
        third, request = await self.submit("我们去爬山吧", "3")
        self.assertTrue(first.stopped)
        self.assertTrue(second.stopped)
        self.assertFalse(third.stopped)
        self.assertEqual(request.prompt, "如果明天 不下雨 我们去爬山吧")
        self.assertEqual(client.evaluate.await_count, 3)
        self.assertFalse(
            self.plugin.monitor_tasks
        )  # timeout=0 disables automatic sending
        state, questions = client.evaluate.call_args.args
        self.assertEqual(state["message"], request.prompt)
        self.assertEqual(questions["complete"]["type"], "noul")
        await self.plugin.on_llm_response(
            third, types.SimpleNamespace(completion_text="好")
        )
        self.assertEqual(self.plugin.buffers["test"].messages, [])

    async def test_failure_submits_all_buffered_messages(self):
        self.plugin.classifier.client.evaluate = AsyncMock(
            side_effect=[{"complete": {"noul": 0.1}}, ValueError("JEV unavailable")]
        )
        await self.submit("如果", "1")
        event, request = await self.submit("下雨", "2")
        self.assertFalse(event.stopped)
        self.assertEqual(request.prompt, "如果 下雨")

    async def test_new_message_during_remote_judgment_defers_old_request(self):
        started = asyncio.Event()
        release = asyncio.Event()

        async def slow_judgment(_text):
            started.set()
            await release.wait()
            return 0.99, 0.99

        self.plugin.classifier.predict = slow_judgment
        first_task = asyncio.create_task(self.submit("如果明天", "1"))
        await started.wait()
        second = Event("不下雨我们去爬山", "2")
        await self.plugin.on_waiting_llm_request(second)
        release.set()
        first, _ = await first_task
        self.assertTrue(first.stopped)
        request = types.SimpleNamespace(prompt=second.message_str, image_urls=[])
        await self.plugin.on_llm_request(second, request)
        self.assertFalse(second.stopped)
        self.assertEqual(request.prompt, "如果明天 不下雨我们去爬山")

    async def test_cancelled_monitor_does_not_remove_replacement(self):
        self.plugin.config["timeout_seconds"] = 10
        self.plugin.classifier.predict = AsyncMock(return_value=(0.1, 0.1))
        await self.submit("如果", "1")
        old = self.plugin.monitor_tasks["test"]
        await asyncio.sleep(0)
        await self.submit("明天", "2")
        new = self.plugin.monitor_tasks["test"]
        self.assertIsNot(old, new)
        await asyncio.gather(old, return_exceptions=True)
        self.assertIs(self.plugin.monitor_tasks["test"], new)

    async def test_stale_pending_run_still_replays_on_timeout(self):
        # 上一次 LLM 运行被撤回/打断时 on_llm_response 可能被更高优先级的插件截断，
        # pending_llm_sessions 会残留。此时新消息走合并分支，超时后仍必须重放。
        self.plugin.pending_llm_sessions.add("test")
        self.plugin.classifier.predict = AsyncMock(return_value=(0.1, 0.1))
        event, _ = await self.submit("那", "1")
        self.assertTrue(event.stopped)
        self.assertIn("test", self.plugin.waiting_sessions)
        self.plugin._send_fake_event = AsyncMock(return_value=True)
        await self.plugin._monitor_session("test", 0)
        self.plugin._send_fake_event.assert_awaited_once()
        self.assertEqual(self.plugin._send_fake_event.call_args.args[1], "那")

    async def test_recall_drops_buffered_message_and_cancels_monitor(self):
        self.plugin.config["timeout_seconds"] = 10
        self.plugin.classifier.predict = AsyncMock(return_value=(0.1, 0.1))
        event, _ = await self.submit("那", "100")
        self.assertTrue(event.stopped)
        self.assertIn("test", self.plugin.monitor_tasks)

        await self.plugin.on_recall_notice(RecallEvent("100"))

        self.assertNotIn("test", self.plugin.buffers)
        self.assertNotIn("test", self.plugin.waiting_sessions)
        self.assertNotIn("test", self.plugin.monitor_tasks)

        self.plugin._send_fake_event = AsyncMock(return_value=True)
        await self.plugin._monitor_session("test", 0)
        self.plugin._send_fake_event.assert_not_awaited()

    async def test_recall_of_unbuffered_message_keeps_buffer(self):
        self.plugin.config["timeout_seconds"] = 10
        self.plugin.classifier.predict = AsyncMock(return_value=(0.1, 0.1))
        await self.submit("那", "100")

        await self.plugin.on_recall_notice(RecallEvent("999"))

        self.assertIn("test", self.plugin.buffers)
        self.assertIn("test", self.plugin.waiting_sessions)

    async def test_recalled_message_is_stopped_if_replayed_late(self):
        # 监控任务已触发、撤回通知才到达的竞态：重放事件必须被拦下
        self.plugin.recalled_msg_ids["100"] = time.time() + 600
        self.plugin.skip_debounce_msg_ids.add("100")
        event = Event("那", "100")
        request = types.SimpleNamespace(prompt="那", image_urls=[])

        await self.plugin.on_llm_request(event, request)

        self.assertTrue(event.stopped)
        self.assertNotIn("test", self.plugin.pending_llm_sessions)
        self.assertNotIn("100", self.plugin.skip_debounce_msg_ids)

    async def test_replay_response_is_not_swallowed_by_stale_discard(self):
        self.plugin.discard_next_response.add("test")
        self.plugin.skip_debounce_msg_ids.add("replay")
        event = Event("合并后的完整消息", "replay")
        await self.plugin.on_llm_request(
            event, types.SimpleNamespace(prompt=event.message_str, image_urls=[])
        )
        self.assertFalse(event.stopped)
        self.assertNotIn("test", self.plugin.discard_next_response)
        self.assertIn("test", self.plugin.pending_llm_sessions)
        resp = types.SimpleNamespace(completion_text="完整回复")
        await self.plugin.on_llm_response(event, resp)
        self.assertEqual(resp.completion_text, "完整回复")

    async def test_non_text_message_does_not_inherit_stale_discard(self):
        self.plugin.discard_next_response.add("test")
        event = Event("", "poke")
        event.message_obj.message = []
        await self.plugin.on_llm_request(
            event, types.SimpleNamespace(prompt="", image_urls=[])
        )
        self.assertFalse(event.stopped)
        self.assertNotIn("test", self.plugin.discard_next_response)
        resp = types.SimpleNamespace(completion_text="正常回复")
        await self.plugin.on_llm_response(event, resp)
        self.assertEqual(resp.completion_text, "正常回复")

    async def test_silent_agent_done_clears_own_buffer_and_pending(self):
        event = Event("行", "1")
        buffer = self.plugin._get_buffer("test")
        buffer.add("行", event)
        event.set_extra(debounce.REQUEST_INPUT_EXTRA_KEY, ("1",))
        self.plugin.waiting_sessions.add("test")
        self.plugin.waiting_msg_ids["test"] = "1"
        self.plugin.pending_llm_sessions.add("test")
        self.plugin.discard_next_response.add("test")

        await self.plugin.on_agent_done(event, None, None)

        self.assertEqual(buffer.messages, [])
        self.assertNotIn("test", self.plugin.waiting_sessions)
        self.assertNotIn("test", self.plugin.waiting_msg_ids)
        self.assertNotIn("test", self.plugin.pending_llm_sessions)
        self.assertNotIn("test", self.plugin.discard_next_response)

    async def test_keep_silent_turn_is_not_merged_into_next_message(self):
        self.plugin.classifier.client.evaluate = AsyncMock(
            return_value={"complete": {"noul": 0.99}}
        )
        first, first_request = await self.submit("行", "1")
        self.assertFalse(first.stopped)
        self.assertEqual(first_request.prompt, "行")

        await self.plugin.on_agent_done(first, None, None)

        second, second_request = await self.submit("测个功能", "2")
        self.assertFalse(second.stopped)
        self.assertEqual(second_request.prompt, "测个功能")

    async def test_silent_agent_done_keeps_buffer_with_newer_message(self):
        first = Event("行", "1")
        second = Event("测个功能", "2")
        buffer = self.plugin._get_buffer("test")
        buffer.add("行", first)
        first.set_extra(debounce.REQUEST_INPUT_EXTRA_KEY, ("1",))
        buffer.add("测个功能", second)
        self.plugin.pending_llm_sessions.add("test")

        await self.plugin.on_agent_done(first, None, None)

        self.assertEqual(buffer.messages, ["行", "测个功能"])
        self.assertIn("test", self.plugin.pending_llm_sessions)

    async def test_silent_agent_done_clears_merged_request_input(self):
        first = Event("行", "1")
        second = Event("测个功能", "2")
        buffer = self.plugin._get_buffer("test")
        buffer.add("行", first)
        buffer.add("测个功能", second)
        self.plugin._remember_request_input(second, buffer)
        self.plugin.pending_llm_sessions.add("test")

        await self.plugin.on_agent_done(second, None, None)

        self.assertEqual(buffer.messages, [])
        self.assertNotIn("test", self.plugin.pending_llm_sessions)
        self.assertIsNone(second.get_extra(debounce.REQUEST_INPUT_EXTRA_KEY))

    async def test_silent_agent_done_clears_pending_after_replay_buffer_cleared(self):
        event = Event("行", "1")
        self.plugin._get_buffer("test")
        event.set_extra(debounce.REQUEST_INPUT_EXTRA_KEY, ())
        self.plugin.pending_llm_sessions.add("test")
        self.plugin.discard_next_response.add("test")

        await self.plugin.on_agent_done(event, None, None)

        self.assertNotIn("test", self.plugin.pending_llm_sessions)
        self.assertNotIn("test", self.plugin.discard_next_response)

    async def test_agent_done_without_snapshot_keeps_session_state(self):
        event = Event("戳一戳", "9")
        buffer = self.plugin._get_buffer("test")
        buffer.add("行", Event("行", "1"))
        self.plugin.pending_llm_sessions.add("test")
        self.plugin.discard_next_response.add("test")

        await self.plugin.on_agent_done(event, None, None)

        self.assertEqual(buffer.messages, ["行"])
        self.assertIn("test", self.plugin.pending_llm_sessions)
        self.assertIn("test", self.plugin.discard_next_response)

    async def test_silent_agent_done_clears_state_for_newer_waiting_message(self):
        event = Event("行", "1")
        buffer = self.plugin._get_buffer("test")
        buffer.add("行", event)
        event.set_extra(debounce.REQUEST_INPUT_EXTRA_KEY, ("1",))
        self.plugin.waiting_msg_ids["test"] = "2"
        self.plugin.pending_llm_sessions.add("test")
        self.plugin.discard_next_response.add("test")

        await self.plugin.on_agent_done(event, None, None)

        self.assertEqual(buffer.messages, [])
        self.assertEqual(self.plugin.waiting_msg_ids["test"], "2")
        self.assertNotIn("test", self.plugin.pending_llm_sessions)
        self.assertNotIn("test", self.plugin.discard_next_response)

    async def test_agent_done_with_response_keeps_buffer_for_newer_waiting_message(self):
        event = Event("行", "1")
        buffer = self.plugin._get_buffer("test")
        buffer.add("行", event)
        event.set_extra(debounce.REQUEST_INPUT_EXTRA_KEY, ("1",))
        self.plugin.waiting_msg_ids["test"] = "2"
        self.plugin.pending_llm_sessions.add("test")
        self.plugin.discard_next_response.add("test")

        await self.plugin.on_agent_done(
            event, None, types.SimpleNamespace(completion_text="回复")
        )

        self.assertEqual(buffer.messages, ["行"])
        self.assertEqual(self.plugin.waiting_msg_ids["test"], "2")
        self.assertIn("test", self.plugin.pending_llm_sessions)
        self.assertIn("test", self.plugin.discard_next_response)

    async def test_old_agent_done_keeps_newer_replay_state(self):
        event = Event("行", "1")
        self.plugin._get_buffer("test")
        event.set_extra(debounce.REQUEST_INPUT_EXTRA_KEY, ("1",))
        self.plugin.pending_llm_sessions.add("test")
        self.plugin.discard_next_response.add("test")

        await self.plugin.on_agent_done(event, None, None)

        self.assertIn("test", self.plugin.pending_llm_sessions)
        self.assertIn("test", self.plugin.discard_next_response)
        self.assertIsNone(event.get_extra(debounce.REQUEST_INPUT_EXTRA_KEY))

    async def test_agent_done_cleans_when_llm_response_hook_was_skipped(self):
        event = Event("行", "1")
        buffer = self.plugin._get_buffer("test")
        buffer.add("行", event)
        event.set_extra(debounce.REQUEST_INPUT_EXTRA_KEY, ("1",))
        self.plugin.pending_llm_sessions.add("test")

        await self.plugin.on_agent_done(
            event, None, types.SimpleNamespace(completion_text="回复")
        )

        self.assertEqual(buffer.messages, [])
        self.assertNotIn("test", self.plugin.pending_llm_sessions)

    async def test_request_snapshots_are_scoped_by_event(self):
        first = Event("消息一", "1")
        first.message_obj.session_id = "first"
        second = Event("消息二", "1")
        second.message_obj.session_id = "second"
        first_buffer = self.plugin._get_buffer("first")
        second_buffer = self.plugin._get_buffer("second")
        first_buffer.add("消息一", first)
        second_buffer.add("消息二", second)

        self.plugin._remember_request_input(first, first_buffer)
        self.plugin._remember_request_input(second, second_buffer)

        self.assertEqual(
            first.get_extra(debounce.REQUEST_INPUT_EXTRA_KEY), ("1",)
        )
        self.assertEqual(
            second.get_extra(debounce.REQUEST_INPUT_EXTRA_KEY), ("1",)
        )

        await self.plugin.on_agent_done(first, None, None)

        self.assertEqual(first_buffer.messages, [])
        self.assertEqual(second_buffer.messages, ["消息二"])
        self.assertIsNone(first.get_extra(debounce.REQUEST_INPUT_EXTRA_KEY))
        self.assertEqual(
            second.get_extra(debounce.REQUEST_INPUT_EXTRA_KEY), ("1",)
        )

    async def test_missing_agent_done_hook_does_not_break_registration(self):
        async def handler():
            return None

        with patch.object(debounce, "filter", types.SimpleNamespace()):
            decorated = debounce._optional_filter_hook("on_agent_done")(handler)

        self.assertIs(decorated, handler)

    async def test_recall_of_pending_message_discards_next_response(self):
        self.plugin.classifier.client.evaluate = AsyncMock(
            return_value={"complete": {"noul": 0.99}}
        )
        event, _ = await self.submit("你好", "100")
        self.assertFalse(event.stopped)
        self.assertIn("test", self.plugin.pending_llm_sessions)

        await self.plugin.on_recall_notice(RecallEvent("100"))

        self.assertIn("test", self.plugin.discard_next_response)
        self.assertNotIn("test", self.plugin.buffers)

    async def test_recall_filter_matches_only_recall_notices(self):
        self.assertEqual(debounce._recall_target_message_id(RecallEvent("100")), "100")
        self.assertEqual(
            debounce._recall_target_message_id(
                RecallEvent("100", notice_type="friend_recall")
            ),
            "100",
        )
        self.assertIsNone(debounce._recall_target_message_id(Event("hello", "1")))

    async def test_bad_probability_falls_back_to_submission(self):
        self.plugin.classifier.client.evaluate = AsyncMock(
            return_value={"complete": {"noul": True}}
        )
        event, _ = await self.submit("hello", "1")
        self.assertFalse(event.stopped)

    async def test_pure_picture_is_judged_and_forwarded(self):
        picture = types.SimpleNamespace(type="Image", file="base64://first")
        client = self.plugin.classifier.client
        client.evaluate = AsyncMock(return_value={"complete": {"noul": 0.99}})
        event, request = await self.submit("", "1", [picture])
        self.assertFalse(event.stopped)
        self.assertEqual(request.image_urls, [picture.file])
        self.assertEqual(client.evaluate.call_args.kwargs["images"], [picture])

    async def test_images_from_all_fragments_reach_judge_and_reply(self):
        first = types.SimpleNamespace(type="Image", file="base64://first")
        second = types.SimpleNamespace(type="Image", file="base64://second")
        client = self.plugin.classifier.client
        client.evaluate = AsyncMock(
            side_effect=[
                {"complete": {"noul": 0.1}},
                {"complete": {"noul": 0.1}},
                {"complete": {"noul": 0.99}},
            ]
        )
        await self.submit("比较这两张图", "1", [first])
        await self.submit("", "2", [second])
        event, request = await self.submit("有什么不同？", "3")
        self.assertFalse(event.stopped)
        self.assertEqual(request.prompt, "比较这两张图 有什么不同？")
        self.assertEqual(request.image_urls, [first.file, second.file])
        self.assertEqual(client.evaluate.call_args.kwargs["images"], [first, second])
        await self.plugin.on_llm_response(
            event, types.SimpleNamespace(completion_text="不同")
        )
        self.assertEqual(self.plugin.buffers["test"].images, [])
        self.assertEqual(self.plugin.buffers["test"].image_urls, [])

    async def test_picture_service_failure_preserves_images(self):
        picture = types.SimpleNamespace(type="Image", file="base64://first")
        self.plugin.classifier.client.evaluate = AsyncMock(
            side_effect=ValueError("HTTP 400")
        )
        event, request = await self.submit("这张图是什么？", "1", [picture])
        self.assertFalse(event.stopped)
        self.assertEqual(request.image_urls, [picture.file])

    async def test_timeout_keeps_earlier_pictures_when_last_event_is_text(self):
        picture = types.SimpleNamespace(type="Image", file="base64://first")
        self.plugin.classifier.client.evaluate = AsyncMock(
            return_value={"complete": {"noul": 0.1}}
        )
        await self.submit("看这张图", "1", [picture])
        await self.submit("我想知道", "2")
        self.plugin._send_fake_event = AsyncMock()
        await self.plugin._monitor_session("test", 0)
        self.assertEqual(
            self.plugin._send_fake_event.call_args.kwargs["images"], [picture]
        )

    async def test_failed_replay_keeps_text_and_pictures_buffered(self):
        picture = types.SimpleNamespace(type="Image", file="base64://first")
        self.plugin.classifier.client.evaluate = AsyncMock(
            return_value={"complete": {"noul": 0.1}}
        )
        await self.submit("看这张图", "1", [picture])
        self.plugin._send_fake_event = AsyncMock(return_value=False)
        await self.plugin._monitor_session("test", 0)
        self.assertEqual(self.plugin.buffers["test"].images, [picture])
        self.assertEqual(self.plugin.buffers["test"].get_full_text(), "看这张图")
        self.assertIn("test", self.plugin.waiting_sessions)

    async def test_webchat_skips_debounce(self):
        event = Event(
            "看看今日B站热搜", platform_id="webchat", platform_name="webchat"
        )
        request = types.SimpleNamespace(prompt=event.message_str, image_urls=[])
        await self.plugin.on_waiting_llm_request(event)
        await self.plugin.on_llm_request(event, request)
        response = types.SimpleNamespace(completion_text="热搜列表")
        await self.plugin.on_llm_response(event, response)

        self.assertFalse(event.stopped)
        self.assertEqual(request.prompt, "看看今日B站热搜")
        self.assertEqual(response.completion_text, "热搜列表")
        self.assertFalse(self.plugin.buffers)
        self.assertFalse(self.plugin.waiting_msg_ids)
        self.assertFalse(self.plugin.pending_llm_sessions)

    async def test_scheduled_events_skip_debounce(self):
        cases = [
            ("4.30 agent_wakeup", {"event_kind": "agent_wakeup", "source": "cron"}),
            ("4.29 cron platform", {"platform_name": "cron"}),
            ("4.29 cron description", {"platform_meta": types.SimpleNamespace(description="CronJob")}),
            ("4.29 cron extras", {"extras": {"cron_job": {"id": "job-1"}}}),
        ]
        for label, attrs in cases:
            with self.subTest(label):
                event = Event(
                    "<system_reminder>\n# CRON JOB CONTEXT\n提醒主人",
                    message_id=f"cron-{label}",
                )
                for key, value in attrs.items():
                    setattr(event, key, value)
                request = types.SimpleNamespace(prompt=event.message_str, image_urls=[])
                await self.plugin.on_waiting_llm_request(event)
                await self.plugin.on_llm_request(event, request)
                response = types.SimpleNamespace(completion_text="Task complete")
                await self.plugin.on_llm_response(event, response)

                self.assertFalse(event.stopped)
                self.assertEqual(request.prompt, event.message_str)
                self.assertEqual(response.completion_text, "Task complete")
                self.assertFalse(self.plugin.buffers)
                self.assertFalse(self.plugin.waiting_msg_ids)
                self.assertFalse(self.plugin.pending_llm_sessions)

    async def test_disabled_plugin_does_not_call_jev(self):
        self.plugin.config["enabled"] = False
        self.plugin.classifier.predict = AsyncMock()
        await self.submit("hello", "1")
        self.plugin.classifier.predict.assert_not_awaited()

    async def replay(self, current, original, wake_prefix=("/",)):
        context = types.SimpleNamespace(
            get_config=lambda: {"wake_prefix": list(wake_prefix)}
        )
        plugin = debounce.DebouncePlugin(
            context, {"classifier_backend": "jev", "timeout_seconds": 0}
        )
        captured = {}
        with patch.dict(sys.modules, replay_stubs(captured)):
            self.assertTrue(
                await plugin._send_fake_event(
                    ReplayEvent(current, original), current
                )
            )
        return captured

    async def test_replay_restores_stripped_wake_prefix(self):
        captured = await self.replay("如果明天 去爬山", "/如果明天 去爬山")
        self.assertEqual(captured["message"]["message_str"], "/如果明天 去爬山")
        self.assertEqual(captured["message"]["message"][0].text, "/如果明天 去爬山")
        self.assertTrue(captured["event"]["is_wake"])
        self.assertEqual(captured["event"]["platform"], "default")

    async def test_replay_falls_back_to_platform_name(self):
        calls = []

        class NameOnlyStarTools:
            @staticmethod
            async def create_message(**kwargs):
                return types.SimpleNamespace(message_id=kwargs["message_id"])

            @staticmethod
            async def create_event(**kwargs):
                calls.append(kwargs["platform"])
                if kwargs["platform"] != "aiocqhttp":
                    raise ValueError(f"Platform not found: {kwargs['platform']}")

        context = types.SimpleNamespace(
            get_config=lambda: {"wake_prefix": ["/"]}
        )
        plugin = debounce.DebouncePlugin(
            context, {"classifier_backend": "jev", "timeout_seconds": 0}
        )
        with patch.dict(sys.modules, replay_stubs({}, NameOnlyStarTools)):
            self.assertTrue(
                await plugin._send_fake_event(
                    ReplayEvent("/如果明天", "/如果明天"), "/如果明天"
                )
            )
        self.assertEqual(calls, ["default", "aiocqhttp"])

    async def test_replay_sets_llm_wake_flag(self):
        created = {}

        class FakeAdapter:
            def meta(self):
                return types.SimpleNamespace(id="default", name="aiocqhttp")

            def create_event(self, abm):
                return types.SimpleNamespace(
                    is_wake=False, is_at_or_wake_command=False
                )

            def commit_event(self, event):
                created["event"] = event

        context = types.SimpleNamespace(
            get_config=lambda: {"wake_prefix": ["/"]},
            platform_manager=types.SimpleNamespace(get_insts=lambda: [FakeAdapter()]),
        )
        plugin = debounce.DebouncePlugin(
            context, {"classifier_backend": "jev", "timeout_seconds": 0}
        )
        with patch.dict(sys.modules, replay_stubs({})):
            self.assertTrue(
                await plugin._send_fake_event(
                    ReplayEvent("如果明天", "/如果明天"), "如果明天"
                )
            )
        self.assertTrue(created["event"].is_wake)
        self.assertTrue(created["event"].is_at_or_wake_command)

    async def test_replay_inherits_heartflow_extras(self):
        created = {}

        class FakeAdapter:
            def meta(self):
                return types.SimpleNamespace(id="default", name="aiocqhttp")

            def create_event(self, abm):
                return HeartflowEvent()

            def commit_event(self, event):
                created["event"] = event

        context = types.SimpleNamespace(
            get_config=lambda: {"wake_prefix": ["/"]},
            platform_manager=types.SimpleNamespace(get_insts=lambda: [FakeAdapter()]),
        )
        plugin = debounce.DebouncePlugin(
            context, {"classifier_backend": "jev", "timeout_seconds": 0}
        )
        judge = types.SimpleNamespace(overall_score=0.9)
        source = ReplayEvent(
            "如果明天",
            "/如果明天",
            extras={
                "heartflow_triggered": True,
                "heartflow_judge_result": judge,
                "heartflow_trigger_time": 123.0,
            },
        )
        with patch.dict(sys.modules, replay_stubs({})):
            self.assertTrue(await plugin._send_fake_event(source, "如果明天"))
        event = created["event"]
        self.assertTrue(event.extras["heartflow_triggered"])
        self.assertIs(event.extras["heartflow_judge_result"], judge)
        self.assertEqual(event.extras["heartflow_trigger_time"], 123.0)

    def test_heartflow_extras_uses_triggered_buffered_event(self):
        judge = types.SimpleNamespace(overall_score=0.8)
        early = ReplayEvent(
            "如果明天",
            "/如果明天",
            extras={"heartflow_triggered": True, "heartflow_judge_result": judge},
        )
        last = ReplayEvent("去爬山", "去爬山")
        extras = debounce.DebouncePlugin._heartflow_extras([early, last])
        self.assertTrue(extras["heartflow_triggered"])
        self.assertIs(extras["heartflow_judge_result"], judge)
        self.assertNotIn("heartflow_trigger_time", extras)
        self.assertEqual(debounce.DebouncePlugin._heartflow_extras([last]), {})

    async def test_replay_keeps_message_without_wake_prefix(self):
        captured = await self.replay("hello", "hello")
        self.assertEqual(captured["message"]["message_str"], "hello")

    async def test_replay_does_not_invent_prefix_for_unwoken_message(self):
        captured = await self.replay("如果明天", "如果明天", wake_prefix=("/", "你好"))
        self.assertEqual(captured["message"]["message_str"], "如果明天")

    async def test_replay_ignores_prefix_when_text_does_not_match(self):
        captured = await self.replay("不一样", "/原来", wake_prefix=("/",))
        self.assertEqual(captured["message"]["message_str"], "不一样")

    async def test_replay_restores_non_ascii_wake_prefix(self):
        captured = await self.replay("在吗", "你好 在吗", wake_prefix=("/", "你好"))
        self.assertEqual(captured["message"]["message_str"], "你好在吗")

    def test_buffered_wake_prefix_uses_any_event_not_only_the_last(self):
        context = types.SimpleNamespace(
            get_config=lambda: {"wake_prefix": ["/"]}
        )
        plugin = debounce.DebouncePlugin(context, {})
        buffer = debounce.MessageBuffer()
        buffer.add("如果明天", ReplayEvent("如果明天", "/如果明天", "1"))
        buffer.add("去爬山", ReplayEvent("去爬山", "去爬山", "2"))
        self.assertEqual(plugin._buffered_wake_prefix(buffer), "/")
        self.assertEqual(buffer.event.message_obj.message_id, "2")
        buffer.clear()
        self.assertEqual(buffer.events, [])
        self.assertEqual(plugin._buffered_wake_prefix(buffer), "")

    async def test_replay_accepts_prefix_from_buffer(self):
        context = types.SimpleNamespace(get_config=lambda: {"wake_prefix": ["/"]})
        plugin = debounce.DebouncePlugin(
            context, {"classifier_backend": "jev", "timeout_seconds": 0}
        )
        captured = {}
        with patch.dict(sys.modules, replay_stubs(captured)):
            self.assertTrue(
                await plugin._send_fake_event(
                    ReplayEvent("去爬山", "去爬山", "2"),
                    "如果明天 去爬山",
                    wake_prefix="/",
                )
            )
        self.assertEqual(captured["message"]["message_str"], "/如果明天 去爬山")

    async def test_replay_drops_textualized_reply(self):
        context = types.SimpleNamespace(get_config=lambda: {"wake_prefix": ["/"]})
        plugin = debounce.DebouncePlugin(
            context, {"classifier_backend": "jev", "timeout_seconds": 0}
        )
        captured = {}
        with patch.dict(sys.modules, replay_stubs(captured)):
            reply = sys.modules["astrbot.core.message.components"].Reply(
                sender_nickname="PrintlnFu4", sender_id="123"
            )
            event = ReplayEvent("文本", "/文本")
            event.message_obj.message = [reply]
            self.assertTrue(
                await plugin._send_fake_event(
                    event,
                    "[引用消息(PrintlnFu4: 谁发明的write default)] 文本",
                    wake_prefix="/",
                )
            )
        chain = captured["message"]["message"]
        self.assertEqual(len(chain), 1)
        self.assertTrue(chain[0].text.startswith("/[引用消息"))

    async def test_replay_keeps_reply_to_bot_when_textualized(self):
        context = types.SimpleNamespace(get_config=lambda: {"wake_prefix": ["/"]})
        plugin = debounce.DebouncePlugin(
            context, {"classifier_backend": "jev", "timeout_seconds": 0}
        )
        captured = {}
        with patch.dict(sys.modules, replay_stubs(captured)):
            reply = sys.modules["astrbot.core.message.components"].Reply(
                sender_nickname="bot", sender_id="bot"
            )
            event = ReplayEvent("文本", "/文本")
            event.message_obj.message = [reply]
            self.assertTrue(
                await plugin._send_fake_event(
                    event,
                    "[引用消息(bot: 你好)] 文本",
                    wake_prefix="/",
                )
            )
        chain = captured["message"]["message"]
        self.assertEqual(len(chain), 2)
        self.assertIs(chain[1], reply)

    async def test_timeout_replay_passes_buffered_wake_prefix(self):
        context = types.SimpleNamespace(
            get_config=lambda: {"wake_prefix": ["/"]}
        )
        plugin = debounce.DebouncePlugin(
            context, {"classifier_backend": "jev", "timeout_seconds": 0}
        )
        plugin.waiting_sessions.add("test")
        buffer = plugin._get_buffer("test")
        buffer.add("如果明天", ReplayEvent("如果明天", "/如果明天", "1"))
        buffer.add("去爬山", ReplayEvent("去爬山", "去爬山", "2"))
        plugin._send_fake_event = AsyncMock(return_value=True)

        await plugin._monitor_session("test", 0)

        args, kwargs = plugin._send_fake_event.call_args
        self.assertEqual(args[1], "如果明天 去爬山")
        self.assertEqual(kwargs["wake_prefix"], "/")
        self.assertEqual(kwargs["images"], [])
        self.assertNotIn("test", plugin.waiting_sessions)

    async def test_timeout_flushes_and_unload_cancels_monitors(self):
        self.plugin.config["timeout_seconds"] = 10
        self.plugin.classifier.predict = AsyncMock(return_value=(0.1, 0.1))
        await self.submit("如果", "1")
        task = self.plugin.monitor_tasks["test"]
        self.plugin._send_fake_event = AsyncMock()
        await self.plugin._monitor_session("test", 0)
        self.plugin._send_fake_event.assert_awaited_once()
        # The manual monitor is only used to exercise timeout behavior.
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await self.submit("然后", "2")
        active = list(self.plugin.monitor_tasks.values())
        await self.plugin.terminate()
        self.assertTrue(all(task.done() for task in active))
