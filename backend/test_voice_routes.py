"""Voice route tests."""
import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketState

from app.api.routes.voice_live import _OPTIMISED_VAD, _run_live_session
from app.main import app


class _FakeWebSocket:
    def __init__(self, incoming):
        self._incoming = asyncio.Queue()
        for item in incoming:
            self._incoming.put_nowait(item)
        self.sent_json = []
        self.sent_bytes = []
        self.client_state = WebSocketState.CONNECTED
        self.application_state = WebSocketState.CONNECTED
        self.closed_codes = []

    async def receive(self):
        return await self._incoming.get()

    async def send_json(self, payload):
        self.sent_json.append(payload)

    async def send_bytes(self, payload):
        self.sent_bytes.append(payload)

    async def close(self, code=1000):
        self.closed_codes.append(code)
        self.client_state = WebSocketState.DISCONNECTED
        self.application_state = WebSocketState.DISCONNECTED


class _FakeLiveSession:
    def __init__(self, responses):
        self._responses = responses
        self.realtime_inputs = []
        self.client_contents = []
        self.tool_responses = []

    async def send_client_content(self, **kwargs):
        self.client_contents.append(kwargs)

    async def send_realtime_input(self, **kwargs):
        self.realtime_inputs.append(kwargs)

    async def send_tool_response(self, **kwargs):
        self.tool_responses.append(kwargs)

    async def receive(self):
        for item in self._responses:
            await asyncio.sleep(0)
            yield item
        await asyncio.sleep(0.05)


def _make_response(
    *,
    audio_bytes=None,
    interrupted=False,
    turn_complete=False,
    input_text=None,
    output_text=None,
):
    parts = []
    if audio_bytes is not None:
        parts.append(SimpleNamespace(inline_data=SimpleNamespace(data=audio_bytes)))
    model_turn = SimpleNamespace(parts=parts) if parts else None
    server_content = SimpleNamespace(
        interrupted=interrupted,
        interim_input_transcription=None,
        input_transcription=SimpleNamespace(text=input_text) if input_text else None,
        output_transcription=SimpleNamespace(text=output_text) if output_text else None,
        model_turn=model_turn,
        turn_complete=turn_complete,
    )
    return SimpleNamespace(
        go_away=None,
        tool_call_cancellation=None,
        server_content=server_content,
        tool_call=None,
    )


class TestVoiceRoutes(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_voice_live_endpoint_connects_and_handshakes(self):
        with self.client.websocket_connect("/api/voice/live?session_id=test-session&language=EN") as socket:
            message = socket.receive_json()
            self.assertEqual(message["type"], "ready")
            self.assertEqual(message["inputSampleRate"], 16000)
            self.assertEqual(message["outputSampleRate"], 24000)

    def test_legacy_token_does_not_redirect_to_second_voice_pipeline(self):
        response = self.client.get("/api/livekit/token")
        self.assertEqual(response.status_code, 410)
        self.assertIn("LiveKit", response.json()["detail"])
        self.assertNotIn("token", response.json())

    def test_vad_allows_natural_pauses(self):
        self.assertGreaterEqual(_OPTIMISED_VAD.silence_duration_ms, 500)
        self.assertGreaterEqual(_OPTIMISED_VAD.prefix_padding_ms, 250)

    def test_full_duplex_uplink_and_server_interrupt_audio_recovery(self):
        pcm_in = b"\x01\x02" * 320
        pcm_old = b"\x10\x00" * 160
        pcm_new = b"\x20\x00" * 160

        async def _run():
            done_receiving = asyncio.Event()

            class _DuplexSession(_FakeLiveSession):
                async def receive(self):
                    yield _make_response(audio_bytes=pcm_old)
                    await asyncio.sleep(0)
                    yield _make_response(interrupted=True)
                    await asyncio.sleep(0)
                    yield _make_response(audio_bytes=pcm_new, turn_complete=True)
                    done_receiving.set()
                    await asyncio.Event().wait()

            ws = _FakeWebSocket([
                {"type": "websocket.receive", "bytes": pcm_in},
                {"type": "websocket.receive", "text": '{"type": "audio_stream_end"}'},
            ])
            session = _DuplexSession([])
            assistant = MagicMock()

            async def _close_after_receive():
                await done_receiving.wait()
                await asyncio.sleep(0.02)
                await ws._incoming.put({"type": "websocket.receive", "text": '{"type": "end"}'})

            closer = asyncio.create_task(_close_after_receive())
            await _run_live_session(
                websocket=ws,
                session=session,
                assistant=assistant,
                actual_session_id="test-duplex",
                live_model="gemini-3.8-live",
                language="EN",
            )
            await closer
            return ws, session

        ws, session = asyncio.run(_run())

        # Uplink audio must NOT be dropped during greeting/assistant speaking
        audio_blobs = [item["audio"].data for item in session.realtime_inputs if "audio" in item]
        self.assertIn(pcm_in, audio_blobs)
        self.assertTrue(any(item.get("audio_stream_end") is True for item in session.realtime_inputs))

        # Audio after server_content.interrupted must NOT be dropped even before output_transcription
        self.assertEqual(ws.sent_bytes, [pcm_old, pcm_new])
        self.assertTrue(any(m.get("type") == "interrupted" for m in ws.sent_json))
        self.assertTrue(any(m.get("type") == "turn_complete" for m in ws.sent_json))

    def test_client_interrupt_suppresses_stale_tail_until_turn_complete(self):
        pcm_before = b"\x01\x00" * 100
        pcm_stale_tail = b"\x02\x00" * 100
        pcm_next_turn = b"\x03\x00" * 100

        async def _run():
            ws = _FakeWebSocket([])
            ready_to_interrupt = asyncio.Event()
            proceed_after_interrupt = asyncio.Event()

            class _SequencedSession(_FakeLiveSession):
                async def receive(self):
                    yield _make_response(audio_bytes=pcm_before)
                    ready_to_interrupt.set()
                    await proceed_after_interrupt.wait()
                    yield _make_response(audio_bytes=pcm_stale_tail, turn_complete=True)
                    yield _make_response(audio_bytes=pcm_next_turn, turn_complete=True)
                    await asyncio.Event().wait()

            session = _SequencedSession([])
            assistant = MagicMock()

            async def _driver():
                await ready_to_interrupt.wait()
                await asyncio.sleep(0.01)
                await ws._incoming.put({"type": "websocket.receive", "text": '{"type": "interrupt"}'})
                await asyncio.sleep(0.01)
                proceed_after_interrupt.set()
                await asyncio.sleep(0.05)
                await ws._incoming.put({"type": "websocket.receive", "text": '{"type": "end"}'})

            driver_task = asyncio.create_task(_driver())
            await _run_live_session(
                websocket=ws,
                session=session,
                assistant=assistant,
                actual_session_id="test-client-interrupt",
                live_model="gemini-3.8-live",
                language="EN",
            )
            await driver_task
            return ws

        ws = asyncio.run(_run())
        self.assertIn(pcm_before, ws.sent_bytes)
        self.assertNotIn(pcm_stale_tail, ws.sent_bytes)
        self.assertIn(pcm_next_turn, ws.sent_bytes)


if __name__ == "__main__":
    unittest.main()
