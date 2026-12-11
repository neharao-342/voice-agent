"""Binary wire protocol shared by server and browser.

Every binary WebSocket message = 9-byte header + payload
    byte 0      : message type (see constants below)
    bytes 1..8  : float64 little-endian, sender timestamp in ms (Date.now()-style)
    bytes 9..   : payload

Control messages (ping, hello, events, stats) are JSON text messages.
"""
import struct

MSG_AUDIO_IN = 0x01    # client -> server: PCM16 mono 16 kHz
MSG_VIDEO_IN = 0x02    # client -> server: one JPEG frame
MSG_AUDIO_OUT = 0x03   # server -> client: uint32 turn_id, uint32 sample_rate, then PCM16 mono TTS audio

HEADER = struct.Struct("<Bd")
HEADER_SIZE = HEADER.size  # 9


class ProtocolError(ValueError):
    pass


def unpack(data: bytes) -> tuple[int, float, bytes]:
    if len(data) < HEADER_SIZE:
        raise ProtocolError(f"message too short ({len(data)} bytes)")
    msg_type, ts = HEADER.unpack_from(data, 0)
    if msg_type not in (MSG_AUDIO_IN, MSG_VIDEO_IN):
        raise ProtocolError(f"unknown message type {msg_type}")
    return msg_type, ts, data[HEADER_SIZE:]


def pack(msg_type: int, ts_ms: float, payload: bytes) -> bytes:
    return HEADER.pack(msg_type, ts_ms) + payload
