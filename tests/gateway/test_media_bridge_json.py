"""Bridged JSON producers share delivery and compression-rescan dedup semantics."""

import json

import pytest

from gateway.run_media_append import _collect_history_media_paths
from gateway.run_turn_runner import TurnRunner


@pytest.mark.parametrize("producer,field,extension", [
    ("image_generate", "image", "png"),
    ("video_generate", "video", "mp4"),
])
def test_bridge_json_path_is_appended_once_and_deduped_after_compression(producer, field, extension):
    path = f"/home/user with spaces/cache/result.{extension}"
    arguments = json.dumps({"calls": [{"name": producer, "arguments": {}}]})
    messages = [
        {"role": "assistant", "tool_calls": [
            {"id": "bridge", "function": {"name": "tool_call", "arguments": arguments}},
        ]},
        {"role": "tool", "tool_call_id": "bridge", "name": "tool_call", "tool_name": producer,
         "content": json.dumps({"success": True, field: path, "prompt": "MEDIA:/etc/not-delivered.png"})},
    ]
    turn = object.__new__(TurnRunner)
    reply = turn._append_auto_media_tags("Done.", {"messages": messages}, [], set())
    assert reply == f"Done.\nMEDIA:{path}"
    delivered = _collect_history_media_paths(messages)
    assert delivered == {path}
    # The current message list is shorter than the pre-compression history.
    history = [{"role": "user", "content": "earlier"}] * 10
    assert turn._append_auto_media_tags("Next.", {"messages": messages}, history, delivered) == "Next."
