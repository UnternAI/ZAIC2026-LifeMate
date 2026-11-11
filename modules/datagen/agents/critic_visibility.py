import json


def ask_capture(rollout):
    if rollout.terminal != "ask" or not rollout.turns or not rollout.captures:
        raise ValueError("missing terminal ASK capture")
    turn = rollout.turns[-1]
    capture = rollout.captures[-1]
    if (
        not turn.call
        or turn.call["name"] != "sys.ask_missing_info"
        or (turn.round, turn.capture_sha1) != (capture.round, capture.prompt_sha1)
    ):
        raise ValueError("capture is not bound to the terminal ASK")
    return capture


def critic_conversation(messages):

    last_user = max(
        i for i, message in enumerate(messages) if message["role"] == "user"
    )
    conversation = []
    for index, message in enumerate(messages[1:], start=1):
        role = message["role"]
        if role == "assistant" and message.get("tool_calls"):
            conversation.append(
                {
                    "role": role,
                    "content": message.get("content", "") if index < last_user else "",
                    "tool_calls": [
                        {"function": call["function"]} for call in message["tool_calls"]
                    ],
                }
            )
        elif role in {"tool", "user"} or (role == "assistant" and index < last_user):
            conversation.append({"role": role, "content": message.get("content", "")})
    return conversation
