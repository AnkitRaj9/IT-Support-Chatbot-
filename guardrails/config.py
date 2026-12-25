from nemoguardrails import LLMRails


def init(app: LLMRails):
    """Runs once when the rails load. Settings are handed to the actions."""
    app.register_action_param(
        "settings",
        {
            "screen_model": "gpt-4o-mini",
            "dump_words": 25,   # an answer repeating this many words in a row from a chunk is a dump
        },
    )