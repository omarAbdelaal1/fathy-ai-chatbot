import pytest
from backend.app.schemas import Message, Role
from backend.app.pruning import prune_history_fifo

def mock_token_counter(messages: list[Message], current_user_msg: str) -> int:
    # 10 tokens per message in history + 5 tokens for current message
    return len(messages) * 10 + 5

def test_no_pruning_needed_within_budget():
    history = [
        Message(role=Role.USER, content="Hello"),
        Message(role=Role.ASSISTANT, content="Hi there!")
    ]
    pruned, pairs_pruned = prune_history_fifo(history, "How are you?", mock_token_counter, budget=50)
    assert len(pruned) == 2
    assert pairs_pruned == 0
    assert pruned[0].content == "Hello"
    assert pruned[1].content == "Hi there!"

def test_whole_pair_fifo_pruning_removes_oldest_first():
    history = [
        Message(role=Role.USER, content="Turn 1 User"),
        Message(role=Role.ASSISTANT, content="Turn 1 Assistant"),
        Message(role=Role.USER, content="Turn 2 User"),
        Message(role=Role.ASSISTANT, content="Turn 2 Assistant"),
    ]
    # Total tokens for history + new = 4*10 + 5 = 45 tokens.
    # If budget is 30, dropping 1 pair yields 2*10 + 5 = 25 tokens <= 30.
    pruned, pairs_pruned = prune_history_fifo(history, "Turn 3 User", mock_token_counter, budget=30)
    assert len(pruned) == 2
    assert pairs_pruned == 1
    # Turn 1 should be gone, Turn 2 retained
    assert pruned[0].content == "Turn 2 User"
    assert pruned[1].content == "Turn 2 Assistant"

def test_prunes_all_pairs_if_budget_is_tiny_but_keeps_user_message():
    history = [
        Message(role=Role.USER, content="Turn 1 User"),
        Message(role=Role.ASSISTANT, content="Turn 1 Assistant"),
    ]
    # Current message alone is 5 tokens. If budget is 10, history of 2 msgs (25 tokens) must be pruned completely
    pruned, pairs_pruned = prune_history_fifo(history, "Turn 2 User", mock_token_counter, budget=10)
    assert len(pruned) == 0
    assert pairs_pruned == 1

def test_odd_history_defense_handles_or_cleans_unpaired():
    # Defensive: if somehow an unpaired history exists, whole-pair ensures we prune down to valid pairs
    history = [
        Message(role=Role.USER, content="Unpaired Turn 1 User"),
        Message(role=Role.USER, content="Turn 2 User"),
        Message(role=Role.ASSISTANT, content="Turn 2 Assistant"),
    ]
    # Prunes to ensure complete pairs
    pruned, pairs_pruned = prune_history_fifo(history, "Turn 3 User", mock_token_counter, budget=100)
    assert len(pruned) == 2
    assert pruned[0].content == "Turn 2 User"
    assert pruned[1].content == "Turn 2 Assistant"
