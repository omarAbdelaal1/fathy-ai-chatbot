from typing import Callable, Awaitable
from backend.app.schemas import Message, Role


def normalize_to_pairs(history: list[Message]) -> list[Message]:
    """
    Ensure the history strictly consists of complete (USER, ASSISTANT) pairs.
    If corrupted or unpaired, drop from the oldest end until clean pairs are formed.
    """
    if not history:
        return []

    cleaned = list(history)
    while cleaned and cleaned[0].role != Role.USER:
        cleaned.pop(0)

    valid_pairs: list[Message] = []
    i = 0
    while i + 1 < len(cleaned):
        if cleaned[i].role == Role.USER and cleaned[i + 1].role == Role.ASSISTANT:
            valid_pairs.append(cleaned[i])
            valid_pairs.append(cleaned[i + 1])
            i += 2
        else:
            i += 1

    return valid_pairs


def prune_history_fifo(
    history: list[Message],
    new_user_content: str,
    token_counter: Callable[[list[Message], str], int],
    budget: int,
) -> tuple[list[Message], int]:
    """
    Strict FIFO whole-pair pruning algorithm (synchronous token counter).
    """
    valid_history = normalize_to_pairs(history)
    initial_pairs = len(valid_history) // 2
    pairs_pruned = (len(history) // 2) - initial_pairs if len(history) % 2 == 0 else 0

    current_tokens = token_counter(valid_history, new_user_content)

    while current_tokens > budget and len(valid_history) >= 2:
        valid_history = valid_history[2:]
        pairs_pruned += 1
        current_tokens = token_counter(valid_history, new_user_content)

    return valid_history, pairs_pruned


async def prune_history_fifo_with_count_async(
    history: list[Message],
    new_user_content: str,
    token_counter: Callable[[list[Message], str], Awaitable[int]],
    budget: int,
) -> tuple[list[Message], int, int]:
    """
    Strict FIFO whole-pair pruning algorithm returning (retained_history, pairs_pruned, token_count).
    """
    valid_history = normalize_to_pairs(history)
    initial_pairs = len(valid_history) // 2
    pairs_pruned = (len(history) // 2) - initial_pairs if len(history) % 2 == 0 else 0

    current_tokens = await token_counter(valid_history, new_user_content)

    while current_tokens > budget and len(valid_history) >= 2:
        valid_history = valid_history[2:]
        pairs_pruned += 1
        current_tokens = await token_counter(valid_history, new_user_content)

    return valid_history, pairs_pruned, current_tokens


async def prune_history_fifo_async(
    history: list[Message],
    new_user_content: str,
    token_counter: Callable[[list[Message], str], Awaitable[int]],
    budget: int,
) -> tuple[list[Message], int]:
    """
    Strict FIFO whole-pair pruning algorithm (asynchronous token counter).
    """
    retained, pairs_pruned, _ = await prune_history_fifo_with_count_async(
        history, new_user_content, token_counter, budget
    )
    return retained, pairs_pruned
