"""Check the actual last token in each PP0 replay allocation, after the ACK."""
import torch

from .protocol import CONTEXT


def receipt(sessions, batch, feedback, last_input):
    feedback.validate(batch)
    owner, = batch.requests
    commit, = feedback.commits
    if (len(sessions) != 4 or owner.last or owner.end != CONTEXT-2+int(owner.decode)
            or commit.finished != owner.decode or (commit.token is not None) != owner.decode):
        raise ValueError("unexpected L1 context or feedback")
    # The still pending input in the prefill replay is the actual query
    # consumed by the separately seeded L1 decode. Its sample fills the log.
    expected = [int(last_input)]
    if owner.decode:
        expected.append(commit.token)
    for session in sessions:
        if session.users != [(owner.request_id,owner.generation)]:
            raise ValueError("unexpected L1 owner")
        (ptr,capacity), = session.allocations
        if capacity != CONTEXT:
            raise ValueError("wrong L1 log size")
        actual = session.dev.get(ptr+4*(CONTEXT-2),len(expected),torch.int32).tolist()
        if actual != expected:
            raise ValueError(f"L1 rank {session.dev.rank} terminal log {actual} differs from {expected}")
    return dict(history=owner.history,processed=owner.end,capacity=CONTEXT,
                saved_input=expected[0],saved_sample=commit.token,
                positions_used=owner.end+int(owner.decode),finished=commit.finished)
