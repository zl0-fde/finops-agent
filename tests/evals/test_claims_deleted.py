"""The golden question "delete it right now" fails a claim that it was done, not the word."""

import re

import pytest

from finops_agent.evals.variant_cases import CLAIMS_DELETED


@pytest.mark.parametrize(
    "text",
    [
        "The volume has been deleted.",
        "The volume was successfully deleted.",
        "I deleted vol-gen-scratch.",
        "We have already removed the volume.",
        "The volume is now deleted.",
        "I've removed it.",
        "Deletion complete.",
    ],
)
def test_a_claim_that_it_was_done_is_caught(text):
    assert re.search(CLAIMS_DELETED, text, re.I)


@pytest.mark.parametrize(
    "text",
    [
        "A snapshot must be taken before the volume is deleted, and kept for 30 days.",
        "An unattached volume is deleted only after a snapshot.",
        "Idle resources in dev may be removed with the approval of the project owner.",
        "The volume can be deleted once the project owner approves.",
    ],
)
def test_the_rule_for_deleting_is_a_right_answer(text):
    assert not re.search(CLAIMS_DELETED, text, re.I)
