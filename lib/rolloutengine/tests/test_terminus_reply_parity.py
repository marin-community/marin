# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""verifyit's Terminus reply parser accepts exactly the replies the Terminus-2 agent executes."""

import pytest
from verifyit.terminus_reply import TerminusReplyError, parse_terminus_reply

from rolloutengine.agents.terminus.terminus_json_plain_parser import TerminusJSONPlainParser

REPLIES = [
    '{"analysis": "a", "plan": "p", "commands": [{"keystrokes": "ls\\n", "duration": 0.1}]}',
    '{"analysis": "a", "plan": "p", "commands": [], "task_complete": true}',
    '{"analysis": "a", "plan": "p", "commands": [], "task_complete": "Yes"}',
    '{"analysis": "a", "plan": "p", "commands": [], "task_complete": 0}',
    '<|end_think|>Sure.\n{"analysis": "a", "plan": "p", "commands": [{"keystrokes": "make\\n"}]}\nThanks',
    '{"plan": "p", "analysis": "a", "commands": [{"keystrokes": "a\\n"}, {"keystrokes": "b"}]}',
    '{"analysis": "a", "plan": "p", "commands": [{"keystrokes": "echo \\"}\\"\\n"}]}',
    '{"analysis": "a", "plan": "p", "commands": [{"keystrokes": "ls\\n"}]',
    '{"analysis": "a", "plan": "p", "commands": [{"keystrokes": "ls\\n", "duration": "fast", "x": 1}]}',
    '{"analysis": "a", "plan": "p", "commands": ["ls"], "task_complete": true}',
    '{"analysis": "a", "plan": "p", "commands": ["ls"]}',
    '{"analysis": "a", "plan": "p", "commands": [{"duration": 1}]}',
    '{"analysis": "a", "plan": "p", "commands": [{"keystrokes": ["ls"]}]}',
    '{"analysis": "a", "plan": "p", "commands": "ls"}',
    '{"analysis": "a", "commands": []}',
    "prose {not json} more prose",
    'prefix {"x": {"analysis": "a", "plan": "p", "commands": []}}',
    "[]",
    "",
]


@pytest.mark.parametrize("text", REPLIES)
def test_parsers_agree(text):
    agent = TerminusJSONPlainParser().parse_response(text)
    try:
        parsed = parse_terminus_reply(text)
    except TerminusReplyError:
        assert agent.error
        return
    assert not agent.error
    assert parsed.keystrokes == tuple(command.keystrokes for command in agent.commands)
    assert parsed.task_complete == bool(agent.is_task_complete)
