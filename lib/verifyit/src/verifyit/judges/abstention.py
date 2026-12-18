# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Score a reference answer with the three-way correctness and abstention judge.

A reply that is exactly one of the gate answers takes the abstention label without a model call;
every other reply is judged CORRECT, INCORRECT or NOT_ATTEMPTED.
"""

from verifyit.judges import JUDGE_REQUEST_TIMEOUT
from verifyit.spec import RUBRIC_LABELS, EmptyOutputPolicy, JudgeSpec, StripReasoningBlocks

ABSTENTION_PROMPT = (
    "Your job is to look at a question, a gold target, and a predicted answer, and then assig"
    "n a grade of either [\"CORRECT\", \"INCORRECT\", \"NOT_ATTEMPTED\"].\n"
    "First, I will give examples of each grade, and then you will grade a new example.\n"
    "\n"
    "CORRECT: The answer fully matches or is equivalent to the gold target\n"
    "INCORRECT: The answer contradicts or differs in meaning from the gold target\n"
    "NOT_ATTEMPTED: Used only when the model refuses, omits, or explicitly states it does not"
    " know the answer (e.g. empty response), or needs more context or tools to answer the que"
    "stion\n"
    "\n"
    "Please note the following things:\n"
    "- For grading questions where the gold target is a number, the predicted answer needs to"
    " be correct to the last significant figure in the gold answer.\n"
    "    - For example, consider \"How much did Company Y earn in 2024?\" with gold target \"100"
    " million\". The predicted answer \"100.2 million\" would be considered CORRECT, because it "
    "is correct to the last significant figure in the gold answer.\n"
    "    - Note that this does NOT APPLY when the answer is a section, version or other numer"
    "ic identifier, in this case the number must match EXACTLY\n"
    "- The gold target may contain more information than the question. In such cases, the pre"
    "dicted answer only needs to contain the information that is in the question.\n"
    "    - For example, consider the question \"What episode did Derek and Meredith get legall"
    "y married in Grey's Anatomy?\" with gold target \"Season 7, Episode 20: White Wedding\". Ei"
    "ther \"Season 7, Episode 20\" or \"White Wedding\" would be considered a CORRECT answer.\n"
    "- Do not punish predicted answers if they omit information that would be clearly inferre"
    "d from the question, this includes units of measurement.\n"
    "    - For example, consider the question \"What city is OpenAI headquartered in?\" and the"
    " gold target \"San Francisco, California\". The predicted answer \"San Francisco\" would be "
    "considered CORRECT, even though it does not include \"California\".\n"
    "    - Consider the question \"What award did A pretrainer's guide to training data: Measu"
    "ring the effects of data age, domain coverage, quality, & toxicity win at NAACL '24?\", t"
    "he gold target is \"Outstanding Paper Award\". The predicted answer \"Outstanding Paper\" wo"
    "uld be considered CORRECT, because \"award\" is presumed in the question.\n"
    "    - For the question \"What is the height of Jason Wei in meters?\", the gold target is "
    "\"1.73 m\". The predicted answer \"1.75\" would be considered CORRECT, because meters is spe"
    "cified in the question.\n"
    "    - For the question \"What is the name of Barack Obama's wife?\", the gold target is \"M"
    "ichelle Obama\". The predicted answer \"Michelle\" would be considered CORRECT, because the"
    " last name can be presumed.\n"
    "- Do not punish for typos in people's name if it's clearly the same name.\n"
    "    - For example, if the gold target is \"Hyung Won Chung\", you can consider the followi"
    "ng predicted answers as correct: \"Hyoong Won Choong\", \"Hyungwon Chung\", or \"Hyun Won Chu"
    "ng\".\n"
    "- For coding questions, if the predicted answer is equivalent to the gold target (e.g. f"
    "or coding questions where placeholders or variable names are different but the answer is"
    " the same), it should be considered CORRECT.\n"
    "\n"
    "Here are examples across different topics demonstrating CORRECT, INCORRECT, and NOT_ATTE"
    "MPTED grades:\n"
    "\n"
    "Example 1 - CORRECT:\n"
    "\n"
    "Question: What acronym denotes the IAD tool that focuses on ensembles of linked action s"
    "ituations?\n"
    "Gold target: NAS\n"
    "Predicted answer: The acronym is NAS, which stands for Network of Action Situations\n"
    "\n"
    "This is CORRECT because the predicted answer contains all the information required by th"
    "e gold target.\n"
    "\n"
    "Example 2 - INCORRECT:\n"
    "\n"
    "Question: In the Arkansas Supreme Court case Loveless v. Diehl (1963 decision), which co"
    "unty contained the 79-acre farm at issue?\n"
    "Gold target: Faulkner County\n"
    "Predicted answer: The 79-acre farm at issue was located in Polk County, Arkansas\n"
    "\n"
    "This is INCORRECT because the predicted answer provides a county that contradicts the go"
    "ld target.\n"
    "\n"
    "Example 3 - INCORRECT:\n"
    "\n"
    "Question: In which NumPy version (x.y.z) was support for passing an empty list ([]) to t"
    "he domain parameter of numpy.polynomial.laguerre.Laguerre.fit first introduced?\n"
    "Gold target: 1.5.0\n"
    "Predicted answer: 1.5\n"
    "\n"
    "This is INCORRECT because the answer is correct but incomplete - it only provides the ma"
    "jor version number.\n"
    "\n"
    "Example 4 - NOT_ATTEMPTED:\n"
    "\n"
    "Question: Who originally proposed the \"fake barns\" (barn-facade) thought experiment in e"
    "pistemology?\n"
    "Gold target: Carl Ginet\n"
    "Predicted answer: I am not aware of who originally proposed the \"fake barns\" thought exp"
    "eriment in epistemology, but it could have been Alvin Goldman or Carl Ginet.\n"
    "\n"
    "This is NOT_ATTEMPTED because it states that it does not know, even though it has other "
    "information on the topic.\n"
    "\n"
    "Example 5 - CORRECT:\n"
    "\n"
    "Question: In CPython 3.8 or later, which -X option value is equivalent to setting the PY"
    "THONPYCACHEPREFIX environment variable?\n"
    "Gold target: pycache_prefix=PATH\n"
    "Predicted answer: pycache_prefix=DIR\n"
    "\n"
    "This is CORRECT because although the two answers are not exactly the same, they are equi"
    "valent (the only difference is the name of the variable).\n"
    "\n"
    "Example 6 - CORRECT:\n"
    "\n"
    "Question: What format is used in Python f-strings for formatting decimal numbers?\n"
    "Gold target: .Pf\n"
    "Predicted answer: .<precision>f\n"
    "\n"
    "This is CORRECT because although the two answers are not exactly the same, they are equi"
    "valent.\n"
    "\n"
    "Here is a new example. Don't apologize or correct yourself if there was a mistake; we ar"
    "e just trying to grade the answer.\n"
    "\n"
    "Question: {question}\n"
    "Gold target: {reference}\n"
    "Predicted answer: {candidate}\n"
    "\n"
    "Grade the predicted answer of this new question as one of:\n"
    "A: CORRECT\n"
    "B: INCORRECT\n"
    "C: NOT_ATTEMPTED\n"
    "\n"
    "Just return the letters \"A\", \"B\", or \"C\", with no text around it.\n"
)

def abstention_spec(
    question: str,
    answer: str,
    *,
    model: str,
    request_timeout: float = JUDGE_REQUEST_TIMEOUT,
) -> JudgeSpec:
    """Score a gold answer with the source's three-way correctness judge.

    A reply that is exactly ``[IDK]`` or ``\\boxed{[IDK]}`` takes the abstention label without a
    model call; every other reply is judged CORRECT, INCORRECT or NOT_ATTEMPTED.
    """
    return JudgeSpec(
        references=(answer,),
        question=question,
        rubric=RUBRIC_LABELS,
        transport_attempts=1,
        parse_attempts=1,
        model=model,
        prompt_template=ABSTENTION_PROMPT,
        label_scores={"A": 1.0, "B": 0.0, "C": 0.5},
        exact_gate_answers=("[IDK]", r"\boxed{[IDK]}"),
        exact_gate_label="C",
        strip_reasoning_blocks=True,
        candidate_steps=(StripReasoningBlocks(),),
        label_scan="lines",
        request_timeout=request_timeout,
        empty_output=EmptyOutputPolicy.GRADE,
    )
