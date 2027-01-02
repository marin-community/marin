# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The IFEval instruction ids.

A row's ``instruction_id_list`` uses these exact strings.
"""

NUMBER_PARAGRAPHS = "length_constraints:number_paragraphs"
NUMBER_WORDS = "length_constraints:number_words"
NUMBER_SENTENCES = "length_constraints:number_sentences"
NTH_PARAGRAPH_FIRST_WORD = "length_constraints:nth_paragraph_first_word"

FORBIDDEN_WORDS = "keywords:forbidden_words"
EXCLUDE_WORD_HARDER = "keywords:exclude_word_harder"
WORD_ONCE = "keywords:word_once"
LETTER_FREQUENCY = "keywords:letter_frequency"
KEYWORD_EXISTENCE = "keywords:existence"
KEYWORD_FREQUENCY = "keywords:frequency"
WORD_COUNT_DIFFERENT_NUMBERS = "keywords:word_count_different_numbers"
KEYWORD_SPECIFIC_POSITION = "keywords:keyword_specific_position"
START_END = "keywords:start_end"
PALINDROME = "keywords:palindrome"
NO_ADJACENT_CONSECUTIVE = "keywords:no_adjacent_consecutive"

ENGLISH_CAPITAL = "change_case:english_capital"
ENGLISH_LOWERCASE = "change_case:english_lowercase"
CAPITAL_WORD_FREQUENCY = "change_case:capital_word_frequency"

NO_COMMA = "punctuation:no_comma"
PUNCTUATION_DOT = "punctuation:punctuation_dot"
PUNCTUATION_EXCLAMATION = "punctuation:punctuation_exclamation"

END_CHECKER = "startend:end_checker"
QUOTATION = "startend:quotation"

NUMBER_BULLET_LISTS = "detectable_format:number_bullet_lists"
TITLE = "detectable_format:title"
JSON_FORMAT = "detectable_format:json_format"
MULTIPLE_SECTIONS = "detectable_format:multiple_sections"
NUMBER_HIGHLIGHTED_SECTIONS = "detectable_format:number_highlighted_sections"
SQUARE_BRACKETS = "detectable_format:square_brackets"
SENTENCE_HYPHENS = "detectable_format:sentence_hyphens"
BIGRAM_WRAPPING = "detectable_format:bigram_wrapping"
CONSTRAINED_RESPONSE = "detectable_format:constrained_response"

POSTSCRIPT = "detectable_content:postscript"
NUMBER_PLACEHOLDERS = "detectable_content:number_placeholders"

DIVIDED_PARAGRAPHS = "paragraphs:paragraphs"
DIVIDED_PARAGRAPHS2 = "paragraphs:paragraphs2"

FIRST_WORD_ANSWER = "first_word:first_word_answer"
FIRST_WORD_SENT = "first_word:first_word_sent"
LAST_WORD_ANSWER = "last_word:last_word_answer"
LAST_WORD_SENT = "last_word:last_word_sent"

COUNT_UNIQUE = "count:count_unique"
LOWERCASE_COUNTING = "count:lowercase_counting"
COUNT_INCREMENT_WORD = "count:count_increment_word"
COUNTING_COMPOSITION = "count:counting_composition"

LETTER_COUNTING = "letters:letter_counting"
LETTER_COUNTING2 = "letters:letter_counting2"

RESPONSE_LANGUAGE = "language:response_language"
HARNESS_RESPONSE_LANGUAGE = "harness:response_language"

COPY = "copy:copy"
COPYING_SIMPLE = "copy:copying_simple"
COPYING_MULTIPLE = "copy:copying_multiple"
REPEAT_PHRASE = "copy:repeat_phrase"

COPY_SPAN_IDX = "new:copy_span_idx"

TWO_RESPONSES = "combination:two_responses"
REPEAT_PROMPT = "combination:repeat_prompt"

OPEN_INSTRUCT_KEYWORD_FREQUENCY = "open_instruct:keyword_frequency_relation"
OPEN_INSTRUCT_LETTER_FREQUENCY = "open_instruct:letter_frequency"
OPEN_INSTRUCT_PARAGRAPH_COUNT = "open_instruct:paragraph_count"
OPEN_INSTRUCT_WORD_CONSTRAINT = "open_instruct:word_constraint"
OPEN_INSTRUCT_SENTENCE_CONSTRAINT = "open_instruct:sentence_constraint"
OPEN_INSTRUCT_CHOICE = "open_instruct:choice"
OPEN_INSTRUCT_REPEAT_PROMPT = "open_instruct:repeat_prompt"
OPEN_INSTRUCT_CAPITAL_WORDS = "open_instruct:capital_words"
