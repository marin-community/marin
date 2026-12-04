# Editorial triage

## Find candidate records

- For a logbook, use the added or materially changed task file under `index/`
  on [marin-logbooks main](https://github.com/marin-community/marin-logbooks/tree/main/index).
  Use the record path and merge revision to identify the input. Compare an
  updated record with its previous version and evaluate the new finding. Skip
  generated `INDEX.md` changes and mechanical edits to task files.
- For a Marin issue, look for closed issues labeled `experiment`. Give priority
  to agent-authored records and threads where readers have to reconstruct the
  result from several comments. Use `agent-generated` and marked agent comments
  as discovery signals. Check why the issue closed. Find the final result,
  read any later corrections, and follow links to the measured runs, code, or
  data. Skip issues that closed without a usable result.

For a manual trial, evaluate the supplied record or issue directly. Check for
a linked logbook or issue before counting a finding as a separate candidate.

## Pick the stories

Read the source record, the linked coordinating issue and commit-pinned
notebook where they exist, and any public benchmark, report, or contribution
needed to verify the claim. A record may support zero, one, or several posts.
Look for distinct findings across systems, data, and ML work. Evaluate each
finding on its own evidence.

Before outlining, compare the candidate takeaways side by side. Keep a
separate post when it gives its intended readers a distinct, useful lesson
with enough evidence to carry the story. When several candidates lead to
the same takeaway, keep one post centered on the strongest evidence. Use a
diagnostic or follow-up as supporting evidence when it helps readers
understand that takeaway. If a follow-up changes the interpretation of an
existing Research Note, propose an update to that note in the editorial
handoff. Leave the remaining findings in the source record.

For each candidate, look for an existing report or blog post covering it. If a
human-authored report or post already covers it, defer to that write-up. Skip
drafting and link to it in the editorial handoff.

Draft when the evidence gives a reader outside Marin a concrete observation,
engineering tradeoff, or failed approach they can learn from. A small result
can qualify.

Give priority to engineering changes and the decisions they informed. A
deployment comparison can support a practical decision when several factors
changed together. Name the factors and scope the result to the deployments
tested. Debugging usually belongs in the logbook or supports the main story.
Give it a standalone post when it establishes a failure mode readers are
likely to encounter or offers a diagnostic technique they can reuse.

When the main finding is negative, skip it unless one of these applies:

- The project took more than one day. Check the project timeline.
- The finding provides evidence against a specific result in a publication
  or arXiv preprint. Check the original claim.
- The finding is especially interesting. State in the editorial handoff what
  a reader could learn from it and what evidence supports that lesson.

Skip records that only announce work, link an archive, or repeat an existing
post without new evidence. If no candidate qualifies, return one sentence
explaining why there is no draft.

For an experiment, recover the original question and motivation from the
design record. Identify the comparison and outcome the team chose to answer
that question. A follow-up can lead when it is the main contribution. Explain
what prompted it and how its question or design differs from the original
experiment.

Establish the baseline, scope, and decision the main finding supports. Check
which revision produced each number. Keep historical and current measurements
distinct, and distinguish kernel benchmarks from
whole-model performance. When the measured and current versions differ,
identify the measured version in the first result sentence. Give the workload,
comparison, and scope of any secondary observation you keep.
