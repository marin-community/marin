# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Build a Big Mochi drop list (POLARIS or STEM MCQA) from a base version plus the reviewed drops.

Rounds 21 and 24 of the Polaris list are Rav's rollout reviews (`ROUND_21`, `ROUND_24`).
The 2026-12-16 listing is the never-solved answers review: tasks that no Big Mochi
training attempt solved, each checked by replaying every recorded answer through the
task's own grader and by re-deriving the reference. The STEM MCQA list holds the same
review's rows for that family; its ids are the ones the repaired RiMA cohort publishes.

Big Mochi task sets exclude every task in a `task_spec` drop list. This script copies a base
version of one source's drop list, appends the task spec of each reviewed drop that the base
does not already drop, and writes the result with a manifest to a new version folder. Version
folders are immutable: the script refuses to write into one that exists.

Run it on CoreWeave, where the drop lists live, as an Iris CPU job:

    python -m experiments.post_training.task_curation.scripts.big_mochi_polaris_drops \
        --source polaris --base-version 2026.12.14.13213646 --new-version 2026.12.15.2 --write

The Polaris list is the default source; `--source stem-mcqa` builds the STEM MCQA list.
"""

import argparse
import io
import json
import subprocess
from dataclasses import dataclass

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath

DROPS_ROOT = "s3://marin-us-east-02a/marin/rl-data/inputs/big-mochi-drops-polaris-v3"
STEM_MCQA_DROPS_ROOT = "s3://marin-us-east-02a/marin/rl-data/inputs/big-mochi-drops-stem-mcqa-v4"
POLARIS_RELEASE = (
    "hf://datasets/open-athena/polaris-project-polaris-dataset-53k-contracts-v7-drops-20261207-v1"
    "@23fab1d4c64766868cf93022566d7f90c61e57d4/tasks.parquet"
)
STEM_MCQA_RELEASE = (
    "hf://datasets/open-athena/nemotron-ultra-rlvr2-stem-mcqa-rima-20261213-v1"
    "@8f0dd9fff863edca06abc7110a837bab446d0936/tasks.parquet"
)
ROUND_21 = "https://github.com/marin-community/marin/pull/13234#issuecomment-7746547974"
ROUND_24 = "https://github.com/marin-community/marin/pull/13509#issuecomment-7750581136"


@dataclass(frozen=True)
class ReviewedDrop:
    task_id: str
    source_row: str
    reason: str
    evidence: str


REVIEW_2026_12_16 = ("never-solved answers review, 2026-12-16: tasks no Big Mochi training attempt solved",)
STEM_TASK_PREFIX = "nemotron_ultra_rlvr2_ultra_sft_step3200_stem_mcqa_cot_rima_new-"

REVIEWED_2026_12_16_DROPS = (
    ReviewedDrop(
        "polaris-53k-cfa5c1a23769accb0c991b764f97a3f434911a781c038dd52e7e87028aa0bb01",
        "polaris-data-53K.jsonl:2661",
        "no single answer as stated: The prompt refers to a chart with missing team names",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-5d64a7f646520ee692cf32b7dd586a4d367c919c0a5e45b5617752d68d22c4d9",
        "polaris-data-53K.jsonl:26996",
        "wrong reference: Reference 24 is the *total shortening* $2r\\sum\\cot=24$ (or 36 minus...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-4f2312fd17d1f438253f8408388f4e9082710acd57b8192f135968b4d72c058c",
        "polaris-data-53K.jsonl:47973",
        "no single answer as stated: 'The grey parts' of four circles around a square are undefined...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-13b3b62b5d15f5a184a031d4b51193b436b1832cc598c566f8e3803a91c9baab",
        "polaris-data-53K.jsonl:3032",
        "wrong reference: The share is 500/7 % = 71.428...%",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-9c5ff3976bc6cc2c2fe01f5b3505d9c86b5cc1efeab49230dda947317dff0174",
        "polaris-data-53K.jsonl:35545",
        "no single answer as stated: Asks for the number of colourings of a cube and of an octahedron",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-16cd9aad82bfff1060da40e6745b220d07a1907996364636b63fea500288bf93",
        "polaris-data-53K.jsonl:46004",
        "no single answer as stated: Asks to prove termination and describe every final configuration",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-0d09a612771a7f7b7755dd47f1cb6afe96f9c338776b733eef697c6bd68e3ecb",
        "polaris-data-53K.jsonl:32107",
        "wrong reference: With r/R = 1/sqrt3 the in/circumscribed-volumes ratio is 2-sqrt3 = 0.2679...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-3cffe1205e94a5d1d4b664112b6565af9ac2827664a3e699dce45f9ba75a91db",
        "polaris-data-53K.jsonl:49245",
        "no single answer as stated: The third man's visiting period is never given",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-56f64ffe810eb8751ebf673fd66f3f174efaa9e947b87bafb3f6cead84fd9228",
        "polaris-data-53K.jsonl:29519",
        "no single answer as stated: The answers are n=1 and n=27",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-3e17f4185f6063d3a41cb174efe02017fdf6e4a47520a98548d515f6a3a0be9d",
        "polaris-data-53K.jsonl:1504",
        "no single answer as stated: Two blanks (the sequence and the common difference)",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-836b79213418e9436f31a3470bb1755573cbb312fa3cfd59b3772ad25dce1ccf",
        "polaris-data-53K.jsonl:4422",
        "wrong reference: The idempotent-map count sum I_n/n! = exp(x e^x) evaluated at x=1 is e^e-1 =...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-450e7108bacf2918c55d9b9f9eb88d6b251566a437070662d4a5ece30e248cde",
        "polaris-data-53K.jsonl:11590",
        "no single answer as stated: 8/8 attempts read 'surface area' as the total surface area and get...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-e87df9297fe0f91a9b88f2ed5c55503a205013f9b3039f15b74f583571d8d7cb",
        "polaris-data-53K.jsonl:30396",
        "no single answer as stated: Two admissible positions of F",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-13faa1bfda5bd24e7ce649f8953f409cbecf9af797823eb151bc7383bd656ed3",
        "polaris-data-53K.jsonl:23027",
        "wrong reference: The asterisks must be 8 and 6 (45486 is divisible by 2, 7 and 9)",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-8ce1c0598923132cc1112394e7a3809082df92674ee44fe41ac25a906d1a2b09",
        "polaris-data-53K.jsonl:6779",
        "no single answer as stated: Two questions (all committees, then committees avoiding 4 friends)",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-f133a225ba24b8e9df020e767d35668e3b32e06ace304227ec9ba0af91007014",
        "polaris-data-53K.jsonl:32310",
        "wrong reference: The locus is the line x=(a+b)/2 (second pass: t1t2=-a, t3t4=-b, concyclicity...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-a231337d5830c68b48e7f12965352e9c8f1d0c2f073dca073cd99cc6d73d7163",
        "polaris-data-53K.jsonl:52660",
        "no single answer as stated: Asks for a proof of an inequality",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-9e35f19032082c3240ed866493d61b8d99629dbb4994d799ea34ce0772e50368",
        "polaris-data-53K.jsonl:30518",
        "no single answer as stated: x=3 and x=-1 both satisfy a.b=0",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-bb4de26e7948c47567a5b55df7a0435bf46caec89dde93fbe2983d0156f7c1e1",
        "polaris-data-53K.jsonl:33909",
        "wrong reference: 0.5\\overline{023} = 5018/9990 = 2509/4995 (verified by exact fraction...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-64cda08aed6bf624eb603dd03aa8e5c36829a9457adf9361c0d65bce2ca4001f",
        "polaris-data-53K.jsonl:19963",
        "no single answer as stated: Prompt asks direction and magnitude of the shift",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-25e6130ecb0d64aadeaae54b6dfbf2fda1d83cee39fd3f1f698a224121f0365d",
        "polaris-data-53K.jsonl:4035",
        "wrong reference: The answer is Yes: for a_1=2016 the sequence converges (2016.9995...) and the...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-892818379b53bf0d087b7b1e466a919201dc973532ef00f4d2098741c7d93d07",
        "polaris-data-53K.jsonl:19236",
        "wrong reference: Enumerated all assignments of 4 distinct students with |A|factory=1, B,C...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-9c47d927120d42e9bef926ada8369fcb16a59b66f3349ef65fad9ed63f69d057",
        "polaris-data-53K.jsonl:52728",
        "no single answer as stated: 'Find natural numbers n'",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-abf2698d1f1ce2a7d8a8e54af72376e645f43d4bfaf59f2e4a3f0d92ae9e01b4",
        "polaris-data-53K.jsonl:23031",
        "no single answer as stated: The second pass built valid tetrahedra for RS = 12, 19 and 24 with...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-2d7cb1804229fb37317c8e072893467e8437d6066f4b3888022f9046ee8906cb",
        "polaris-data-53K.jsonl:23270",
        "no single answer as stated: The prompt refers to a grid of points ('distances between adjacent...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-1afeac6b5cebbfffc8ec8b5fea096aa231a4ddf5b17dbb7095262d754c320d77",
        "polaris-data-53K.jsonl:38785",
        "grader scores a correct answer 0: 100/11 % and the reference 9 1/11 are the same value (9.0909%)",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-1ba47f5a85873b5864ecd0541b8e7e1080b50e4122b7caf42a5f13f771ca7d43",
        "polaris-data-53K.jsonl:5414",
        "no single answer as stated: Two lines through P(-3,-4) give area 5",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-512f6b0c5e7155f66b9e7a085b14e0cd58b132933d2f07ba60a101e88855563c",
        "polaris-data-53K.jsonl:34024",
        "wrong reference: The span is 40000/3 = 13333.333 ft",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-e4f2b0e1f4651c17f692e7b2838ad04a3681cd1b198f9c3fa50fd038172443d5",
        "polaris-data-53K.jsonl:22036",
        "wrong reference: 0.7*300 = 210 women, 15% of them = 31.5",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-603b39e6ecd4cd0ff00aa54dce5405680b00b218ef027e87418b6a0f464cfb3b",
        "polaris-data-53K.jsonl:19152",
        "no single answer as stated: Whether the three numbers are constrained to primes is not stated...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-d1889e73e3c5bb03e8d1d4cf0701bc909ee2a5c44e3ab5b1035d9654b0a9a8fa",
        "polaris-data-53K.jsonl:49861",
        "wrong reference: 1 is on the board from the start and divides every other number, so merging...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-15fdeb2401366b0c11b6be2091ed5215777ce64bbd51f530d5dc81211676b0ee",
        "polaris-data-53K.jsonl:17332",
        "no single answer as stated: Asks for a weighing strategy with faulty balances",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-b41124d8ce9aafc0ed0822518be7cff2c1953d2322f749fdbe93041b7dfe5225",
        "polaris-data-53K.jsonl:46247",
        "no single answer as stated: 'Find all good natural numbers'",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-8faf3e5f114e8eefefcc99c6b14a5d86630c137282edb46a7482f9011bf2255c",
        "polaris-data-53K.jsonl:43758",
        "no single answer as stated: 99 lines give a range of n",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-8b7936f00c355238057a0ab609b30716fad616b9cd4d6cc1d7ebde1cd90f93bc",
        "polaris-data-53K.jsonl:16910",
        "no single answer as stated: Two blanks P(A_3) and P(A_10)",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-5b664ea03a488d31fbc1884c40d4c869a7f3ec7f589a8661d2a47926e00e7ae5",
        "polaris-data-53K.jsonl:732",
        "wrong reference: The probability is 4/e^2 = 0.54134",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-1c6f1d112a7a50bb6cc008f90dfbcf6087e11ceda187638970db8c6deb74c570",
        "polaris-data-53K.jsonl:26038",
        "no single answer as stated: 21 and 45 both satisfy the remainder conditions and are below 50",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-1bef100cb6c04553c9a5fdcc855108e0b6ed80d193c998cbc03536a3899fcfc2",
        "polaris-data-53K.jsonl:2170",
        "wrong reference: Top entry is sum_i C(15,i) b_i",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-762d4dad68e5fe097ce7ace0066af421542072a1dfec74aa0cd5229500f80e82",
        "polaris-data-53K.jsonl:28846",
        "no single answer as stated: Asks how to cut half a meter without tools",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-171f8ecc6fea9de227562ff9b627be5c6bb91934c8664885785c808a0b516967",
        "polaris-data-53K.jsonl:24238",
        "wrong reference: The dodecagon question has two admissible values",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-ee5cf51beb70da4b9e2e9f2fdbd85682e65f224647c7c98ef5dbfdd89b48ca30",
        "polaris-data-53K.jsonl:3101",
        "no single answer as stated: The reflection problem names points S, P, T, R and an angle x that...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-e71c901ff7b732daa8880c6a5eba6900dc8fc6a20b943b473cd4e26315f55598",
        "polaris-data-53K.jsonl:25902",
        "no single answer as stated: gcd(4b^3+2b^2+5b+171, b) = gcd(171, b), which is 19, 57 or 171...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-aa8f6a1b03ba1580b0553f738a93d19e808d11d1e1c287e5b661482585bb0a24",
        "polaris-data-53K.jsonl:34786",
        "no single answer as stated: The reference is the inequality y <= v^2/2g - gx^2/2v^2",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-39b02ee5dd0f82a301986e9dee8af7ddb76d23d20cc1fe80379bdc787f652d9e",
        "polaris-data-53K.jsonl:19890",
        "no single answer as stated: Asks to demonstrate a construction of 504 points",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-52324a0649fef6f3f00edea30065594cec06b83c9be961fe880f7d8e25ab13ac",
        "polaris-data-53K.jsonl:22382",
        "wrong reference: With s=x1+x2, p=x1x2 the conditions reduce to (s-1)(p+s+1)=0: family A...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-1d65e09f858781e015f7cc3aedae037c1c469c519ecb7cf58f4543e053e09bb1",
        "polaris-data-53K.jsonl:18219",
        "no single answer as stated: Second pass: without the figure both 18sqrt2 and 16+18sqrt2 are...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-ec6c3d986163e8da0550ade214af55c605bdad11ed0609a00e57312efe4bd6e0",
        "polaris-data-53K.jsonl:46875",
        "no single answer as stated: The wins are 'displayed in a chart' with the names missing",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-6fccebbf4ae5fa2571dff69aa3c3b912945bdb045f823c1a563b5aaddfd50d2b",
        "polaris-data-53K.jsonl:7394",
        "no single answer as stated: Prove an inequality about roots",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-66f7a2dd7d5392b1cd471bfd37178b5c142da4a3dcc9d30fa2949450a6dc0eef",
        "polaris-data-53K.jsonl:7667",
        "wrong reference: The supremum is 1/6 under the stated set of functions (second pass...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-802a40273476c2297adf08740faf5d7d76eb5442a6fc1fe7fb5faa530f0afc99",
        "polaris-data-53K.jsonl:29696",
        "wrong reference: The task asks for the set of m",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-e1f776cd082328c94f3d2836f8a6c4eaacd02c159667d9ee80b4b3a37e78c61d",
        "polaris-data-53K.jsonl:49728",
        "wrong reference: For r=1 the value is 1/(2p) and for r>1 it is 1/2",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-8af17c52749dcbce422fb38bbb0415f1ba603912d102c391beb450febd66b59c",
        "polaris-data-53K.jsonl:12741",
        "no single answer as stated: Two prices asked",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-5694cbf3383bbdc7a41d74ed97d9ac37b23df4b749584feb5d0f41a2e5ad6b90",
        "polaris-data-53K.jsonl:45282",
        "no single answer as stated: The attempts box '9, 18, 19' (knights/liars/inhabitants)",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-9fe2b4c708cd4f3418be51e8ee7a0463fbc92cd80dd9dead7810d210fcedacc6",
        "polaris-data-53K.jsonl:45676",
        "wrong reference: 150 deg = 180 deg-P holds only when A, B are the *tangency points*, contradicting...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-a3fb9940f0916d36878c0d4207c3f8678e681b334a81ccfb246c778725287bd8",
        "polaris-data-53K.jsonl:8732",
        "no single answer as stated: The attempts box '7, 3816'",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-61dc1e77dfbfbd6b611293f94bf39eaaa36157b64208a93bea229a0ed9e5bbe6",
        "polaris-data-53K.jsonl:25344",
        "no single answer as stated: The reference is '(G)<2\\log|G|' and the attempts give 'g(G) < 2...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-2722c133bf8e4ca23da6255a0cf2884533471568b071b428361f557cedd8741d",
        "polaris-data-53K.jsonl:31877",
        "wrong reference: With the discount the price is $1.10 per book above 10 books: 13 books cost...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-31eda77e4b3d8f7e4fbd3d759bdf16ac53f7f19416601b6530503c5363b7178c",
        "polaris-data-53K.jsonl:48796",
        "no single answer as stated: Sum of the edges and the volume are both asked",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-49874f14b0a87769f41928094ce4025726213c18ea37595486e01846b7a6dbdf",
        "polaris-data-53K.jsonl:39801",
        "wrong reference: gcd(u_n,u_{n+3}) is 3 when 3 divides n and 1 otherwise (second pass derivation)",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-37bbf798ce0b9ae167b96fe3b295ccce1d273dc9006c79c8ea7041b42297dbe3",
        "polaris-data-53K.jsonl:48344",
        "no single answer as stated: The prompt holds p1, p2, p3",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-3cf890585dfb1ac167f8ab8df86a52aea2f92dd29bb694e136f022cbb8a2f64d",
        "polaris-data-53K.jsonl:17791",
        "no single answer as stated: All 8 attempts box the option letter D",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-9f81765a9f08d3a92d0d420110d49b661df1637122e657a592f8d4cbb5e2a929",
        "polaris-data-53K.jsonl:31178",
        "no single answer as stated: The possible remainders are 3, 5 and 17",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-897c378765204a7eb11e7593c811bf52c5bed768abea7e1ce2bb762c8b82506d",
        "polaris-data-53K.jsonl:1743",
        "wrong reference: Second pass: the restacking map i->2i mod (2n+1) has no fixed card, so the...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-0a1e08a18093dc9423d82400a6fddbec75959a5387c26947ab8599618d89a906",
        "polaris-data-53K.jsonl:9452",
        "grader scores a correct answer 0: The reference is sqrt(2) and the answer 'Minimum value...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-a0860e49f8779084299346324da4b2288c0f808dacb544fb8180683a2e95f8b2",
        "polaris-data-53K.jsonl:29947",
        "wrong reference: 38 comes from the unattainable s=26",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-3449e5da983409bb9f8b7d4e7c587378b23f0b16f97cc9a7b0b93876a5d4c961",
        "polaris-data-53K.jsonl:44276",
        "wrong reference: Every non-degenerate such square has area exactly 7, not 4",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-74eb493e6220ba79f89b2e93360667d46388f07701a20eff8db77273fdc62eda",
        "polaris-data-53K.jsonl:31176",
        "no single answer as stated: Both k=3+-2sqrt6 work",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-f3108ba19549860135f90128eb9cd9f90c9d8b6e51b91a6c6a75ce2733c4ec2f",
        "polaris-data-53K.jsonl:14680",
        "wrong reference: Reference 12sqrt3-18 ~ 2.785 equals 3*(height of A1A2 above BC), not the perimeter",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-cd1be9a7e11462f487daa567751de3c09b52757ff934a40d2b2f84d27ead5db6",
        "polaris-data-53K.jsonl:4454",
        "wrong reference: The recurrence gives a_n = 1/n! for n>=2, so the sum is 1/2 + 4 +...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-bbe32ee9a97c49a62aa051306d893b445aaf08ce3229862eda8952485206946e",
        "polaris-data-53K.jsonl:20378",
        "wrong reference: Sum is exactly 135 deg, not 180 deg",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-0de36e8fba5e978e601ca12943a23e37f7f347f68d78ac4f3a52896e175ff30e",
        "polaris-data-53K.jsonl:7662",
        "grader scores a correct answer 0: The reference is 1 and '1 at x=y=z=1' scores 0 because the...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-6d39feb52b7ec3d71002d60733ee4df78efee4e0660501e3c7e69b93a3d0575c",
        "polaris-data-53K.jsonl:32141",
        "wrong reference: Enumerated all 90 ababab: 13 of them factor into six distinct primes (e.g",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-7188273259c39c987434c2897844eb99abf75dc849a7b2e476ca741b2ef946a9",
        "polaris-data-53K.jsonl:20162",
        "no single answer as stated: Asks for a construction/proof that a wire of 1.6l suffices",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-a1287bfa47a55f4848c4c08a937cbdd0b3674cd383d9db8959a672a85b3817a6",
        "polaris-data-53K.jsonl:43679",
        "no single answer as stated: Asks for a proof",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-c5cfe90d41d6477aef77bc6cfc14c6526a12c5270c7dc9bb699c1f09a118798e",
        "polaris-data-53K.jsonl:12521",
        "wrong reference: Distinct products of subsets of size >=2 of {1,2,3,5,7,11} number 31...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-bd64a9ce8060c27a903757ad83a4f0a334f180f4f49bec453922a5800ca88b87",
        "polaris-data-53K.jsonl:6512",
        "no single answer as stated: Asks for a placement construction",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-314d38456371330db4eaa89f57f39109442bea391488b97d31c7113aa03d37c6",
        "polaris-data-53K.jsonl:18855",
        "no single answer as stated: Two alloy masses asked",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-4b3b6c5cbb18bfab3e6d5eee495d509f34bff980eb0402d67792fe0ce4bcf57b",
        "polaris-data-53K.jsonl:36833",
        "grader scores a correct answer 0: The reference is 1.3 and 4/8 attempts box '1.3%', which the...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-3c830d22e0c970f58206fd834194b6fddd8bd1872dc4e2f5ee64c401bc3d3d5c",
        "polaris-data-53K.jsonl:5563",
        "no single answer as stated: tan L and sin L are both asked",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-69c585aff1f1d21f54b707f2a470cbf636e014c5073df12864cbd982847a00cc",
        "polaris-data-53K.jsonl:52948",
        "no single answer as stated: 'Find the sides'",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-faa0e241673cd93083ba27e000952b37e6cfe47c9fb2f4c323a9ff281b014e7e",
        "polaris-data-53K.jsonl:9536",
        "wrong reference: 79 is forced",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-fef9c9273a6ea412d28442f10d80250111ee9f5c292d5c26a06af3693292e2ca",
        "polaris-data-53K.jsonl:33334",
        "wrong reference: Dynamic program over all bracketings of 1-2-2^2-...-2^10 gives 512 distinct...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-949d411cc662a694644055c09ba64593b036d296c56b741260d9e87ea4eb8bf4",
        "polaris-data-53K.jsonl:22426",
        "no single answer as stated: Number of bears and days",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-709ab276698b1427260d69c42562e7322e1eec9c34f577f2f75a25f5cf2f1d5f",
        "polaris-data-53K.jsonl:34003",
        "no single answer as stated: Reference is '+n-2' (the leading m was dropped)",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-f21fab1d0aeea6b42b46fb0ac7cd87fdf1954ec69f3cdd04c80df366c8face9a",
        "polaris-data-53K.jsonl:12243",
        "no single answer as stated: Asks for a proof of an upper bound",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-eabbf95e99ad5de2db6584f02c963b1a61a151bfd36af25ada7d7d46327246a8",
        "polaris-data-53K.jsonl:27357",
        "no single answer as stated: The x-intercept is -3/2",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-d638bb94bf4af4e1761e263a98ad10580381dd7ac1e240fd53bb99fc259be599",
        "polaris-data-53K.jsonl:32925",
        "no single answer as stated: The left side has z^3, which is unbounded below as z->-infinity, so...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-95853acc38ceeed7a465e64241f26eb1bc65780fe8a3ba9d7cac0645d454a903",
        "polaris-data-53K.jsonl:37981",
        "wrong reference: (n+1)/2 fails from n=4: (2,4)3, (3,3)3, (1,3)2",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-c04719d2a5463b4e1c2b20bc2870cf4b7ce0c9c8863dcc830d8547c9a5927737",
        "polaris-data-53K.jsonl:9219",
        "no single answer as stated: Asks to show at least one inequality fails",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-281ce2be854a31a82e183533aa1332899db3ae99af3a7e4bd8a7632f5c248911",
        "polaris-data-53K.jsonl:25158",
        "no single answer as stated: Prompt asks for the minimum and maximum of S",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-13acc7dbdff8b3f6e1d742f6d3619eac5726f3f571ecf68e6bfb6fb0e7fa99da",
        "polaris-data-53K.jsonl:50256",
        "wrong reference: Recomputed x_{n+1}=sum x_i^2 mod 2006: the least x1 with 2006|x_2006 is 472",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-3284ceaa8b3593b63716faf22c8fa551f76aea54881620b57126b1e0baa3f17c",
        "polaris-data-53K.jsonl:11280",
        'wrong reference: n=6: LCM(6,7,8)=168 < LCM(7,8,9)=504, so "n>=5" is false',
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-70c60010dc6c8f192fee6de2ed4ea856d2209b1746292a026e0bb76e8967c1d0",
        "polaris-data-53K.jsonl:20142",
        "wrong reference: reference 28*37=1036 has **zero** ways (needs b=0 or a=0)",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-ab7565aabbd68b3d692179628992f81e69b91d8fbaf04cae6a10f96f24587475",
        "polaris-data-53K.jsonl:16298",
        "grader scores a correct answer 0: The answer is a percentage",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-4a2aa435866c82c5ce8e71cfee67f6d770986d4dcf88388e3dd387e689462d7b",
        "polaris-data-53K.jsonl:33886",
        "wrong reference: 100 = (500)/2 counts k=1, i.e",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-15a1610e1ce2a50a881428fa5a119980d94b234fcb264b05e4adfe636323a791",
        "polaris-data-53K.jsonl:31672",
        "wrong reference: 4 is not minimal",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-fcdad6af7fa3efbac682819b2b19c113cf341a1e6ef44311f1e6dad954f7d98a",
        "polaris-data-53K.jsonl:32431",
        "no single answer as stated: sums/products are unconstrained, so no unique answer",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-24234c6b3186f1a7721537ff21663b23ed3fc5f8a706149e92e0326d276c163f",
        "polaris-data-53K.jsonl:30804",
        "no single answer as stated: Two production counts asked",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-222ae2c7900e73aec13bc559f294c0dc30be4b09e340b977e29407e10fa1579c",
        "polaris-data-53K.jsonl:50105",
        "wrong reference: 14! = 87178291200, so the number 7 less is 87178291193",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-b414dc034a3c4c63636124cdd7d2f6f562afe34bc86f1bb4c814d928b8054bd2",
        "polaris-data-53K.jsonl:1794",
        "wrong reference: Adding x to each of the five listed numbers means 4x on the left and 1x on the...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-7d2a79f8f3d661463a6e89dc39656613202aa7fb34bd7c5d7f90289f4a59c973",
        "polaris-data-53K.jsonl:27229",
        "wrong reference: reference 10 is simply a wrong count",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-bcd77dbbf1c8aa5d69ef2a6941db4e31d7118941ac4711cba4af3054d0e88327",
        "polaris-data-53K.jsonl:16046",
        "wrong reference: the question is yes/no (answer: yes, uniquely up to order)",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-b1e0cb7998cc102b7de584c6a239962d32643452370443a5676b64d4da555d94",
        "polaris-data-53K.jsonl:20180",
        "wrong reference: tan x - x is strictly increasing on (0,pi/2), so tan x = x + k*pi - pi/4 has...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-312f116b76999ab6c204a5da1373f51c5c95d88f5a5c85738f9ea85b1b76e4a1",
        "polaris-data-53K.jsonl:21443",
        "grader scores a correct answer 0: The reference is 4.9 and the attempts box '4.9%', which the...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-cf79ecdd54d5eb0e8e3ca20f5e3a8c33e3c336a9d8abd534502b28317854e316",
        "polaris-data-53K.jsonl:47921",
        "no single answer as stated: prompt admits two distinct answers, reference pins only one",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-17d3ea64c13646117447015d7a3ec230cf84d6787dc2474909fd87a495b9c620",
        "polaris-data-53K.jsonl:23976",
        "no single answer as stated: The days of A, B and C are asked",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-6c623042406cde31daa1d0fc8dca10c931fc3c0001a3abae45524779267ed4ef",
        "polaris-data-53K.jsonl:31509",
        "no single answer as stated: Both 16+4sqrt2 and 16-4sqrt2 occur",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-77d2d6069ca868c16ff54a1d2dca6c581610c50e898400954569d1163efe4b8d",
        "polaris-data-53K.jsonl:36859",
        "grader scores a correct answer 0: The reference is the interval (56, 120) and 7/8 attempts box...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-219e2c85a37f69eccd43081837f64e076135c75a360bdf2dfbe95f14b3bb4ffa",
        "polaris-data-53K.jsonl:15082",
        "wrong reference: sum k/(x-k) - x^2 is negative on (0,1), has one root in each of the 149 pole...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-81065f677d8eaf7925006131ce4c34a3ac3f798828503d2031725cad0dca0b66",
        "polaris-data-53K.jsonl:32437",
        "wrong reference: 100 is the fly's **total** distance, not its AB distance - different question",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-a15a8b535a27fa87282000f4ce7d462abf2a5c0ff6c7da3fea98f0ff4af108df",
        "polaris-data-53K.jsonl:39080",
        "grader scores a correct answer 0: The reference is 5 and 6/8 attempts box '5%', which the...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-af5cd7473e195b23275a3b7c1118304275ef719919d3138ff3127e92959da30f",
        "polaris-data-53K.jsonl:19944",
        "no single answer as stated: The question asks for the solution (x,y,z) with z largest",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-f13aede4198d826c67ae0085af4e03c44c2debfed7e900e58c05d77da62ceee9",
        "polaris-data-53K.jsonl:23659",
        "no single answer as stated: 'Find all triples' gives (2,3,5) and its permutations",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-076c6c84bb33739b618d96a864dc33ab7b344e3e1464b29120a145e9df425467",
        "polaris-data-53K.jsonl:17450",
        "wrong reference: constant is right but the length factor a is dropped - the reference is...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-d47f00b2f838b63f489246b0f9871935d2defa9688591ed20eaedcec234badb6",
        "polaris-data-53K.jsonl:33543",
        "wrong reference: 2027  0",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-5d715565b0fe1dfe126267b8b0b8dcf8c48bd7a4dbf60ce97e5798ca5281c44a",
        "polaris-data-53K.jsonl:22718",
        "wrong reference: 445 (455-10) forgets that all point-pairs on the line with the same outside...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-cbd96be2fe4d911478450e79541e75aa4c5ea923ff6011485a9e9c9b680a4d29",
        "polaris-data-53K.jsonl:34963",
        'no single answer as stated: 118 is the real 1993 AIME answer, but only for "count n+1 points"',
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-8a61632a140f4c7f5363533f806828c37f8a7f18802a308bf4134c3492ae4287",
        "polaris-data-53K.jsonl:12860",
        "grader scores a correct answer 0: The reference is 3 and 'C = 3, equality holds iff ...' scores...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-ee95198e7b6087651b883b3f549f80e1131f56da221e3e8b63a58aa2e3db03d7",
        "polaris-data-53K.jsonl:52131",
        "no single answer as stated: The question asks the time for each door",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-1b235d9adad12479db7f0cb3489bd67d0a2368cf8c7f93194b3c4a00de4afbd0",
        "polaris-data-53K.jsonl:21142",
        "no single answer as stated: Two values asked (x^3+y^3 and x^2+y^2)",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-9651eaa49ca86fb5862abdb034b6b14baccb8537c5ce97fbeb5594aa7df10d0e",
        "polaris-data-53K.jsonl:30469",
        "wrong reference: 8sqrt3 needs A and D on opposite sides of BC, which gives a self-intersecting...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-790e3da2bd7e0ed3f60c137f742204fffbfe63f9195e0484c806633f0173e282",
        "polaris-data-53K.jsonl:32753",
        "wrong reference: constant right, factor a missing again",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-c0d1b8d5bbd6f8a9a04eb134d702569ec98ff7d50fb7ba83dd657ce5295dc96a",
        "polaris-data-53K.jsonl:51505",
        "wrong reference: The number of fillings is piecewise in n (the attempts give 1 for even n and...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-ae4fb16ab922f244772f7e97f59210d8e85e4afa53e3333819571eaefe38fd66",
        "polaris-data-53K.jsonl:12060",
        "grader scores a correct answer 0: The reference 'k eq 1' scores 1 but ' ext{all integers } k eq...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-730b73c22e3df4431b9d12d908bd4a189db06be03e9281caf4b5b413a2ed3fbe",
        "polaris-data-53K.jsonl:29079",
        "no single answer as stated: 'Provide all possible numbers': 4 and 8 work",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-698b17eaf901579c4e2e0160a089cf19616b7f60323b62c46d668e64d2cc64f5",
        "polaris-data-53K.jsonl:5263",
        "no single answer as stated: a 5-seat table has no diametrically opposite seat",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-20b9fbbc79001e1753d45320fe76ac50e2c1ff7571f084539f98eb7d9c0aa229",
        "polaris-data-53K.jsonl:19952",
        "wrong reference: reference is a constant",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-dfd9f2535865c5c7438529e0b2d8e94125653d7dd029bc64902f9ef0e638ce07",
        "polaris-data-53K.jsonl:3408",
        "wrong reference: any X>0 fails",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-bab460dc11852afb3af16b3767a0a358862b0734ec8ff6672d3a2ed934e8b737",
        "polaris-data-53K.jsonl:4673",
        "no single answer as stated: 'Determine all possible integer values' gives 4 and 7",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-eb905a8bb45d811693ee52da1df9697e0cafd7676bae558d77b54959925840d1",
        "polaris-data-53K.jsonl:9570",
        "no single answer as stated: 'How many people from each class' asks for two counts",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-79638d2e92cc6cecf8fbf43ba44ebc4d786e66a2f79dae02843050a00e2c8b54",
        "polaris-data-53K.jsonl:9997",
        "no single answer as stated: The prompt lists options (A)-(E) and the reference is the value...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-4e68654acaae7e189e309ee971d6ca095df473c0abfe35a78d9bc60c090ea897",
        "polaris-data-53K.jsonl:21971",
        "wrong reference: 70 (0 omitted) + 9*35 (0 on the decreasing side, leading digit can never be 0)...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-24bdd3df1dfaab65b456bbd0b7013cdbbd12d6e542b9935f6dfc159d4dc3e5f6",
        "polaris-data-53K.jsonl:24229",
        "no single answer as stated: 'Determine the possible values of m' gives both -2 and -1",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-1c747fab9e5ba2072d07c9909120b0778e0724d15238e9adf4d5323c10058ce7",
        "polaris-data-53K.jsonl:18500",
        "no single answer as stated: 4 = a^2-3a gives a=-1 or a=4 and 4 = a gives a=4, so a is -1 or 4",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-73b62e278b500dabfede2e5cdb3881540cb5404c0a4ac1a36dae59af0a3ded79",
        "polaris-data-53K.jsonl:17062",
        "wrong reference: the 24th 3 is in 130 and the 25th in 131 (23 by 129)",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-f96d62bab8f1fd72e624fe4da58e3edb0119e4ac9d2233693b197fbbb481e4d6",
        "polaris-data-53K.jsonl:17279",
        "wrong reference: 'Find all triples' has the single answer (1,1,1)",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-f5b03f9f71da2cba71f14ecbc26e6c0f11f43598f49312fc1ae0775557fca186",
        "polaris-data-53K.jsonl:8906",
        "wrong reference: onto assignments with A,B non-drivers: 126",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-a330e42384494f43c784c08ac16f1254d3dbff4f27cfd672e137bd863c2319ce",
        "polaris-data-53K.jsonl:13316",
        "grader scores a correct answer 0: The reference is 6 and 'Total cost: 6 rubles",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-f1097ad8917b7abcc429f6f50e45f7c8dec11a65a348df112ea6a72df648a53b",
        "polaris-data-53K.jsonl:1168",
        "wrong reference: Non-filler share is 110/150 = 73 1/3 %, exactly",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        "polaris-53k-adb5e040c400c5f0ffb51a50c0226b26f9dc722f28731c3d01263f8944d7cb62",
        "polaris-data-53K.jsonl:28306",
        "wrong reference: <= 10 with p+q even  121",
        REVIEW_2026_12_16,
    ),
)

STEM_MCQA_DROPS = (
    ReviewedDrop(
        STEM_TASK_PREFIX + "f28f6823143440afabd601c6392a877842bb44311fca9a2834c6d81f15eea900",
        "rlvr2.jsonl:50782",
        "wrong answer: Standard reduction potentials order the oxidising power F2 > Cl2 (1.36 V) > O2...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        STEM_TASK_PREFIX + "8500591ab2423411ea06ceb6c474a3ffef5be6b67d5bd686362375f2e87f3f84",
        "rlvr2.jsonl:96895",
        "wrong answer: Dissociation needs k>D/eps, so P=1-sum_{k<=floor(D/eps)} (option A) which equals...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        STEM_TASK_PREFIX + "49a17691919bf6c20744d4872ce79cb903755664282d6f270b4df176ff1ea40b",
        "rlvr2.jsonl:86261",
        "no single answer as stated: Options C ('can be anyons') and F ('can exhibit fractional...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        STEM_TASK_PREFIX + "b94ed0244f13995911fdf15b96b117794127e5e48d0debe2bf4dfbb4e3c2fc7c",
        "rlvr2.jsonl:97518",
        "no single answer as stated: The question asks what could explain a failed QTL replication",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        STEM_TASK_PREFIX + "0149ac431c0f23584722c79fd6c664be9818efb092e02d56113fdfe4add475bf",
        "rlvr2.jsonl:50664",
        "wrong answer: A gravity assist is treated as a three-body problem (Sun, planet, spacecraft)...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        STEM_TASK_PREFIX + "5410cf6489ab8b5679ca30e84b59c2bff04ecda43086882db5112745def71d65",
        "rlvr2.jsonl:18907",
        "no single answer as stated: Cell specificity for steroid hormones is set by the...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        STEM_TASK_PREFIX + "db91f10b917d1a39477e74c5e38df97a325677818b726363d285ea6ee1575928",
        "rlvr2.jsonl:81488",
        "no single answer as stated: For a geodesic both B (determined by initial position and velocity)...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        STEM_TASK_PREFIX + "c30ba5139ac581a295ce5cbd040052f3e595ea47123e8f15a0552ed33c70c676",
        "rlvr2.jsonl:52373",
        "no single answer as stated: Whether the Schwarzschild metric 'applies' to Earth depends on...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        STEM_TASK_PREFIX + "ba775424f9bd4d683ad23054721960fe60749fb4ea24d0add50195aff346012d",
        "rlvr2.jsonl:26491",
        "no single answer as stated: The stem asks for 'the difference' between a term of the flux law...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        STEM_TASK_PREFIX + "b83cd170c440c37ffb63962296e434d46ff044710e91a1bf3a9287b61f04c750",
        "rlvr2.jsonl:56478",
        "wrong answer: Asteroid impacts that reorient the Earth do not remove the oceans, so life in the...",
        REVIEW_2026_12_16,
    ),
    ReviewedDrop(
        STEM_TASK_PREFIX + "93bb936625fecde0e5c1834ff62676962a7b15646d6175e2b7c9cea01087e0af",
        "rlvr2.jsonl:2272",
        "no single answer as stated: 'The field is conservative' (option A, 8/8 attempts) and 'the curl...",
        REVIEW_2026_12_16,
    ),
)

POLARIS_DROPS = (
    ReviewedDrop(
        "polaris-53k-e24acbc51bb1152f1c012e3977953ef4350a50eb5de5cca5c9774037915455b9",
        "polaris-data-53K.jsonl:6772",
        "wrong reference: the smallest n is 100000, the reference is 3200000",
        ROUND_21,
    ),
    ReviewedDrop(
        "polaris-53k-b3bbe85b718033557b376a9dae347433cb4edc5bfdbd42cd50442f032491aa82",
        "polaris-data-53K.jsonl:32070",
        "wrong reference: parity rules out 44, the answer is 43",
        ROUND_21,
    ),
    ReviewedDrop(
        "polaris-53k-3a48a99e8ae9b15558b8386c6049cd5c1229201ade6a285f6546dfee8aa7b1c2",
        "polaris-data-53K.jsonl:3414",
        "wrong reference: 24 answers the 'at most half' variant, the text says 'at least half' (33)",
        ROUND_21,
    ),
    ReviewedDrop(
        "polaris-53k-35ebc1c8040f20b2cc4a10d4a7a05e016852f4eb68f85655c3723509af00047e",
        "polaris-data-53K.jsonl:8033",
        "underdetermined: the text does not fix the area ratio",
        ROUND_21,
    ),
    ReviewedDrop(
        "polaris-53k-0e3915fcd9c7a6fa6f6769113f99c66400798b731e4af5aa6d7274fc18896278",
        "polaris-data-53K.jsonl:24978",
        "no answer as stated: with x > 2 the function is unbounded (intended x < 2)",
        ROUND_21,
    ),
    ReviewedDrop(
        "polaris-53k-51da4d0fc2456b844552a07259e9ba0c6dd39ccbf6bf95b5c9529b8cb2eabce9",
        "polaris-data-53K.jsonl:29621",
        "wrong reference: the fifth-largest divisor is N/8 = 251,750,000, the reference is N/16",
        ROUND_24,
    ),
    ReviewedDrop(
        "polaris-53k-92180bd078f2bd950881db10664b1137cb5cdef1c6570fae382cd2c3a78e1225",
        "polaris-data-53K.jsonl:47920",
        "wrong reference: the task asks for an example, the reference 2 is the problem number",
        ROUND_24,
    ),
    ReviewedDrop(
        "polaris-53k-ad465f621f7e7181eefb19fba10fc5cb8b176b6bcfc4c54597e2b56fa3822174",
        "polaris-data-53K.jsonl:38918",
        "leftover instruction: the text ends by asking for an English translation",
        ROUND_24,
    ),
    ReviewedDrop(
        "polaris-53k-0bb6213b0855de71d601d7b4e06d0346df641c92ef5d07466cdb3d6d0b274154",
        "polaris-data-53K.jsonl:12476",
        "contradiction: the reference needs 5a + 2b = 0, so the equation is not quadratic",
        ROUND_24,
    ),
    *REVIEWED_2026_12_16_DROPS,
)


@dataclass(frozen=True)
class DropSource:
    """One Big Mochi drop list: where its versions live, the release it drops from, its reviewed drops."""

    drops_root: str
    release: str
    drops: tuple[ReviewedDrop, ...]


SOURCES = {
    "polaris": DropSource(DROPS_ROOT, POLARIS_RELEASE, POLARIS_DROPS),
    "stem-mcqa": DropSource(STEM_MCQA_DROPS_ROOT, STEM_MCQA_RELEASE, STEM_MCQA_DROPS),
}


def _task_id(task_spec: str) -> str:
    return json.loads(task_spec)["id"]


def drop_table(
    base: pa.Table, release: pa.Table, drops: tuple[ReviewedDrop, ...] = POLARIS_DROPS
) -> tuple[pa.Table, list[ReviewedDrop]]:
    """Return the base table plus the release spec of each drop it lacks, and those drops."""
    base_ids = {_task_id(spec) for spec in base.column("task_spec").to_pylist()}
    specs = dict(zip(release.column("id").to_pylist(), release.column("task_spec").to_pylist(), strict=True))
    added = [drop for drop in drops if drop.task_id not in base_ids]
    for drop in added:
        row = json.loads(specs[drop.task_id])["source"]["row"]
        if row != drop.source_row:
            raise ValueError(f"{drop.task_id} is release row {row}, not {drop.source_row}")
    new_rows = pa.table({"task_spec": pa.array([specs[drop.task_id] for drop in added], pa.string())})
    return pa.concat_tables([base, new_rows.cast(base.schema)]), added


def _git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", default="polaris", choices=sorted(SOURCES))
    parser.add_argument("--base-version", required=True)
    parser.add_argument("--new-version", required=True)
    parser.add_argument("--commit", help="repository commit to record; defaults to `git rev-parse HEAD`")
    parser.add_argument("--write", action="store_true", help="write the new version; without it, only report")
    args = parser.parse_args()

    drop_source = SOURCES[args.source]
    root = StoragePath(drop_source.drops_root)
    base_path = root / args.base_version / "drops.parquet"
    new_dir = root / args.new_version
    if new_dir.exists():
        raise FileExistsError(f"{new_dir} already exists")
    base = pq.read_table(io.BytesIO(base_path.read_bytes()))
    release = pq.read_table(io.BytesIO(StoragePath(drop_source.release).read_bytes()), columns=["id", "task_spec"])
    table, added = drop_table(base, release, drop_source.drops)
    already = sorted({drop.task_id for drop in drop_source.drops} - {drop.task_id for drop in added})
    print(f"base {base.num_rows} rows, adding {len(added)}, already dropped {len(already)}: {already}")
    print(f"new version {new_dir}: {table.num_rows} rows")
    if not args.write:
        return

    manifest = {
        "base": str(base_path),
        "base_rows": base.num_rows,
        "rows": table.num_rows,
        "builder": "experiments/post_training/task_curation/scripts/big_mochi_polaris_drops.py",
        "commit": args.commit or _git_commit(),
        "already_dropped": already,
        "added": [
            {"task_id": d.task_id, "source_row": d.source_row, "reason": d.reason, "evidence": d.evidence} for d in added
        ],
    }
    buffer = io.BytesIO()
    pq.write_table(table, buffer)
    (new_dir / "drops.parquet").write_bytes(buffer.getvalue())
    (new_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {new_dir}")


if __name__ == "__main__":
    main()
