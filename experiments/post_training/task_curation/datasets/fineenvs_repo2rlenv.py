# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""FineEnvs Repo2RLEnv releases of Harbor task directories generated from real repositories.

Each release pins one Hugging Face repository whose ``tasks/`` directory holds a complete
Harbor package per task: its instruction, environment build context, solution and verifier.
``HarborRepoSource`` stages each directory as a reproducible package archive, and
``convert_package_with_shared_bases`` lowers the package's Dockerfile onto a digest-pinned
shared base plus a per-task setup overlay. Repo2RLEnv writes every environment as a rebuilt
``python:*`` base image with per-task ``RUN`` steps, so the cohort's many Dockerfiles
collapse onto the few base images they build from.

Three releases publish ``license: apache-2.0``. ``repo2rlenv-dataarc`` and
``repo2rlenv-endless-terminals`` publish ``license: other`` over a mixed-source
``LICENSES.md`` that keeps every upstream source's terms; their receipts quote that
document, so Atlas's ``license_check`` decides whether the release is admissible. The P1
releases verify every upstream repository's license at its per-task pin and record the
repaired per-item evidence plus the 2026-12-29 mixed-source decision. Separate verifier
Dockerfiles route through the same pinned-base overlay lowering as the learner package;
pr-runtime's Compose egress guard keeps its host pins as environment setup, programgen's
Compose hardening drops the two flags the importer cannot represent, and any unresolvable
image reference rejects only its own row.
"""

import base64
import io
import tarfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import tomlkit
import yaml
from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import (
    LICENSE_REGISTRY_ISSUE,
    LICENSE_RESOLVER_VERSION,
    TASK_LICENSE_FILE_KIND,
    LicenseDecision,
    LicenseDecisionKind,
    LicenseEvidence,
    LicenseReceipt,
)
from finestore.rl.status_taxonomy import DataRestriction
from shellbox.image import InlineFile, TaskResource
from shellbox.machine import NetworkPolicy
from taskcompendium.importers.harbor.config import UnsupportedHarborFeature
from taskcompendium.importers.harbor.package import JobSettings
from taskcompendium.importers.harbor.sources import pinner
from taskcompendium.models import EnvironmentRequirements, GraderMachine, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.calibforge_fixtures import write_tar_gz
from experiments.post_training.task_curation.datasets import harbor_cohorts
from experiments.post_training.task_curation.datasets.fineenvs_harbor import prepare_repo2rlenv_package
from experiments.post_training.task_curation.datasets.harbor_cohorts import (
    FIXTURE_MTIME,
    NORMALIZED_CPUS,
    NORMALIZED_MEMORY_MB,
    NORMALIZED_STORAGE_MB,
    REGISTRY_HOSTS,
    OverlayFallback,
    SetupCommandPlacement,
    _lower_directory_package,
    convert_package_with_shared_bases,
)
from experiments.post_training.task_curation.environment_fidelity import (
    SETUP_NETWORK_RE,
    SETUP_ROOT,
    EnvironmentLoweringError,
    FixtureFile,
    PackageOverlay,
    compile_package_environment,
)
from experiments.post_training.task_curation.harbor_packages import extract_package, package_rows
from experiments.post_training.task_curation.pipeline import CurationRecipe, HarborRepoSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

VERSION = "2027.01.02.1"
RESOLVED_AT = "2026-12-26T11:00:00+00:00"
P1_RESOLVED_AT = "2027-01-02T12:00:00+00:00"
TASKS_ROOT = "tasks"
"""The repository directory that holds one Harbor package per task."""
VERIFIER_OVERLAY_ARCHIVE = "harbor-verifier-fixtures.tar.gz"
VERIFIER_OVERLAY_SCRIPT = "harbor-verifier-setup.sh"
MIXED_SOURCE_WHO = "atlas-rulings: davinci-dev-mixed-per-item-20261229"
MIXED_SOURCE_WHEN = "2026-12-29T00:00:00+00:00"
MIXED_SOURCE_QUOTE = (
    "This is a mixed-source research collection. Repository files and attributed source material "
    "retain their original licenses; this release does not relicense them."
)


@dataclass(frozen=True)
class ReleaseLicenseEvidence:
    """One additional pinned licence file quoted by a release's receipt."""

    url: str
    kind: str
    sha256: str
    license_ids: tuple[str, ...]
    quoted_lines: tuple[str, ...]


@dataclass(frozen=True)
class Repo2RlEnvRelease:
    """One pinned Repo2RLEnv release, its task count and its licence evidence."""

    dataset: str
    revision: str
    task_count: int
    family: str
    tags: tuple[str, ...]
    license_document: str
    license_document_sha256: str
    license_kind: str
    license_ids: tuple[str, ...]
    license_quote: str
    bundled_third_party: bool
    extra_evidence: tuple[ReleaseLicenseEvidence, ...] = ()
    license_decision_rationale: str | None = None
    unidentified_third_party_terms: bool | None = None
    model_generated_outputs: bool = False
    notes: str = ""
    prepare_kind: str = "plain"
    separate_verifier: bool = False

    @property
    def source_dataset(self) -> str:
        """The upstream dataset name without its owner, which is the origin's contribution to the source ID."""
        return self.dataset.removeprefix("FineEnvs/")


PROGRAMGEN_TASK_LICENSES = (
    (
        "tasks/pallets-eco__flask-sqlalchemy.80ac6ef/environment/repo/LICENSE.txt",
        "489a8e1108509ed98a37bb983e11e0f7e1d31f0bd8f99a79c8448e7ff37d07ea",
        "bsd-3-clause",
        "Redistributions of source code must retain",
    ),
    (
        "tasks/pallets__jinja.5ef7011/environment/repo/LICENSE.txt",
        "3b49dcee4105eb37bac10faf1be260408fe85d252b8e9df2e0979fc1e094437b",
        "bsd-3-clause",
        "Redistributions of source code must retain",
    ),
    (
        "tasks/executablebooks__mdit-py-plugins.fde61f4/environment/repo/LICENSE",
        "4a2260d6e2cd0f5a151a1e86dbfe7d3ed552b1e2beabf9941c1ba5c49cbce484",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/python-hyper__hpack.6aa8c0b/environment/repo/LICENSE",
        "763a9342a04df62046c9dc748a5287934eb0a5331c6863b3ca0aee20e18cb4ed",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/executablebooks__mdit-py-plugins.fde61f4/environment/repo/mdit_py_plugins/deflist/LICENSE",
        "81d61236a5f25294b2dad0c866d4ad6a40b865148b28df9a71f49ba771a6c54b",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/websocket-client__websocket-client.b6cff27/environment/repo/LICENSE",
        "14214b7bbb6952ada76afea206b6c393f2563d4e7678be0232e1a1d216716679",
        "apache-2.0",
        "Apache License Version 2.0",
    ),
    (
        "tasks/ibm__jsonsubschema.de91470/environment/repo/LICENSE.txt",
        "1e523b215f82e4f96ff4d6525f2c34a38f83279ed8be568c24a7fbcc59d3bb01",
        "apache-2.0",
        "Apache License Version 2.0",
    ),
    (
        "tasks/aio-libs__multidict.c2f7384/environment/repo/LICENSE",
        "2e4be5fc6c4c72a466fcb665d726e049a6891981fe536c4f04b6366749461d23",
        "apache-2.0",
        "Apache License Version 2.0",
    ),
    (
        "tasks/getsentry__responses.7b247c3/environment/repo/LICENSE",
        "489ecb70b4447c034a10978a4b08da015c9bd9fa95ca3aeaf219d9815416a67c",
        "apache-2.0",
        "Apache License Version 2.0",
    ),
    (
        "tasks/bobbui__json-logging-python.8591029/environment/repo/LICENSE",
        "60c506307396045d6bfbee0a88c5525d892246691e6997be5965f14eea24edfb",
        "apache-2.0",
        "Apache License Version 2.0",
    ),
    (
        "tasks/aio-libs__janus.6e6a25f/environment/repo/LICENSE",
        "8b177cccb6ddec12a9fc97bd49e7e2bbcd92464625624bd8bdbfad799ae606e9",
        "apache-2.0",
        "Apache License Version 2.0",
    ),
    (
        "tasks/arrow-py__arrow.2224255/environment/repo/LICENSE",
        "b481f87296cb0abdb13fd8cbb94b14c328be880ec9e68547a61b84dacffd067a",
        "apache-2.0",
        "Apache License Version 2.0",
    ),
    (
        "tasks/bobbui__json-logging-python.8591029/environment/repo/NOTICE",
        "d20613737209c320c46838d7e835c1942674efe187d4517977500d16a2ba7128",
        "apache-2.0",
        "Apache License Version 2.0",
    ),
    (
        "tasks/spulec__freezegun.92d61b3/environment/repo/LICENSE",
        "f12ef9fd396a13e90878630b1b4fab471c6ed9cb7a48cf2abb2516281632218e",
        "apache-2.0",
        "Apache License Version 2.0",
    ),
    (
        "tasks/karlicoss__orgparse.f55a60c/environment/repo/LICENSE",
        "66d082e3789dabc42413b359790018cfc4731f96a496940863dddeb5bac1bc2e",
        "bsd-2-clause",
        "Redistributions in binary form must reproduce",
    ),
    (
        "tasks/skorokithakis__shortuuid.c1c5fc3/environment/repo/COPYING",
        "10b2b061be63a6c74a96e5a2c967425b066c5fb483b7c3880703347fcd2ee0c1",
        "bsd-3-clause",
        "Redistributions of source code must retain",
    ),
    (
        "tasks/jazzband__dj-database-url.e1cb994/environment/repo/LICENSE",
        "1269eefd08649a83f59dc38fc7bc8563c5f40b8d449234172e83a0f0d61214b8",
        "bsd-3-clause",
        "Redistributions of source code must retain",
    ),
    (
        "tasks/scrapinghub__price-parser.64e213a/environment/repo/LICENSE",
        "3b017dd7265380c41490112a1ffe70579300ce2b1deb3a37013b61ece99036c5",
        "bsd-3-clause",
        "Redistributions of source code must retain",
    ),
    (
        "tasks/lepture__mistune.f7ec702/environment/repo/LICENSE",
        "539013fd8e19f744f8bf0e27a532bbff54cd689ecef7a800f56ae5dc824be870",
        "bsd-3-clause",
        "Redistributions of source code must retain",
    ),
    (
        "tasks/pallets__itsdangerous.672971d/environment/repo/LICENSE.txt",
        "63af09891b6be8ad1a4252ed43af0f4efba7fc948e228367bed7f3c5ae0b09d7",
        "bsd-3-clause",
        "Redistributions of source code must retain",
    ),
    (
        "tasks/lundberg__respx.57d8c29/environment/repo/LICENSE.md",
        "741b7f3f139d58c88ecf43de1ffedb4914936e914a93a95dfa33d3673b5137bd",
        "bsd-3-clause",
        "Redistributions of source code must retain",
    ),
    (
        "tasks/jazzband__geojson.82055e8/environment/repo/LICENSE.rst",
        "b42d911e016ab093fc502baa42ecc01418fa5e37d594b736c76f1b91e6179486",
        "bsd-3-clause",
        "Redistributions of source code must retain",
    ),
    (
        "tasks/django__asgiref.03dcd19/environment/repo/LICENSE",
        "b846415d1b514e9c1dff14a22deb906d794bc546ca6129f950a18cd091e2a669",
        "bsd-3-clause",
        "Redistributions of source code must retain",
    ),
    (
        "tasks/pydanny__cached-property.c032196/environment/repo/LICENSE",
        "ba4756c8039b25b66e3c456cc5bf635aa528cf459b97ee1499d06684ccd89b9a",
        "bsd-3-clause",
        "Redistributions of source code must retain",
    ),
    (
        "tasks/andialbrecht__sqlparse.7d5bbe3/environment/repo/LICENSE",
        "c1938235b80d39e93138eae89edc3af67e18ecbc40d266529fa57b2dce426310",
        "bsd-3-clause",
        "Redistributions of source code must retain",
    ),
    (
        "tasks/gweis__isodate.17cb25e/environment/repo/LICENSE",
        "ce5fe4893fb6ab843de77b367bfa9db974d7b00ab9033fcca8d7760a97fe1b43",
        "bsd-3-clause",
        "Redistributions of source code must retain",
    ),
    (
        "tasks/pallets-eco__wtforms.0b12826/environment/repo/LICENSE.rst",
        "cf40d60ff34f6b2b68a53d220f8b66567b5ac8dd1119b37b62fd15e9518fe59b",
        "bsd-3-clause",
        "Redistributions of source code must retain",
    ),
    (
        "tasks/pallets-eco__flask-wtf.a69cdab/environment/repo/LICENSE.rst",
        "d5f19036451578cb36eeef04c99ebf7d7ca2e70dcf043636519bc420e15a7c62",
        "bsd-3-clause",
        "Redistributions of source code must retain",
    ),
    (
        "tasks/suor__funcy.5c7f525/environment/repo/LICENSE",
        "dcf5a6e8e22fe9756fbf60446a5ca2e694af6eab3037b6e83543e27ba16d56a3",
        "bsd-3-clause",
        "Redistributions of source code must retain",
    ),
    (
        "tasks/pyeve__cerberus.83f5dad/environment/repo/LICENSE",
        "397264bcb287f643d5c7b8c1846e7aeaf1911f8236b2f8bdef9f7e6f1cf2fff9",
        "isc",
        "Permission to use, copy, modify, and/or distribute",
    ),
    (
        "tasks/rapkin__osm2geojson.f97b6c9/environment/repo/id-area-keys/LICENSE.md",
        "63a3a4b15e0e66d5fcd456542fb25e571cd8894ea20a7e70b049e94169fd0795",
        "isc",
        "Permission to use, copy, modify, and/or distribute",
    ),
    (
        "tasks/wwkimball__yamlpath.666504c/environment/repo/LICENSE",
        "bfaa2abe4fa1ac028ce17e6efda14de1ea3060758d139c30024fa55abf211409",
        "isc",
        "Permission to use, copy, modify, and/or distribute",
    ),
    (
        "tasks/pudo__banal.31f1d3e/environment/repo/LICENSE",
        "0005250484990c45980c459e0f46252cfa5fa9b7d775a3b5876bdb026eaf47fe",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/executablebooks__mdit-py-plugins.fde61f4/environment/repo/mdit_py_plugins/texmath/LICENSE",
        "012a56cf9e23a2917336178cca417ab4c88fc64ad7086d621d6a8b956593629f",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/mansam__validator.py.22d31a0/environment/repo/LICENSE",
        "05468bf0e1132d3a3f9c17da271d7eb374829d73ca4ced8831173acd7caefda2",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/erikrose__parsimonious.eb79639/environment/repo/LICENSE",
        "09f1c8c9e941af3e584d59641ea9b87d83c0cb0fd007eb5ef391a7e2643c1a46",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/xlwings__jsondiff.6a665f1/environment/repo/LICENSE",
        "1480d72ddb3b9d2d8d5dcd46e0c3581d11fa6846fbb905947ced1b2c7a38a4c4",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/platelminto__parse-torrent-title.4e79386/environment/repo/LICENSE",
        "15057459ebe50deea083fe2d109b7045b0edae07011bc6914934096edf54125b",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/elarivie__pyreaderwriterlock.d0ebd2c/environment/repo/LICENSE.txt",
        "181333259bbbe37f2d3a817e4fdeb15d94526f8aa0b6da4e4cb9e45c671f345e",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/hephex__asyncache.35c7966/environment/repo/LICENSE",
        "1b4fa1f0f523fbb804edf00d1ec2be69984bdd3f886514c474e8dade42c54080",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/dgilland__cacheout.ab70997/environment/repo/LICENSE.rst",
        "1bba57c33cce44a00d2edf0794e14bd0c6dc1569a4e78d834c8f4103b8e9623f",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/sqlalchemy__dogpile.cache.185db4f/environment/repo/LICENSE",
        "1bd862feb07bad9ca3ce922ca242e345575daa455df585e300569fa60f5a614a",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/sciunto-org__python-bibtexparser.08e370a/environment/repo/LICENSE",
        "1f092a7986b9ac79a4fb08ef0b3a02f1cf2f0a5d9aeab93dc281e3bf7268271c",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/satellogic__orbit-predictor.82d731a/environment/repo/LICENSE",
        "2373cf75c55b7ab6ccea399763ba66e510e376ff28568bf80a6d5a21a545e8c8",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/tkem__cachetools.e1d6511/environment/repo/LICENSE",
        "28c000b52b0ee27138a68ef778227e4057046e86b65f62f1cacb99b0cc49e0d2",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/kevin1024__vcrpy.10ee52e/environment/repo/LICENSE.txt",
        "28c2e8b9ff2e878bfd933eb631657aba9dd8353c059fe9eba61740f2f0b5cb7b",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/salamek__cron-descriptor.8883990/environment/repo/LICENSE",
        "30775ed2b70aa7c234473f5ac99f0b566dffa7daa602534f3bc0e6d5e0735166",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/un33k__python-slugify.1993bc3/environment/repo/LICENSE",
        "30ba4dc69a9f4dce132dd703937c7a93b573e2524604d2d5f92c5066514c0d4f",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/ndokter__dsmr_parser.9898b36/environment/repo/LICENSE",
        "30d74a38563c0d9436c37f60f55af240a346598e8dc45aca90d25b6ac36ae67a",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/alexcasalboni__ssm-cache-python.c787e60/environment/repo/LICENSE",
        "33ad77fc68b2cfaa1b59b4292472fe99cbb11e946872fce352132d973e1829b6",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/python-hyper__h11.62c5068/environment/repo/LICENSE.txt",
        "37db5bb85926db28a427a25867f10b1232003aea1be69ccb851138adb8e6f361",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/keithasaurus__koda-validate.66cbe9e/environment/repo/LICENSE",
        "3e182096fbd05338f032ad677c3c6575d67e68bc31ba17c98c189f407ef4f8fb",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/maralla__validator.vim.abd4251/environment/repo/LICENSE",
        "3ea8c9d7a588f015915db10d8f028cec52f6a51b64eaef4715a7cc4034c48ee5",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/explodinglabs__jsonrpcclient.ebd886f/environment/repo/LICENSE",
        "490dae136ed9a354aa7d3cc35826251377f42c20a1869e556275b7d51235c78d",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/odomojuli__regextokens.1c80404/environment/repo/LICENSE",
        "4eb61da56367dee023455bef203ea7d73cf38f6ad8a57dfea838066c2a90764d",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/ramonhagenaars__jsons.9abbf3a/environment/repo/LICENSE",
        "593582d458bffe017e224b84c1a62ea346fc6860e0d3f84fa0a91866076201f7",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/rapkin__osm2geojson.f97b6c9/environment/repo/LICENSE",
        "5cd5e82edcddacdf98785ab18659748bb482389e20356ebf6a483c21743e8fc8",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/joowani__colorpedia.0d3de86/environment/repo/LICENSE",
        "5dac0a5018ddcacb15b12364ff7dcf7e7e91ecc6d4dd75339971af04b195cfb6",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/sighingnow__parsec.py.e451411/environment/repo/LICENSE",
        "658cf3b624759bda80e8728619da67c203cfa608ccad538861bd23ee9db91e62",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/executablebooks__mdit-py-plugins.fde61f4/environment/repo/mdit_py_plugins/admon/LICENSE",
        "699355a44cb248631a4cde542029b593b7e6663823b0518338e85fd65360bac3",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/sharkdp__shell-functools.530e3b6/environment/repo/LICENSE",
        "6e7b5ed96c92527606263fdfe0fca6e78b5d6f3359237dfbb335c7753d074840",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/pytlicek__sheet2dict.0c06dac/environment/repo/LICENSE",
        "6f244197f2ddca73b3dd44580af31c94026afbe7215ba34d839df9dd71495d27",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/shoobx__xmldiff.0b16e5e/environment/repo/LICENSE.txt",
        "6f2db510f6b77877eab0890031a38558e5d9af3f5717391a85de8d09a94d1d1c",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/jazzband__tablib.b5181e1/environment/repo/LICENSE",
        "769bda4ac5c6956d72ec50285203501c5a528ad325ec5f14760c15d9875e02b3",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/adriank__objectpath.8472264/environment/repo/LICENSE",
        "774eb346fc00882bd1cbf35fcae16595dc7bfaed79504989cab010715e8e83f9",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/jpadilla__pyjwt.0d231bf/environment/repo/LICENSE",
        "797a7a20231d4c433e9f1911db1731d06b5828b98f499819a034f7c0f56f5ce5",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/maxcountryman__flask-login.c8bba84/environment/repo/LICENSE",
        "7a9dfb9c5da204ed1370f3b62c13e2992a12da1da707f47e156897eeb4344e5b",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/pydantic__typing-inspection.b59baaf/environment/repo/LICENSE",
        "804b59b25f2c31bd278f9202a19ae49a3945aa2664387e2d0a128c7cacc61ec3",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/zapier__email-reply-parser.f67a872/environment/repo/LICENSE",
        "818b3e56ff3ffc3f5695819f090c67a0478748ad88088776a98aa81ede57a4fb",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/textvec__textvec.bcbe875/environment/repo/LICENSE",
        "82ab3de577a52b9ad48d3da214cbad6f51556277e982d88054f444ae50b62f25",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/lipoja__urlextract.3dec042/environment/repo/LICENSE",
        "84f7f3e251ecec71d96b6eda0fdf2a36dc5f0fa9ed36cc1bcc1eb3d45cc0371d",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/python-validators__validators.22786cc/environment/repo/LICENSE.txt",
        "9567be0573324442d69eaf0b3e1e91c3f05fb4736b3202ab83eadbb4aff2f0b5",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/executablebooks__mdit-py-plugins.fde61f4/environment/repo/mdit_py_plugins/front_matter/LICENSE",
        "9e1bc1fafae020b5c33cc9cb745c707a5addf109cd814f0dac2d41424b83554a",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/pallets-eco__blinker.c336405/environment/repo/LICENSE.txt",
        "9eb73a1f38597a4aa17025d2ae1be3839624c795e985d4f0e9769ce29faca467",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/manoss96__pregex.33861d8/environment/repo/LICENSE",
        "a019261a2ece993a54064e162c4dd65525a05590d30c243f95736eb4e2dd8ea7",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/life4__textdistance.d6a68d6/environment/repo/LICENSE",
        "a0e57f3899f173db90cde68c69b07eaea57c1ad8be4359105eeb0f805c681092",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/vlasovskikh__funcparserlib.18c0a99/environment/repo/LICENSE",
        "a2831b57b682d45648c2eae4760dc11afa1c4aa33f3b11c75f37f217d35bd098",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/pallets-eco__croniter.3dd4d14/environment/repo/LICENSE",
        "a8f952e6c6bb30b0cfcf71c304e3931160d2a9b578d6eddfa5cc18c832e17ed3",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/borntyping__python-colorlog.868b53d/environment/repo/LICENSE",
        "b1d9082bc483623fd59fc7279b457f0e40d942a76426cde257239e04dfe4125a",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/alvarofpp__validate-docbr.3fd8f1f/environment/repo/LICENSE",
        "b2edb4ee1777f60c2dc35a865aeffcd8fd2addae47636d150b1330248a8d8491",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/kyrus__python-junit-xml.4bd08a2/environment/repo/LICENSE.txt",
        "ba65fb1eda536b804aafd8e571d1dd86426e0913ff95e9554d338ce040eff7e9",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/avian2__jsonmerge.f38c6b6/environment/repo/LICENSE",
        "c32f4e27123c9eab656255edb22c3db44750fedd430672652cc79169e9c66bf8",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/executablebooks__mdit-py-plugins.fde61f4/environment/repo/mdit_py_plugins/container/LICENSE",
        "c91339910d300f163edcaddbfb3909f1cffae19a496b7fe3935a9a4073dc305a",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/gazpachoking__jsonref.6331c78/environment/repo/LICENSE",
        "c93d594f97a1bc45d04908cd47c707cd7ff078f038a011443e0049ed28da3f31",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/brean__python-pathfinding.e8d3600/environment/repo/LICENSE",
        "ccd8040251229c588c24263bb5d095a21f391c9cc8adca619f7cb246af9a4f2f",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/mesozoic__gmail-yaml-filters.8dae77f/environment/repo/LICENSE.txt",
        "ce3bc849edbc3519dc181ad156cc4e431b0360b0c4708e951e21a4bd48fc9fb6",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/maxfischer2781__asyncstdlib.e211eb3/environment/repo/LICENSE",
        "d17abc325c9fcbcdd3794f3819b04324201e63a8fd00c924b318e52eca57fc5b",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/martinblech__xmltodict.78383af/environment/repo/LICENSE",
        "d66d5eb8f83a0ba21d3dd04318b8817588e8764daabea852d1035e3f07ffda55",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/pappasam__toml-sort.2970ae9/environment/repo/LICENSE",
        "e3f790f5bd904e9131b846a4714023e0a0f30eb4ddf938cead45e9e53e9df3cb",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/termcolor__termcolor.9477ddf/environment/repo/COPYING.txt",
        "e79b6bd82962c1330caaa7c42278567b08667777673f8e2371a624d5715d4c0e",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/oittaa__uuid6-python.95045d5/environment/repo/LICENSE",
        "ebbc82137761e16fb65fb22f3b8f142317479fe1e996af7b7e9e5b919423e0ae",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/regebro__svg.path.e63fb85/environment/repo/LICENSE.txt",
        "f24c7d91c184417924f5428651bcf394f42901b145137a55e4dbf0743b9d9170",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/stchris__untangle.a5dd085/environment/repo/LICENSE",
        "fa73e2da5c3948ae944d71148a38a36fbbe956ffc5c8a8aa2b0af6b47f941439",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/matthewwithanm__python-markdownify.dc6ad25/environment/repo/LICENSE",
        "fae8b42db142dabf03b0c5c495831a5d11b9649ead0cf0bd4ab4f52294b263be",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/7sdream__torrent_parser.23b9e11/environment/repo/LICENSE",
        "fde0d9bcabe946707eb2242857b945813aab26381f94c827666df42ec43e5d51",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/rholder__retrying.1d56993/environment/repo/NOTICE",
        "2c94941164d8ba3e3029d56a1a9316142e3d21f4a49559aef0c6216d6c990ebf",
        "apache-2.0",
        "Apache License Version 2.0",
    ),
    (
        "tasks/rholder__retrying.1d56993/environment/repo/LICENSE",
        "58d1e17ffe5109a7ae296caafcadfdbe6a7d176f0bc4ab01e12a689b0499d8bd",
        "apache-2.0",
        "Apache License Version 2.0",
    ),
    (
        "tasks/jsonpickle__jsonpickle.42b78e9/environment/repo/LICENSE",
        "da4d740e7bfe1e9777baeda3cf6534f568ecb2abb27b80e7e2c2f9f2864d839d",
        "bsd-3-clause",
        "Redistributions of source code must retain",
    ),
    (
        "tasks/gpodder__podcastparser.f5486ec/environment/repo/LICENSE",
        "2d23cc34fe9f10ae8839f904333527dce1427c0723525f760425f4dd783db356",
        "isc",
        "Permission to use, copy, modify, and/or distribute",
    ),
    (
        "tasks/python-hyper__hyperframe.518c224/environment/repo/tests/http2-frame-test-case/LICENSE",
        "162c03c021055006c6b131f32097b8a95275ce72df721f3ead5c288d796420f2",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/ramazanpolat__prodict.8df2632/environment/repo/LICENSE.txt",
        "4c400abf505b01134e97014fd66b32b7546d5ee0c18d723035c8e3aa42416899",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/mewwts__addict.75284f9/environment/repo/LICENSE",
        "ca488d33c512d0b226142090af90e89ae266a901a293f89fd642dfec931e22c1",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/chrispappalardo__eparse.039e552/environment/repo/LICENSE",
        "f0406629266e26938096002b5df9a2372d54693c40f0f60831b449cb9f744c3e",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/rapkin__osm2geojson.f97b6c9/environment/repo/osm-polygon-features/LICENSE",
        "36ffd9dc085d529a7e60e1276d73ae5a030b020313e6c5408593a6ae2af39673",
        "cc0-1.0",
        "CC0 1.0 Universal",
    ),
    (
        "tasks/pallets__werkzeug.0f43c6e/environment/repo/src/werkzeug/debug/shared/ICON_LICENSE.md",
        "0e103a6358149792707e0d0d14df518f8556213b7cb54c7422f7467f4bb1f7eb",
        "cc-by-2.5",
        "License: [CC-BY-2.5]",
    ),
    (
        "tasks/rspeer__ordered-set.9dfc91c/task.toml",
        "15e850e167aed8f03dc342fbcbbe6be362c9060c01de96de81c432df1ed6862e",
        "mit",
        'source_license = "MIT"',
    ),
)
R2E_TASK_LICENSES = (
    (
        "tasks/r2e-059efc3dcecf02cadaf3/environment/source/LICENSE",
        "c301912653a8d8c99eab6212aa3aea8d164ea249d8ad53c941e0558a0a5ac1e3",
        "bsd-3-clause",
        "Redistributions of source code must retain",
    ),
    (
        "tasks/r2e-0a9b6fea41fcb4edd893/environment/source/LICENSE",
        "09f1c8c9e941af3e584d59641ea9b87d83c0cb0fd007eb5ef391a7e2643c1a46",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/r2e-0a9b6fea41fcb4edd893/environment/source/docs/license.rst",
        "f4a8d4c0f47ec36904fba4fb1f7be3fcaa045cc3fdd4766200ba755d892f0d18",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/r2e-29e9804846a9c86be609/environment/source/LICENSE",
        "dcf5a6e8e22fe9756fbf60446a5ca2e694af6eab3037b6e83543e27ba16d56a3",
        "bsd-3-clause",
        "Redistributions of source code must retain",
    ),
    (
        "tasks/r2e-167b1a0b220fcf55fc59/environment/source/LICENSE",
        "c1938235b80d39e93138eae89edc3af67e18ecbc40d266529fa57b2dce426310",
        "bsd-3-clause",
        "Redistributions of source code must retain",
    ),
    (
        "tasks/r2e-014aba0a9f876d9ce503/environment/source/LICENSE",
        "28c000b52b0ee27138a68ef778227e4057046e86b65f62f1cacb99b0cc49e0d2",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/r2e-14bf5bffeeb49acb76f6/environment/source/LICENSE.rst",
        "1bba57c33cce44a00d2edf0794e14bd0c6dc1569a4e78d834c8f4103b8e9623f",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/r2e-48e0ba2b94362ae6c2cb/environment/source/LICENSE.APACHE",
        "0d542e0c8804e39aa7f37eb00da5a762149dc682d7829451287e11b938e94594",
        "apache-2.0",
        "Apache License Version 2.0",
    ),
    (
        "tasks/r2e-48e0ba2b94362ae6c2cb/environment/source/LICENSE.BSD",
        "b70e7e9b742f1cc6f948b34c16aa39ffece94196364bc88ff0d2180f0028fac5",
        "bsd-2-clause",
        "Redistributions in binary form must reproduce",
    ),
    (
        "tasks/r2e-0a4986d3742dd06d5d1c/environment/source/LICENSE.txt",
        "63af09891b6be8ad1a4252ed43af0f4efba7fc948e228367bed7f3c5ae0b09d7",
        "bsd-3-clause",
        "Redistributions of source code must retain",
    ),
    (
        "tasks/r2e-9aa620fba26c71421fef/environment/source/LICENSE",
        "b595a2443b01b896be150623b7397b23856a8aad201d178d17c4a654b4ede23b",
        "apache-2.0",
        "Apache License Version 2.0",
    ),
)
R2E_GYM_TASK_LICENSES = (
    (
        "tasks/r2e-gym-024cf838c4a141f54112/environment/source/LICENSE",
        "c301912653a8d8c99eab6212aa3aea8d164ea249d8ad53c941e0558a0a5ac1e3",
        "bsd-3-clause",
        "Redistributions of source code must retain",
    ),
    (
        "tasks/r2e-gym-0b19371cfc9ec1a22a7a/environment/source/LICENSE",
        "09f1c8c9e941af3e584d59641ea9b87d83c0cb0fd007eb5ef391a7e2643c1a46",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/r2e-gym-0b19371cfc9ec1a22a7a/environment/source/docs/license.rst",
        "f4a8d4c0f47ec36904fba4fb1f7be3fcaa045cc3fdd4766200ba755d892f0d18",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/r2e-gym-05d19677b3e68435caab/environment/source/LICENSE.rst",
        "1bba57c33cce44a00d2edf0794e14bd0c6dc1569a4e78d834c8f4103b8e9623f",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/r2e-gym-05065586ee1df120220d/environment/source/LICENSE",
        "119d1e64928ac56cf9ee5c0b618668fb98001fcacb83b89d74419782bc279448",
        "bsd-3-clause",
        "Redistributions of source code must retain",
    ),
    (
        "tasks/r2e-gym-139ba1ca95d2f8786e80/environment/source/LICENSE",
        "c1938235b80d39e93138eae89edc3af67e18ecbc40d266529fa57b2dce426310",
        "bsd-3-clause",
        "Redistributions of source code must retain",
    ),
    (
        "tasks/r2e-gym-3313d502576d93c95e4d/environment/source/LICENSE.txt",
        "30a8352c318ce1b645acde0299697342d4380ed2637d7ca18a8ad25661e3b41b",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/r2e-gym-7f4d4ca865b835b24c0b/environment/source/LICENSE",
        "2f4d2ff05f05c5da3879f40292b7600332d775dc7ed320d43dd42f3cd7d92c9b",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/r2e-gym-5b61d9be41c67f2bc105/environment/source/LICENSE.txt",
        "053664057b295b2f0c1332291a77102f01a099d87926e449e08a117eea9660bf",
        "bsd-3-clause",
        "Redistributions of source code must retain",
    ),
    (
        "tasks/r2e-gym-9dd83e0127b63cd5715a/environment/source/LICENSE.APACHE",
        "0d542e0c8804e39aa7f37eb00da5a762149dc682d7829451287e11b938e94594",
        "apache-2.0",
        "Apache License Version 2.0",
    ),
    (
        "tasks/r2e-gym-9dd83e0127b63cd5715a/environment/source/LICENSE.BSD",
        "b70e7e9b742f1cc6f948b34c16aa39ffece94196364bc88ff0d2180f0028fac5",
        "bsd-2-clause",
        "Redistributions in binary form must reproduce",
    ),
    (
        "tasks/r2e-gym-b712c7f649c6dc3a5dca/environment/source/LICENSE",
        "57e33cdc264c093f6e469687cf6db0dcf0b9ae3d7564ef46ee87a46c58297ade",
        "bsd-3-clause",
        "Redistributions of source code must retain",
    ),
    (
        "tasks/r2e-gym-90eec8823645d39e79fa/environment/source/LICENSE",
        "dcf5a6e8e22fe9756fbf60446a5ca2e694af6eab3037b6e83543e27ba16d56a3",
        "bsd-3-clause",
        "Redistributions of source code must retain",
    ),
    (
        "tasks/r2e-gym-e7a52cb9c91e3553e4d1/environment/source/LICENSE",
        "28c000b52b0ee27138a68ef778227e4057046e86b65f62f1cacb99b0cc49e0d2",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
    (
        "tasks/r2e-gym-ddf968daf98bf6e87a63/environment/source/LICENSE",
        "7091047dad86fad179a77b2696e0720cb017e0f468d474ff3ef5ca2e97b5a906",
        "mit",
        "Permission is hereby granted, free of charge",
    ),
)
PR_RUNTIME_UPSTREAM_LICENSES = (
    (
        "https://github.com/encode/httpx/blob/189fc4bcbe5f314128775dec66a616ac9a31ad48/LICENSE.md",
        "4ec59d544f12b5f539a3a716fd321ac58ccd8030b465221f2c880200cdf28d8d",
        "bsd-3-clause",
        "Redistributions of source code must retain",
        "encode/httpx",
        "189fc4bcbe5f314128775dec66a616ac9a31ad48",
    ),
    (
        "https://github.com/gin-gonic/gin/blob/915e4c90d28ec4cffc6eb146e208ab5a65eac772/LICENSE",
        "03458b6d5828e1be1127ca2adf122572eb574fc47b56190c3b38203b8b2a98d0",
        "mit",
        "Permission is hereby granted, free of charge",
        "gin-gonic/gin",
        "915e4c90d28ec4cffc6eb146e208ab5a65eac772",
    ),
    (
        "https://github.com/gorilla/mux/blob/24c3e7f499efd8b1429cfe789c7e6a3631357045/LICENSE",
        "0b77fdea862f869ef4f201ac5649bdbd38ccb055c7f6454dffae9e2adb4941c1",
        "bsd-3-clause",
        "Redistributions of source code must retain",
        "gorilla/mux",
        "24c3e7f499efd8b1429cfe789c7e6a3631357045",
    ),
    (
        "https://github.com/pallets/click/blob/04ef3a6f473deb2499721a8d11f92a7d2c0912f2/LICENSE.txt",
        "9a8ad106a394e853bfe21f42f4e72d592819a22805d991b5f3275029292b658d",
        "bsd-3-clause",
        "Redistributions of source code must retain",
        "pallets/click",
        "04ef3a6f473deb2499721a8d11f92a7d2c0912f2",
    ),
    (
        "https://github.com/pallets/flask/blob/07c7d5730a2685ef2281cc635e289685e5c3d478/LICENSE.txt",
        "489a8e1108509ed98a37bb983e11e0f7e1d31f0bd8f99a79c8448e7ff37d07ea",
        "bsd-3-clause",
        "Redistributions of source code must retain",
        "pallets/flask",
        "07c7d5730a2685ef2281cc635e289685e5c3d478",
    ),
    (
        "https://github.com/pallets/werkzeug/blob/0af402f2e92b11d36f60fa9c6c4d38128a8a9547/LICENSE.txt",
        "3b49dcee4105eb37bac10faf1be260408fe85d252b8e9df2e0979fc1e094437b",
        "bsd-3-clause",
        "Redistributions of source code must retain",
        "pallets/werkzeug",
        "0af402f2e92b11d36f60fa9c6c4d38128a8a9547",
    ),
    (
        "https://github.com/psf/requests/blob/6360477c52303c9445b45fa8744b02d05a2f0905/LICENSE",
        "09e8a9bcec8067104652c168685ab0931e7868f9c8284b66f5ae6edae5f1130b",
        "apache-2.0",
        "Apache License",
        "psf/requests",
        "6360477c52303c9445b45fa8744b02d05a2f0905",
    ),
    (
        "https://github.com/python-attrs/attrs/blob/3a68d4913221abc6f8ad3be50937f7ae49300a98/LICENSE",
        "882115c95dfc2af1eeb6714f8ec6d5cbcabf667caff8729f42420da63f714e9f",
        "mit",
        "Permission is hereby granted, free of charge",
        "python-attrs/attrs",
        "3a68d4913221abc6f8ad3be50937f7ae49300a98",
    ),
    (
        "https://github.com/sirupsen/logrus/blob/6053a4e6f7e3dac1c1616a4919c5ab638b2a7f09/LICENSE",
        "51a0c9ec7f8b7634181b8d4c03e5b5d204ac21d6e72f46c313973424664b2e6b",
        "mit",
        "Permission is hereby granted, free of charge",
        "sirupsen/logrus",
        "6053a4e6f7e3dac1c1616a4919c5ab638b2a7f09",
    ),
    (
        "https://github.com/spf13/cobra/blob/61968e893eee2f27696c2fbc8e34fa5c4afaf7c4/LICENSE.txt",
        "5e3400b93bbb099e83e52bab885e7441750673c21f97988ca3f1240639b63283",
        "apache-2.0",
        "Apache License",
        "spf13/cobra",
        "61968e893eee2f27696c2fbc8e34fa5c4afaf7c4",
    ),
    (
        "https://github.com/stretchr/testify/blob/246de4504b1b5990508c5ab6b34fbcbd16614095/LICENSE",
        "f8e536c1c7b695810427095dc85f5f80d44ff7c10535e8a9486cf393e2599189",
        "mit",
        "Permission is hereby granted, free of charge",
        "stretchr/testify",
        "246de4504b1b5990508c5ab6b34fbcbd16614095",
    ),
    (
        "https://github.com/tiangolo/typer/blob/959a356fec72cedcfd4ee3f84790789f8e961989/LICENSE",
        "58992cebcf8dfb6e40c4e2112ed12126c243666dca3912a3d78b7ecac4859d49",
        "mit",
        "Permission is hereby granted, free of charge",
        "tiangolo/typer",
        "959a356fec72cedcfd4ee3f84790789f8e961989",
    ),
    (
        "https://github.com/urfave/cli/blob/41c4f5ff8d7c6944fd97d0bcf1f5a1d47de75092/LICENSE",
        "85695dfe027cabaf97c7fea77c45a01a36c0815e52df9219894b1ba031ee72f0",
        "mit",
        "Permission is hereby granted, free of charge",
        "urfave/cli",
        "41c4f5ff8d7c6944fd97d0bcf1f5a1d47de75092",
    ),
)


def _hf_evidence(
    dataset: str,
    revision: str,
    path: str,
    kind: str,
    sha256: str,
    license_ids: tuple[str, ...],
    quoted_lines: tuple[str, ...],
) -> ReleaseLicenseEvidence:
    return ReleaseLicenseEvidence(
        url=f"https://huggingface.co/datasets/{dataset}/blob/{revision}/{path}",
        kind=kind,
        sha256=sha256,
        license_ids=license_ids,
        quoted_lines=quoted_lines,
    )


def _task_license_evidence(
    dataset: str, revision: str, rows: tuple[tuple[str, str, str, str], ...]
) -> tuple[ReleaseLicenseEvidence, ...]:
    return tuple(
        _hf_evidence(dataset, revision, path, TASK_LICENSE_FILE_KIND, sha256, (license_id,), (quote,))
        for path, sha256, license_id, quote in rows
    )


def _upstream_license_evidence(rows: tuple[tuple[str, str, str, str, ...], ...]) -> tuple[ReleaseLicenseEvidence, ...]:
    return tuple(
        ReleaseLicenseEvidence(
            url=url,
            kind="upstream_license_file",
            sha256=sha256,
            license_ids=(license_id,),
            quoted_lines=(quote,),
        )
        for url, sha256, license_id, quote, *_ in rows
    )


RELEASES = (
    Repo2RlEnvRelease(
        dataset="FineEnvs/repo2rlenv-cve-patches",
        revision="39996817822319a5d8b3b722ade222ad467c0157",
        task_count=19,
        family="swe-repo",
        tags=("agentic", "harbor", "swe", "security"),
        license_document="README.md",
        license_document_sha256="6d7e2d9b74585155a6f2f7ba26d95beece3cf6fae17aa81a523bb5829731df8e",
        license_kind="readme_license",
        license_ids=("apache-2.0",),
        license_quote="license: apache-2.0",
        bundled_third_party=False,
    ),
    Repo2RlEnvRelease(
        dataset="FineEnvs/repo2rlenv-dataarc",
        revision="95d6fbab778088e22208c9b9e502a38395aee534",
        task_count=100,
        family="terminal",
        tags=("agentic", "harbor", "terminal"),
        license_document="LICENSES.md",
        license_document_sha256="b27bf57467926e6ea5a33d852bd662b6427343b3bbe3d0b6a9508b0c86dfd907",
        license_kind="licence_file",
        license_ids=("other",),
        license_quote="This is a mixed-source research collection.",
        bundled_third_party=True,
    ),
    Repo2RlEnvRelease(
        dataset="FineEnvs/repo2rlenv-endless-terminals",
        revision="20b2745de290cef18f88085bc25751cec6555b68",
        task_count=100,
        family="terminal",
        tags=("agentic", "harbor", "terminal"),
        license_document="LICENSES.md",
        license_document_sha256="778f4b25435318b904a4f8e11fe781c75f2592b9fbb282bd736690af9a76df97",
        license_kind="licence_file",
        license_ids=("other",),
        license_quote="This is a mixed-source research collection.",
        bundled_third_party=True,
    ),
    Repo2RlEnvRelease(
        dataset="FineEnvs/repo2rlenv-equivalence-tests",
        revision="507e71b806c4533159a70bec05f92a430389e744",
        task_count=100,
        family="swe-repo",
        tags=("agentic", "harbor", "swe"),
        license_document="README.md",
        license_document_sha256="537db2a29a57b095591df437f844fc1fffec99331fa33a2f22bf9bb213291a94",
        license_kind="readme_license",
        license_ids=("apache-2.0",),
        license_quote="license: apache-2.0",
        bundled_third_party=False,
    ),
    Repo2RlEnvRelease(
        dataset="FineEnvs/repo2rlenv-pr-diff",
        revision="b458cc64c28afb03a9c453108c8f279467c766cb",
        task_count=181,
        family="swe-repo",
        tags=("agentic", "harbor", "swe"),
        license_document="README.md",
        license_document_sha256="9d31d538d1c6f1d3f224b93f276af3a9cc4bc8d56918690d9f014253dbadecf9",
        license_kind="readme_license",
        license_ids=("apache-2.0",),
        license_quote="license: apache-2.0",
        bundled_third_party=False,
    ),
    Repo2RlEnvRelease(
        dataset="FineEnvs/repo2rlenv-pr-runtime",
        revision="abade24929575ad10549108f51c681c96b32a667",
        task_count=100,
        family="swe-repo",
        tags=("rlvr", "agentic", "multi-turn", "harbor", "swe", "code", "repo2rlenv", "pr-runtime"),
        license_document="README.md",
        license_document_sha256="9f58b67721d3699a4077640d471b43be6257b50f7dd19ed0a98e67b05a7ea415",
        license_kind="readme_license",
        license_ids=("apache-2.0",),
        license_quote="license: apache-2.0",
        bundled_third_party=False,
        extra_evidence=_upstream_license_evidence(PR_RUNTIME_UPSTREAM_LICENSES),
        model_generated_outputs=True,
        notes=(
            "The release's 100 PR-runtime Repo2RLEnv Harbor tasks at the pin, mined from merged pull requests "
            "in 13 permissively licensed Python and Go repositories (Apache-2.0, MIT, BSD-3-Clause; each "
            "repository's LICENSE verified at its task pin). Each task's Dockerfile clone, dependency install "
            "and test setup replays on a digest-pinned shared base plus a setup overlay; the Compose "
            "anti-contamination egress guard's host pins become environment setup so the agent cannot fetch "
            "the published fix or hidden tests. Task issue text was synthesized with Claude Sonnet 4.6 from "
            "the cited public PRs; the release card grants Apache-2.0."
        ),
        prepare_kind="repo2rlenv_guard",
    ),
    Repo2RlEnvRelease(
        dataset="FineEnvs/repo2rlenv-programgen",
        revision="ef6c6168ebda69df5ae8dfa5b1b33f39dffe22e7",
        task_count=101,
        family="swe-repo",
        tags=("rlvr", "agentic", "multi-turn", "harbor", "swe", "code", "repo2rlenv", "programgen"),
        license_document="LICENSES.md",
        license_document_sha256="97ef25c66811c9ac0bd1f9e6062bcd1bae7b62cf47fc6a75e368172b36c55ca8",
        license_kind="license_notice",
        license_ids=("other",),
        license_quote=MIXED_SOURCE_QUOTE,
        bundled_third_party=True,
        unidentified_third_party_terms=False,
        extra_evidence=(
            _hf_evidence(
                "FineEnvs/repo2rlenv-programgen",
                "ef6c6168ebda69df5ae8dfa5b1b33f39dffe22e7",
                "README.md",
                "readme_license",
                "d26774760645783c6a5964a2a7112ac2e0416e5ba4d82411fe1cb96b4f9611bf",
                ("other",),
                ("license: other",),
            ),
            _hf_evidence(
                "FineEnvs/repo2rlenv-programgen",
                "ef6c6168ebda69df5ae8dfa5b1b33f39dffe22e7",
                "licenses/NOTICE.txt",
                "license_notice",
                "f3a743eee53a749bed3dbb913df2a7618797ba7977a7390d4ef385bb1c0ca165",
                ("apache-2.0",),
                ("Licensed under Apache-2.0",),
            ),
            _hf_evidence(
                "FineEnvs/repo2rlenv-programgen",
                "ef6c6168ebda69df5ae8dfa5b1b33f39dffe22e7",
                "licenses/ProgramGen-APACHE-2.0.txt",
                "licence_file",
                "4121a10919608fd2ed42551469af2ff32fe686621b51f56334ce3205c5b287f0",
                ("apache-2.0",),
                ("Apache License Version 2.0",),
            ),
            _hf_evidence(
                "FineEnvs/repo2rlenv-programgen",
                "ef6c6168ebda69df5ae8dfa5b1b33f39dffe22e7",
                "licenses/Repo2RLEnv-APACHE-2.0.txt",
                "licence_file",
                "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
                ("apache-2.0",),
                ("Apache License Version 2.0",),
            ),
            _hf_evidence(
                "FineEnvs/repo2rlenv-programgen",
                "ef6c6168ebda69df5ae8dfa5b1b33f39dffe22e7",
                "licenses/jq-COPYING.txt",
                "licence_file",
                "10e974638a41fadfd72357f2f3a4325e20b856c563365128f72feaa406f8c92d",
                ("mit",),
                ("Permission is hereby granted, free of charge",),
            ),
            *_task_license_evidence(
                "FineEnvs/repo2rlenv-programgen",
                "ef6c6168ebda69df5ae8dfa5b1b33f39dffe22e7",
                PROGRAMGEN_TASK_LICENSES,
            ),
        ),
        license_decision_rationale=(
            "Mixed-source card repaired per item at ingest: all 101 tasks record a permissive source_license "
            "(68 MIT, 20 BSD-3-Clause, 9 Apache-2.0, 3 ISC, 1 BSD-2-Clause) in task.toml and 100/101 bundle "
            "their upstream LICENSE/COPYING notices (106 permissive files verified, including nested CC0-1.0 "
            "and CC-BY-2.5 notices); jqlang/jq is covered by the release's MIT jq-COPYING.txt and "
            "rspeer/ordered-set by its task.toml MIT attribution. No restrictive terms were found."
        ),
        model_generated_outputs=True,
        notes=(
            "The release's 101 ProgramGen Harbor tasks at the pin: 100 forward Python-library "
            "reconstruction tasks from pinned public repositories (MIT, BSD-2-Clause, BSD-3-Clause, ISC, "
            "Apache-2.0) and one reverse jq task. Upstream repositories retain their own bundled LICENSE "
            "notices; the mixed-source card is repaired per item under the 2026-12-29 ruling. Forward "
            "authoring used Claude Haiku 5.5 and the jq pilot Claude Sonnet 5.5 (recorded in the release "
            "README); the release labels 100 forward tasks needs_repair (shared verifier runtime) and jq "
            "unverified, and independently accepted 0/101. The four Compose cap_drop/security_opt flags "
            "that the Harbor importer cannot express are dropped; every task remains graded by its own "
            "test suite. Task identities are distinct from the existing SWE cohorts; 99 upstream "
            "libraries overlap only at repository provenance with existing repo-derived SWE sources."
        ),
        prepare_kind="programgen",
        separate_verifier=True,
    ),
    Repo2RlEnvRelease(
        dataset="FineEnvs/repo2rlenv-r2e",
        revision="082001b21d485234ac71f03839380eed485a30cf",
        task_count=100,
        family="swe-repo",
        tags=("rlvr", "agentic", "multi-turn", "harbor", "swe", "code", "repo2rlenv", "r2e"),
        license_document="LICENSES.md",
        license_document_sha256="b997cba584992455067759a2b43b0e2e2afc5012dd43dcf03213afb4314b7da5",
        license_kind="license_notice",
        license_ids=("other",),
        license_quote=MIXED_SOURCE_QUOTE,
        bundled_third_party=True,
        unidentified_third_party_terms=False,
        extra_evidence=(
            _hf_evidence(
                "FineEnvs/repo2rlenv-r2e",
                "082001b21d485234ac71f03839380eed485a30cf",
                "README.md",
                "readme_license",
                "19c61e0f79bfaf8c28e3a23961fa1683ab29f08169e822959c897ba730307ca1",
                ("other",),
                ("license: other",),
            ),
            *_task_license_evidence(
                "FineEnvs/repo2rlenv-r2e", "082001b21d485234ac71f03839380eed485a30cf", R2E_TASK_LICENSES
            ),
        ),
        license_decision_rationale=(
            "Mixed-source card repaired per item at ingest: all 100 tasks come from nine permissively "
            "licensed Python repositories (funcy, sqlparse, pydash, python-sortedcontainers, boltons, "
            "more-itertools, itsdangerous, packaging, cachetools) and bundle the repository LICENSE files "
            "(MIT, BSD-3-Clause, BSD-2-Clause, Apache-2.0; 11 permissive digests verified). This matches "
            "the 2026-11-16 ruling clearing the same-shape R2E-Gym repackaging of permissive upstreams."
        ),
        notes=(
            "The release's 100 R2E equivalence-test Harbor tasks at the pin, each reconstructing a "
            "function from nine pinned permissively licensed Python repositories and graded by its own "
            "deterministic tests in a separate verifier sandbox. Both learner and separate verifier "
            "Dockerfiles are lowered onto their digest-pinned python base plus a per-task setup overlay. "
            "Source identities are distinct from the earlier repo2rlenv-equivalence-tests release and from "
            "the canonical R2E-Gym-V1 population; 9 upstream repositories overlap at provenance only."
        ),
        separate_verifier=True,
    ),
    Repo2RlEnvRelease(
        dataset="FineEnvs/repo2rlenv-r2e-gym",
        revision="064be0c82976ee996bc8968e464384bab3095af4",
        task_count=100,
        family="swe-repo",
        tags=("rlvr", "agentic", "multi-turn", "harbor", "swe", "code", "repo2rlenv", "r2e-gym"),
        license_document="LICENSES.md",
        license_document_sha256="663ea74143247c167e4a13bfa1ff78ef156c709a5d1c9506b2c8707d1652f576",
        license_kind="license_notice",
        license_ids=("other",),
        license_quote=MIXED_SOURCE_QUOTE,
        bundled_third_party=True,
        unidentified_third_party_terms=False,
        extra_evidence=(
            _hf_evidence(
                "FineEnvs/repo2rlenv-r2e-gym",
                "064be0c82976ee996bc8968e464384bab3095af4",
                "README.md",
                "readme_license",
                "7b0ce440b6da3cfedccefad37da7be512637bd196018263f827f2a753242a2dd",
                ("other",),
                ("license: other",),
            ),
            *_task_license_evidence(
                "FineEnvs/repo2rlenv-r2e-gym",
                "064be0c82976ee996bc8968e464384bab3095af4",
                R2E_GYM_TASK_LICENSES,
            ),
        ),
        license_decision_rationale=(
            "Mixed-source card repaired per item at ingest: all 100 tasks come from nine permissively "
            "licensed Python repositories (funcy, sqlparse, schedule, pydash, boltons, more-itertools, "
            "packaging, toolz, cachetools) and bundle the repository LICENSE files (MIT, BSD-3-Clause, "
            "BSD-2-Clause, Apache-2.0; 15 permissive digests verified). The 2026-11-16 ruling already "
            "cleared the same-shape R2E-Gym-V1 repackaging of permissive upstreams."
        ),
        notes=(
            "The release's 100 R2E-Gym/SWEGEN Harbor tasks at the pin, each mining a supported bug-fix "
            "commit from nine pinned permissively licensed Python repositories and grading the learner's "
            "patch by its own fail-to-pass and pass-to-pass suite in a separate verifier sandbox. Both "
            "learner and verifier Dockerfiles lower onto their digest-pinned python base plus a setup "
            "overlay. Task identities are distinct from the canonical R2E-Gym-V1 population and existing "
            "SWE cohorts; the nine upstream repositories overlap at provenance only."
        ),
        separate_verifier=True,
    ),
    Repo2RlEnvRelease(
        dataset="FineEnvs/repo2rlenv-scaler",
        revision="5a858eed79d98926b9fca4b35895dd9aae0d56f9",
        task_count=100,
        family="math-answer",
        tags=("rlvr", "agentic", "multi-turn", "harbor", "math", "algorithmic-reasoning", "repo2rlenv", "scaler"),
        license_document="LICENSES.md",
        license_document_sha256="082cfa380f7815b9b96da9ecba644d5470e42e4636cae5b4348bb7ca9250bf8c",
        license_kind="license_notice",
        license_ids=("other",),
        license_quote=MIXED_SOURCE_QUOTE,
        bundled_third_party=True,
        unidentified_third_party_terms=False,
        extra_evidence=(
            _hf_evidence(
                "FineEnvs/repo2rlenv-scaler",
                "5a858eed79d98926b9fca4b35895dd9aae0d56f9",
                "README.md",
                "readme_license",
                "1bf545391752ff5374811a1074d6e5f17089ebef7c3692c29035c8b19c6ad1b1",
                ("other",),
                ("license: other",),
            ),
            *_task_license_evidence(
                "FineEnvs/repo2rlenv-scaler",
                "5a858eed79d98926b9fca4b35895dd9aae0d56f9",
                (
                    (
                        "tasks/scaler-094cbdeeec35be0c3c6e/tests/UPSTREAM_LICENSE",
                        "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
                        "apache-2.0",
                        "Apache License Version 2.0",
                    ),
                ),
            ),
        ),
        license_decision_rationale=(
            "Mixed-source card repaired per item at ingest: all 100 tasks bundle the identical Apache-2.0 "
            "UPSTREAM_LICENSE (sha256 cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30), "
            "matching the upstream ALEX-nlp/SCALER pin 60c6c5037866c718f4c001ea338f9c5a91cb01ae; "
            "generation uses no model calls."
        ),
        notes=(
            "The release's 100 SCALER algorithmic-reasoning Harbor tasks at the pin, procedurally "
            "generated from eight competitive-programming reasoning families with deterministic reference "
            "answers and family-specific answer verification; generation uses no model calls. Each task "
            "carries the Apache-2.0 UPSTREAM_LICENSE in its verifier resources, and its learner and "
            "separate verifier Dockerfiles lower onto the digest-pinned python:3.12-slim base plus setup "
            "overlays. Answers are graded by the package's own numerical tolerance contract."
        ),
        separate_verifier=True,
    ),
)
"""Every Repo2RLEnv release this module declares, pinned at its full upstream commit."""


def license_receipt(release: Repo2RlEnvRelease) -> LicenseReceipt:
    """The release's licence documents at the pinned commit and its per-item evidence."""
    source_id = source_identifier(SourceOrigin.FINEENVS, release.source_dataset, None, None)
    base = f"https://huggingface.co/datasets/{release.dataset}/blob/{release.revision}"
    unidentified = (
        release.bundled_third_party
        if release.unidentified_third_party_terms is None
        else release.unidentified_third_party_terms
    )
    evidence = [
        LicenseEvidence(
            url=f"{base}/{release.license_document}",
            kind=release.license_kind,
            sha256=release.license_document_sha256,
            license_ids=list(release.license_ids),
            quoted_lines=[release.license_quote],
            unidentified_third_party_terms=unidentified,
        ),
        *(
            LicenseEvidence(
                url=item.url,
                kind=item.kind,
                sha256=item.sha256,
                license_ids=list(item.license_ids),
                quoted_lines=list(item.quoted_lines),
            )
            for item in release.extra_evidence
        ),
    ]
    decisions = []
    if release.license_decision_rationale is not None:
        decisions.append(
            LicenseDecision(
                kind=LicenseDecisionKind.EXCEPTION,
                approved=True,
                who=MIXED_SOURCE_WHO,
                when=MIXED_SOURCE_WHEN,
                source_id=source_id,
                dataset_id=release.dataset,
                revision=release.revision,
                scope=["train"],
                rationale=release.license_decision_rationale,
                evidence_urls=[
                    f"{base}/LICENSES.md",
                    release.extra_evidence[0].url if release.extra_evidence else f"{base}/LICENSES.md",
                ],
                issue_url=LICENSE_REGISTRY_ISSUE,
            )
        )
    return LicenseReceipt(
        source_id=source_id,
        dataset_id=release.dataset,
        revision=release.revision,
        resolved_at=P1_RESOLVED_AT if release.extra_evidence or release.license_decision_rationale else RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=evidence,
        bundled_third_party=release.bundled_third_party,
        model_generated_outputs=release.model_generated_outputs,
        decisions=decisions,
    )


def _fixture_archive(files: Mapping[str, FixtureFile]) -> bytes:
    """Pack overlay fixture files into a reproducible gzipped tar."""

    def fill(archive: tarfile.TarFile) -> None:
        for name in sorted(files):
            fixture = files[name]
            info = tarfile.TarInfo(name)
            info.mode = fixture.mode
            info.mtime = FIXTURE_MTIME
            if fixture.path is not None:
                info.size = fixture.path.stat().st_size
                with fixture.path.open("rb") as content:
                    archive.addfile(info, content)
            else:
                info.size = len(fixture.content)
                archive.addfile(info, io.BytesIO(fixture.content))

    return write_tar_gz(fill)


def _normalized(requirements: EnvironmentRequirements) -> EnvironmentRequirements:
    return requirements.model_copy(
        update={
            "cpus": NORMALIZED_CPUS,
            "memory_mb": NORMALIZED_MEMORY_MB,
            "storage_mb": NORMALIZED_STORAGE_MB,
        }
    )


def _overlay_verifier_resources(
    requirements: EnvironmentRequirements,
    overlay: PackageOverlay,
) -> tuple[EnvironmentRequirements, tuple[TaskResource, TaskResource]]:
    reference = overlay.base_reference
    pinned = pinner({reference: harbor_cohorts.image_digest(reference)})(reference)
    setup_command = f"sh {SETUP_ROOT}/{VERIFIER_OVERLAY_SCRIPT}"
    needs_network = (
        overlay.needs_network
        or any(SETUP_NETWORK_RE.search(command) for command in requirements.setup_commands)
        or "HF_HUB_OFFLINE=0" in overlay.setup_script
    )
    network_update: dict[str, object] = {}
    if needs_network and requirements.network is NetworkPolicy.DENY:
        network_update = {"network": NetworkPolicy.ALLOW, "offline_after_setup": True}
    archive_resource = TaskResource(
        path=f"{SETUP_ROOT.lstrip('/')}/{VERIFIER_OVERLAY_ARCHIVE}",
        source=InlineFile(content_base64=base64.b64encode(_fixture_archive(overlay.fixture_files)).decode("ascii")),
        mode="0644",
    )
    script_resource = TaskResource(
        path=f"{SETUP_ROOT.lstrip('/')}/{VERIFIER_OVERLAY_SCRIPT}",
        source=InlineFile(content_base64=base64.b64encode(overlay.setup_script.encode()).decode("ascii")),
        mode="0644",
    )
    environment = _normalized(requirements).model_copy(
        update={
            "docker_image": pinned,
            "docker_build": None,
            "working_directory": requirements.working_directory or overlay.workdir,
            "setup_commands": (setup_command, *requirements.setup_commands),
            "environment_variables": {**overlay.environment_variables, **requirements.environment_variables},
            "execution_user": (
                overlay.execution_user if overlay.execution_user is not None else requirements.execution_user
            ),
            **network_update,
        }
    )
    return environment, (archive_resource, script_resource)


def _overlay_verifier(task: TaskSpec, tests_dir: Path) -> TaskSpec | ImportRejection:
    """Lower a separate verifier Dockerfile onto its pin plus a verifier setup overlay."""
    grader = task.grader
    placement = getattr(grader, "placement", None)
    if not isinstance(placement, GraderMachine):
        return task
    requirements = placement.environment
    if requirements.docker_build is None:
        return task
    try:
        overlay = compile_package_environment(
            tests_dir,
            archive_name=VERIFIER_OVERLAY_ARCHIVE,
            script_name=VERIFIER_OVERLAY_SCRIPT,
        )
        environment, resources = _overlay_verifier_resources(requirements, overlay)
        reserved = {
            resource.path
            for resource in (
                *task.resources.all,
                *task.resources.worker,
                *task.resources.oracle,
                *task.resources.verifier,
            )
        }
        if any(resource.path in reserved for resource in resources):
            raise EnvironmentLoweringError("requires_reserved_setup_path_support")
    except EnvironmentLoweringError as error:
        return ImportRejection(
            kind=ImportFailureKind.UNSUPPORTED,
            reason="harbor_feature",
            detail=f"verifier_environment_overlay:{error}",
        )
    new_placement = placement.model_copy(update={"environment": environment})
    new_grader = grader.model_copy(update={"placement": new_placement})
    new_resources = task.resources.model_copy(update={"worker": (*task.resources.worker, *resources)})
    return task.model_copy(update={"grader": new_grader, "resources": new_resources})


def _strip_programgen_compose_hardening(directory: Path) -> None:
    """Drop programgen's Compose hardening file, whose flags Shellbox cannot express."""
    environment = directory / "environment"
    compose = next(
        (
            environment / name
            for name in ("docker-compose.yaml", "docker-compose.yml", "compose.yaml", "compose.yml")
            if (environment / name).is_file()
        ),
        None,
    )
    if compose is None:
        return
    document = yaml.safe_load(compose.read_text(encoding="utf-8")) or {}
    services = document.get("services")
    if not isinstance(services, dict) or set(services) != {"main"}:
        raise UnsupportedHarborFeature("compose_sidecar_services")
    main = services["main"] or {}
    if not isinstance(main, dict) or set(main) - {"cap_drop", "security_opt"}:
        raise UnsupportedHarborFeature("compose_service_settings")
    if set(main.get("cap_drop") or ()) != {"NET_RAW", "NET_ADMIN"} or set(main.get("security_opt") or ()) != {
        "no-new-privileges:true"
    }:
        raise UnsupportedHarborFeature("compose_service_settings")
    compose.unlink()


def _migrate_environment_network_mode(directory: Path) -> None:
    """Drop the legacy ``allow_internet`` when the schema-1.3 ``network_mode`` is also declared."""
    path = directory / "task.toml"
    config = tomlkit.parse(path.read_text(encoding="utf-8"))
    environment = config.get("environment")
    if isinstance(environment, dict) and "network_mode" in environment and "allow_internet" in environment:
        del environment["allow_internet"]
        path.write_text(tomlkit.dumps(config), encoding="utf-8")


def prepare_programgen_package(directory: Path) -> float | None:
    _migrate_environment_network_mode(directory)
    _strip_programgen_compose_hardening(directory)
    return prepare_repo2rlenv_package(directory)


def convert_release_package(
    row: RawRow,
    _context: ConversionContext,
    *,
    prepare: Callable[[Path], float | None] | None = None,
    separate_verifier: bool = False,
) -> TaskSpec | ImportRejection:
    """Lower a Repo2RLEnv package, including its separate verifier when present."""
    try:
        with TemporaryDirectory(prefix="repo2rlenv-release-") as root:
            directory = Path(root) / str(row.data["name"])
            extract_package(row.data["archive"], directory)
            try:
                setup_timeout = prepare(directory) if prepare is not None else None
            except UnsupportedHarborFeature as error:
                return ImportRejection(kind=ImportFailureKind.UNSUPPORTED, reason="harbor_feature", detail=error.reason)
            task = _lower_directory_package(
                directory,
                row,
                prepare=None,
                overlay_fallback=OverlayFallback.DEFER,
                setup_command_placement=SetupCommandPlacement.SEPARATE,
                job=JobSettings(setup_timeout=setup_timeout),
            )
            if isinstance(task, ImportRejection):
                return task
            if not separate_verifier:
                return task
            return _overlay_verifier(task, directory / "tests")
    except RuntimeError as error:
        if str(error).startswith("Cannot resolve image"):
            return ImportRejection(
                kind=ImportFailureKind.SOURCE_DEFECT,
                reason="unresolvable_image",
                detail=str(error)[:300],
            )
        raise


def _release(release: Repo2RlEnvRelease) -> RlDataSource[CurationRecipe]:
    if release.prepare_kind == "plain" and not release.separate_verifier:
        convert: Callable[..., TaskSpec | ImportRejection] = convert_package_with_shared_bases
    else:
        prepare = {
            "plain": None,
            "repo2rlenv_guard": prepare_repo2rlenv_package,
            "programgen": prepare_programgen_package,
        }[release.prepare_kind]
        convert = partial(convert_release_package, prepare=prepare, separate_verifier=release.separate_verifier)
    notes = release.notes or (
        f"The release's {release.task_count} Repo2RLEnv Harbor tasks at the pin, each staged from its "
        "own task directory and lowered with Harbor's instruction, environment, tests and solution. "
        "Each environment's Dockerfile is replayed as a digest-pinned shared base plus a per-task setup "
        "overlay, so tasks that rebuild the same base share one sandbox image."
    )
    return RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.FINEENVS,
            upstream_dataset=release.source_dataset,
            upstream_name=release.dataset,
            upstream_url=huggingface_dataset_url(release.dataset, release.revision),
            family=release.family,
            task_format=TaskFormat.HARBOR,
            build_path="Harbor packages staged from the release's task directories and lowered onto shared pinned bases",
            tags=release.tags,
            license_receipt=license_receipt(release),
            notes=notes,
        ),
        config=CurationRecipe(
            name=release.source_dataset,
            version=VERSION,
            source=HarborRepoSource(release.dataset, release.revision, read=package_rows, root=TASKS_ROOT),
            convert=convert,
            intended_use=IntendedUse.TRAIN,
            web_hosts=REGISTRY_HOSTS,
        ),
        pipeline=process_rows,
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [_release(release) for release in RELEASES]
