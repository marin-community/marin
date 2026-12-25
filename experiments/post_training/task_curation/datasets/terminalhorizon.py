# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""TerminalHorizon's 1,535 long-horizon terminal task environments in Harbor package format.

The eight data/tasks-*.tar.gz shards hold one task directory per top-level package. Each package
is lowered with the Harbor importer into a TaskSpec carrying its instruction, environment,
verifier and solution. Dockerfiles and Compose service images are pinned to the digests recorded
below so conversion never reads a mutable tag, and Dockerfile environments are consolidated onto
their digest-pinned public bases with a per-task setup overlay.
"""

import posixpath
import re
import shutil
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import yaml
from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.importers.harbor.compose import COMPOSE_FILENAMES, MAIN_SERVICE
from taskcompendium.importers.harbor.config import UnsupportedHarborFeature
from taskcompendium.importers.harbor.dockerfile import PINNED_IMAGE, pin_dockerfile
from taskcompendium.importers.harbor.sources import DOCKERFILE, pinner
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.datasets import harbor_cohorts
from experiments.post_training.task_curation.datasets.harbor_cohorts import (
    REGISTRY_HOSTS,
    VERSION,
    ExternalImageCopy,
    RuntimeShape,
)
from experiments.post_training.task_curation.harbor_packages import package_archive, staged_package_dirs
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

DATASET = "TerminalHorizon-Environment"
REPO = "shunzou05/TerminalHorizon-Environment"
REVISION = "738be330117f1ea26309803ddaa592bae2a661c4"
SUBSET = "train"
SOURCE_ID = source_identifier(SourceOrigin.SHUNZOU05, DATASET, SUBSET, None)
README_SHA256 = "0083fc096f15ac281cca3074920a7c460a6dca7bf8fde723b7f5ddb3ebdeb004"
PHAIDRA_FROM = "registry.phaidra.org/flexpart/flexpart/rockylinux9:latest"
PHAIDRA_PUBLIC_BASE = "rockylinux:9"
DAEMON_START_UNSUPPORTED_BASES = ("apache/spark",)
"""Image repositories whose declarative sandbox daemon times out at Daytona start."""
RUNTIME_CPUS = 4
RUNTIME_MEMORY_MB = 8192
RUNTIME_STORAGE_MB = 10240
"""Daytona's largest per-sandbox machine shape, used for the release's shared environments."""
MINIO_COPY = re.compile(r"COPY\s+--from=minio/(mc|minio):(\S+)\s+/usr/bin/(?:mc|minio)\s+(\S+)")
_WHOLE_TEMPLATE = re.compile(r"\$\{[^}:]+(?::-.*)?\}")
_DURATION = re.compile(r"([0-9]+(?:\.[0-9]+)?)(ms|s|m|h)")
IMAGE_REWRITES = {
    "docker.redpanda.com/redpandadata/redpanda:v24.3.6": "redpandadata/redpanda:v24.3.6",
    "docker.redpanda.com/redpandadata/redpanda:v24.1.21": "redpandadata/redpanda:v24.1.21",
    "minio/minio:RELEASE.2025-04-22T22-12-26Z@sha256:a1ea29fa28355559ef137d71fc570e508a214ec84ff8083e39bc5428980b015e": (
        "pgsty/minio:latest"
    ),
    "minio/minio:RELEASE.2025-04-22T22-12-26Z": "pgsty/minio:latest",
    "minio/minio:RELEASE.2025-07-23T15-54-02Z": "pgsty/minio:latest",
    "minio/minio:RELEASE.2025-07-21T05-28-08Z": "pgsty/minio:latest",
}
IMAGE_DIGESTS = {
    "almalinux:8": "sha256:768bedc30fe0a536adb0a65d2eddb7caad364e514fbddd0ae9e026975f590342",
    "alpine:3.20": "sha256:d9e853e87e55526f6b2917df91a2115c36dd7c696a35be12163d44e6e2a4b6bc",
    "amazon/aws-cli:2.36.14": "sha256:72180b996fad939e764434d9a69a9512ed699a061cd5db198feeb2e9533fd750",
    "antsx/ants:2.5.4": "sha256:90e23e2ada9e2ce5dbe80fdb26104f88335ae6b472ef43226131ae33f3c6b06e",
    "apache/airflow:2.10.3-python3.11": "sha256:51565d1fbd612e0d759f3ff5b0c38d56130aae15282a753c19aba98a179fc3b5",
    "apache/kafka:3.7.2": "sha256:8bd63e1bd445e5e19427a4bdbcc3d23bf6efd774b058a41b36ba87fda7623e34",
    "apache/kafka:3.9.0": "sha256:fbc7d7c428e3755cf36518d4976596002477e4c052d1f80b5b9eafd06d0fff2f",
    "apache/kafka:3.9.1": "sha256:4ceccc577f03f51f6af8dbfda55194d0d892f4fa7913ffbded567ce3895622ed",
    "apache/kafka:4.0.0": "sha256:3f7b939115cd4872e9cee9369d80bd69712fde55f9902f46d793f64848dedc75",
    "apache/polaris:latest": "sha256:f2a9a03f4e6ef40045c629bbd0d83d404f638e5900759438f5f4b6711a93d61c",
    "apache/spark:3.5.1-python3": "sha256:b49e3b73ce385c1693cc3294ec4b5b3882e9fa9bd5fc599d4c79198abc49cc94",
    "apache/spark:3.5.3": "sha256:d0f5d63bfbbffdbec08debb4911554ba671a2fa7398374db8db314d80328f576",
    "axiom/docker-erddap:latest": "sha256:dccb76962b573c1e4ae02fd3ee93d44ff3c5e73d48784e8180ace3e433e347f0",
    "busybox:1.36": "sha256:73aaf090f3d85aa34ee199857f03fa3a95c8ede2ffd4cc2cdb5b94e566b11662",
    "cassandra:4.1.6": "sha256:84ea53fe00297fa8e4d91528a6c28137d4b1feb6a90d59da2bcb2c0f314d2901",
    "clickhouse/clickhouse-server:24.8": "sha256:1ffa82edee000a42c09313bd9f1293d94c570aee74babc1b3ca9983a35fa597b",
    "cockroachdb/cockroach:v24.3.0": "sha256:736a42385c600673d034e0be6c4475d55975eaa6a7b5a57114b0dadbe2fac511",
    "composer:2": "sha256:e9b7acaf51666397cca0df2e570b7e1bf01a3bb8154737244025b6e215baaa0e",
    "condaforge/miniforge3:24.9.2-0": "sha256:937dc1e8ab9ffc5f388f0d2a1ce5d24ba5b15850771571d7442fac1af53f3fad",
    "condaforge/miniforge3:latest": "sha256:006e761a6dcdb6e19e885c54616cad054c960a1191ce92fdf6fbbb9b34e9a279",
    "confluentinc/cp-schema-registry:7.7.1": "sha256:e8c6de70b76f78d33238f5f972da17fc93e5b96b00d08ffed07d9f5f03fbc1ce",
    "continuumio/miniconda3:24.3.0-0": "sha256:2016f249cdae34692a20d90fdb17432d07cf312992345d0e1e492bc36a12a35b",
    "coqorg/coq:8.15": "sha256:2a9a7f61666e503e3429696c641fc3af8cf3337f85988000373491aa80547098",
    "debian:12": "sha256:b67460dbc208490b4a9bc304fbf64bdbba683ac535343686e2fe5639eeffd9e6",
    "debian:12-slim": "sha256:8fc23199a66929a35c183c2592c022cd5a99f07fd512fc0e1b9cee4b7329fe2c",
    "debian:13": "sha256:db311a288aef4e4e0a3c2c1de9a948150774c7a16ac449fc117c899faff8902c",
    "debian:bookworm": "sha256:b67460dbc208490b4a9bc304fbf64bdbba683ac535343686e2fe5639eeffd9e6",
    "debian:bookworm-20250203-slim": "sha256:40b107342c492725bc7aacbe93a49945445191ae364184a6d24fedb28172f6f7",
    "debian:bookworm-slim": "sha256:8fc23199a66929a35c183c2592c022cd5a99f07fd512fc0e1b9cee4b7329fe2c",
    "debian:bullseye-slim": "sha256:e5b6442dd2e9684cf5e87d8338b5968f3b348636fc0be6d7850a381e3731a2bd",
    "debian:trixie-slim": "sha256:faa19aad47c2bab02ff384beff2e98af8a452d6a089015a639b502e123d48979",
    "docker.elastic.co/elasticsearch/elasticsearch:8.19.0": (
        "sha256:e1e66bfabae0fd03a0a36651a9bb198e7f061e0c99f457a6203b116e053e9cdb"
    ),
    "docker.io/389ds/dirsrv:3.0": "sha256:6290044b259c8848e4b3a3fc700f73c7e312dcf0ab357f25f1132a944a480b4b",
    "docker.io/openquake/engine:3.23.4": "sha256:258afe0e536c43f06dd9e24013dd8a6bcfb80e3424035c1ef03b8d3bc29b886c",
    "docker/buildx-bin:0.19.3": "sha256:acb92208a71a4b4b8d393cad2574aa932a58c4507fce6f0d05e50498d2acb547",
    "docker:27-cli": "sha256:851f91d241214e7c6db86513b270d58776379aacc5eb9c4a87e5b47115e3065c",
    "docker:27.5-dind": "sha256:aa3df78ecf320f5fafdce71c659f1629e96e9de0968305fe1de670e0ca9176ce",
    "docker:27.5.1-cli": "sha256:851f91d241214e7c6db86513b270d58776379aacc5eb9c4a87e5b47115e3065c",
    "docker:27.5.1-dind": "sha256:aa3df78ecf320f5fafdce71c659f1629e96e9de0968305fe1de670e0ca9176ce",
    "dtcenter/met:12.1.2": "sha256:bd5e434e6a54f900400e1661333384df366e562a6c983da76009e89d38d720f0",
    "dtcenter/wps_wrf:4.1.0": "sha256:ae355ac95e32344ef47cd291c8b577ff8a9abed6ffd0ff5500c47ac3a89f17c9",
    "eclipse-temurin:11-jdk-jammy": "sha256:729bc043eee2726a4e7fb2e14e31eabc153d8fee0b6072bedcedc4a260216159",
    "eclipse-temurin:17-jdk-jammy": "sha256:163b4478e9f04b27dfa6e0c598fe27727b7bf79b75acd2638cff9d264c258735",
    "eclipse-temurin:17-jre-jammy": "sha256:5a08413e590b6e5a47435cd77447bd965c76317a627dcc9b8239a43db5bde096",
    "eclipse-temurin:21-jdk-jammy": "sha256:22f88be5b263ffcbe2e2d70eeea13478a6010736146194f0bfb7f68d91d5bbf1",
    "eclipse-temurin:25-jre-jammy": "sha256:61902da0fe68cdaaf5f17c467b2caefad3fe5c82c8de7bc5a994b6d3cb32c9d0",
    "emqx/emqx:5.8.6": "sha256:a1e3d10fa1dcc8c94325b815a93b5b5974253a97cb36470b44e47d5d3ef9cd13",
    "envoyproxy/envoy:v1.31.4": "sha256:2fc48227a70578cabd5cea290267053129987bb52604e86a3b0bec01ead4e7de",
    "envoyproxy/envoy:v1.31.7": "sha256:72996fffb85bc9c721d0158b4bd1e618ebf9daf91582b78c0bacd7470fe267aa",
    "envoyproxy/envoy:v1.37.2": "sha256:c5e8a68e52f4d4697a9adb280dbe415d77fedf1257e183dcb86205bd438f18bd",
    "existdb/existdb:6.4.1": "sha256:aefb9ac6dd2342853f883df8e011dd33d00710ea1453a833807f4c46d59ab161",
    "flink:1.20.1-scala_2.12-java17": "sha256:d51a693da76581f2483d3f83d5997d3226b076a9f990a7f7d1eed144434b8e1e",
    "flink:1.20.2-scala_2.12-java17": "sha256:f0f0a1bcdad2b1b21246256b4c3754c527833930750a5189270aa639043a25c0",
    "gcc:12-bookworm": "sha256:e56b7ce32fedffbaa1646113c482ec411079e577e1f59b5017c61670802d49e1",
    "gcc:14-bookworm": "sha256:5e927c284bf55a7dc796262e311a0703344f62f41f5621eb56843111b1d37e15",
    "ghcr.io/ebu/bmxtools:latest": "sha256:01f8671bc99f143c705e56f3f7e91a2df36c7dc12c0e2ad1d6b4b59800bf02b8",
    "ghcr.io/foundry-rs/foundry:stable": "sha256:043752653d5be351c71709091b3db97c4421c907eb40ea294195e7f532aadf46",
    "ghcr.io/openfreeenergy/openfe:1.11.1": "sha256:5aa1627b0ad8db3906953744ad251d7e215fb2502626dd18d833fe372d80edb6",
    "ghcr.io/project-zot/zot:v2.1.14": "sha256:4183bd731bcc515dcf12f545d18245cfa568d338a986e4b92b7a9d89d2cc5463",
    "ghcr.io/shopify/toxiproxy:2.12.0": "sha256:9378ed52a28bc50edc1350f936f518f31fa95f0d15917d6eb40b8e376d1a214e",
    "ghcr.io/stac-utils/pgstac:v0.9.8": "sha256:04fd0caf3f3aceebf06698e9b88d0de435478a55b4145bc9f3c4ab4669f2a34d",
    "ghcr.io/stac-utils/stac-fastapi-pgstac:6.3.1": (
        "sha256:db117b91302f7983ce4e07658768a6e8d2f6716613252a15f5dcdbda8dae9883"
    ),
    "goharbor/harbor-core:v2.11.2": "sha256:8274087b34381ca9e946f77bb62cd30494f0355614dd758f2775b0717cbdc09e",
    "goharbor/harbor-db:v2.11.2": "sha256:d01735a7096a991f934ccce0e3e826cf293ea7726aa4078b6820c51d72c096d7",
    "goharbor/harbor-jobservice:v2.11.2": "sha256:d2fac63de157ba46e1fe13b4eb6699289cc57a532336916ed9ddfb16d43bbe15",
    "goharbor/harbor-log:v2.11.2": "sha256:1dde240f5526f8b363f48418df1c487e830665735c0651c740ca11d462f65eab",
    "goharbor/harbor-portal:v2.11.2": "sha256:24498a84d9fb814e38f8c9d48b83738af79d8c028d49e25137316b968bbd76cc",
    "goharbor/harbor-registryctl:v2.11.2": "sha256:18c9099e9e8efc45ac9038beda8ff4b7cac5211567c1d5a60d09524fd52ac61d",
    "goharbor/nginx-photon:v2.11.2": "sha256:d8ce6327e5c55d8403542503e9e64919008c26b9d9dbf2b5cf2a85fea40c6a1a",
    "goharbor/redis-photon:v2.11.2": "sha256:90781b2a467ae6a79446066d8a20f1751ebac8b84d88a96615177e7d3cb030d0",
    "goharbor/registry-photon:v2.11.2": "sha256:3fc8d24f2a1f9613475767b5819e762256ce59ded481884415fd3b9f4f9c6032",
    "golang:1.13-buster": "sha256:66a3f6817c129f48c9cc9b96816a1c0b6dcb399393196e3581d9367b55ab29f2",
    "golang:1.21-bookworm": "sha256:c6a5b9308b3f3095e8fde83c8bf4d68bd101fce606c1a0a1394522542509dda9",
    "golang:1.22-alpine": "sha256:1699c10032ca2582ec89a24a1312d986a3f094aed3d5c1147b19880afe40e052",
    "golang:1.22-bookworm": "sha256:3d699e4d15d0f8f13c9195c0632a16702b8cbdece2955af1c23b37ae5d55a253",
    "golang:1.23-alpine": "sha256:383395b794dffa5b53012a212365d40c8e37109a626ca30d6151c8348d380b5f",
    "golang:1.23-bookworm": "sha256:167053a2bb901972bf2c1611f8f52c44d5fe7e762e5cab213708d82c421614db",
    "golang:1.24-alpine": "sha256:8bee1901f1e530bfb4a7850aa7a479d17ae3a18beb6e09064ed54cfd245b7191",
    "golang:1.24-bookworm": "sha256:1a6d4452c65dea36aac2e2d606b01b4a029ec90cc1ae53890540ce6173ea77ac",
    "golang:1.25-bookworm": "sha256:3b4a11519ad929d1e1d261a12cff056f0c85b735253d7d861346b9c6f8b36437",
    "gradle:8.10.2-jdk17": "sha256:c2900027f3f0681c2cbfb09d527813851ad67aeafbb409997297efa2df20e748",
    "gradle:8.10.2-jdk21": "sha256:963d59f7f22767da4efbcf46b661361b61af5fb88b0309da1071c4234c647eba",
    "grafana/loki:3.2.1": "sha256:09a53b4a4ff81ffcd8f13886df19d33fac7a8d3aaf952e3c7e66cbade5b2fc31",
    "grafana/mimir:2.13.0": "sha256:8bdec4684b1a8011d5f5f7710fcfd89c42139b181978325b65747e47376f40d7",
    "grafana/tempo:2.6.1": "sha256:ef4384fce6e8ad22b95b243d8fc165628cda655376fd50e7850536ad89d71d50",
    "grafana/tempo:2.8.2": "sha256:0ef775495967cd5d7a6b2e146b6ea695d624803c8db8349fb8ce4164f719f9b7",
    "hashicorp/consul:1.17.0": "sha256:712fe02d2f847b6a28f4834f3dd4095edb50f9eee136621575a1e837334aaf09",
    "hashicorp/consul:1.20": "sha256:200471c74bc0965cd20c81eacc31a209873d5d9e599fe637ceb856b0cbbc518d",
    "hashicorp/vault:1.17.6": "sha256:74a4ab138ab5d64725e89cd9a9c73f7040c7fe49e98b71697b275ca9a69919df",
    "hawkbit/hawkbit-update-server:1.0.4": "sha256:79e3f6c813cd7eeebec1f064d29b9ae5199c8866998c4b072a1fc1347571f9e7",
    "influxdb:2.7.6": "sha256:9821d4028ca60f755e4c411360a90742a8709569bd5b96c719cbe28f1f1a4691",
    "julia:1.6.7-bullseye": "sha256:69976cdea49ce1b37162ce3755d5e7b6386fd1cc60254e37eaf4f8f59688ecb8",
    "localstack/localstack:4.8.1": "sha256:8c9756bddc44625cd6e890f5e4bcc29b045eebe108b268482b848f4f832ec153",
    "mambaorg/micromamba:1.5.8": "sha256:475730daef12ff9c0733e70092aeeefdf4c373a584c952dac3f7bdb739601990",
    "mambaorg/micromamba:1.5.8-jammy": "sha256:0d2870c1159dfb0c285e1c942c68385cd1110255cc9551838a29e48793e21af1",
    "mariadb:10.11": "sha256:c337adf7a93246ddfda55015e45c8c7a0c7cb04674e4fcde7f8c471dd4f1cf71",
    "mariadb:10.6": "sha256:75079c0fb96894284d00d035bc4bef94234814f6f6c28b79877bc69d3285d760",
    "mariadb:11.4": "sha256:a106fece95d9c406df814614fb6c7922df0687a04b38810c794223e12758eca0",
    "marquezproject/marquez:0.50.0": "sha256:6d8a2c2cdb28a4f6d13f9ca6f8cc055d8312c4dee204ebeb848efdd76e6ab30e",
    "maven:3.8.6-eclipse-temurin-11": "sha256:7d2b7fa543f74602c70428d31d2e953f389d0d9fd2f30259ee3b0579a80b866b",
    "maven:3.9.9-eclipse-temurin-17": "sha256:f58d59b6273e785ac0a4477f6e9b5ba1d7731c75b906c0f7b34076f1851318cc",
    "maven:3.9.9-eclipse-temurin-21": "sha256:3a4ab3276a087bf276f79cae96b1af04f53731bec53fb2e651aca79e4b10211e",
    "mcr.microsoft.com/dotnet/sdk:8.0-bookworm-slim": (
        "sha256:1b955f179b02df4f0eb5fadedaa898cbe44d620a64aab52eec72c8e91d1355b5"
    ),
    "mcr.microsoft.com/playwright:v1.51.1-noble": (
        "sha256:146d046a8d79a1b3a87596c4457b0b1c47f811bf4fc2cc1b99e873ae7f1cbbbd"
    ),
    "mcr.microsoft.com/playwright:v1.52.0-noble": (
        "sha256:a021500a801bab0611049217ffad6b9697d827205c15babb86a53bc1a61c02d5"
    ),
    "mcr.microsoft.com/playwright:v1.62.1-noble": (
        "sha256:dcc5531e97840b9b5e794f2814476b21571c5124a3fca2267d73041f56e7580e"
    ),
    "metacall/guix:latest": "sha256:7dd219491575634a18d927f9e755af6bb03115e3f7addf8ebd0ee0becbe2306f",
    "miniflux/miniflux:2.2.16": "sha256:1f37163a178189eba09bf0a1c96d7335aa1fa474d4f958f51e0c5ad9f8136979",
    "mmcauliffe/montreal-forced-aligner:v3.4.1": (
        "sha256:33ce62903cc9b213324634ef2461c3b32ff96c648035e18bc6112628491bb41d"
    ),
    "mongo:8.0.13": "sha256:cf340b1e5283843c63eb12999922f20c463ae31285f746d30f05dcc21cd1d47c",
    "mysql:8.0.36": "sha256:a532724022429812ec797c285c1b540a644c15e248579c6bfdf12a8fbaab4964",
    "mysql:8.0.36-debian": "sha256:fe968a89962f9d6bb594f7525bc1f61e0c61ff89500a41424899bcd7cf65a5c9",
    "mysql:8.4": "sha256:40cbe63f35f4ebcf8261d4bf3eceabce8a7d0043fef38b36315206a0c91a60ea",
    "nats:2.10.18-alpine": "sha256:2b0c80d75966dde3077e59483a95b14a2803bbb550cd0f9f30fa3712490e2cd2",
    "neo4j:5.26-community": "sha256:1d8d184679210c332c1ce719bc6b4d17dbed03ee80c419d0c10296fe6ecf3fd5",
    "neo4j:5.26.3-community": "sha256:e3ea2dbf09dc0e8f266e69423d547ee7b659b4770ed0a4bdf8aed1a6cebcf332",
    "nest/nest-simulator:3.8": "sha256:72f7598f515f8b4bf9409ee53f9100b5a79be424463992fd3c001223a6060cdf",
    "nextflow/nextflow:25.10.7": "sha256:2498694ccc32b2d68121ca40c72c7d10ae94878f82057d2782be1fd1c20c41c0",
    "nginx:1.27-alpine": "sha256:65645c7bb6a0661892a8b03b89d0743208a18dd2f3f17a54ef4b76fb8e2f2a10",
    "nixos/nix:2.18.1": "sha256:2fc678cf4a74145785d0eec1a41b2b25f2a092eb843e04f9606e91554c8c3ec5",
    "node:20-bookworm": "sha256:8f693eaa7e0a8e71560c9a82b55fd54c2ae920a2ba5d2cde28bac7d1c01c9ba5",
    "node:20-bookworm-slim": "sha256:2cf067cfed83d5ea958367df9f966191a942351a2df77d6f0193e162b5febfc0",
    "node:22-bookworm": "sha256:9e8b1147e80ab337b0f2f41bfac690fea276ca07260da6131096cee403152d63",
    "node:22-bookworm-slim": "sha256:c88745c2d38bc82ba20d2bdfdb18423b1d2b8968dbcfc6dbae140044ed14b31e",
    "node:22.11.0-bookworm-slim": "sha256:f035ba7ffee18f67200e2eb8018e0f13c954ec16338f264940f701997e3c12da",
    "nvcr.io/nvidia/tritonserver:24.10-py3": "sha256:48f5247728bbcf290bea0dbdf9ccc9d803f33fc472307167ce612ae9bab9b870",
    "ocaml/opam:debian-12-ocaml-4.14": "sha256:9ceb54941ff0e056914441bf26252915627b42549857c7e3d1e33b313270444c",
    "opencfd/openfoam-default:2312": "sha256:097e45046a74ee1dae3e6135df0c42723ba55092d246e7c9932f3bfa1e89b7b2",
    "openfga/openfga:v1.8.16": "sha256:1e84deddc7c84de8344f3eb0d443c5439666198b68ac37c24fd76fd2e8c1f629",
    "openpolicyagent/opa:1.5.0-static": "sha256:a37e86a1556e6c90f885b0ae83ac272d1e43bd963271f56b2724f6f504843263",
    "openquake/engine:3.26.2": "sha256:e932bf70b5c1c5678d4e3ee802c9a820410f4a580b3f3026259fbdc6f3405f62",
    "openroad/orfs:latest": "sha256:6645276c1ef20908f3486ad75aafab5ffb13295cf6a569e0410a36e2c179c6ce",
    "openroad/ubuntu22.04:26Q3-1646-g81253923cb": (
        "sha256:63b852377a2749cea8debb06816400f85cd0f064ec232aa3570647bd46e61cae"
    ),
    "opensearchproject/opensearch:2.15.0": "sha256:1963b3ece46dfe1a17cd633fb2e9cea22bd20753a295f39c2f513ce0070cad42",
    "opensearchproject/opensearch:2.17.1": "sha256:1193b7c29c5d63028523728243cc4da047ac49f697a8f8105e5aeee2f89bcc4c",
    "opensearchproject/opensearch:2.19.1": "sha256:72fe2fc84be8295906b8efca020b46c58ed45c8da60cd9b8b49e1991e38e89a4",
    "oraclelinux:9-slim": "sha256:cd70d39b739c7603c8486165e2d36662973b2c4ae9afb00cff81d768009b5f1a",
    "otel/opentelemetry-collector-contrib:0.116.1": (
        "sha256:d0ebf65280da2e1b1491d1b93648281afd353d4b9ea19160090303cec9a233bd"
    ),
    "otel/opentelemetry-collector-contrib:0.136.0": (
        "sha256:45392d534c1edcc809c2d112394029246bc679d2ae5ea7081414a1fc74f2c621"
    ),
    "p4lang/p4c:latest": "sha256:8671291b69b2d97691970878357169441ca6bc944dd856ac3a6250c69a95b04a",
    "pdal/pdal:latest": "sha256:246ce42dc5c2532675a8799802295aa1b18e2303e9fd6fb4bc8ab786fa30f201",
    "pgrouting/pgrouting:16-3.5-3.7.3": "sha256:bd6d68ab68fc8aa50f8e1680e5942d781761c203d68dc5e61b0918fe113ff1db",
    "pgsty/minio:latest": "sha256:b6bfe7239bfc83fb90d31612d9704d86039dd714f7904b3f1ad68f211e602372",
    "pgvector/pgvector:0.8.0-pg16": "sha256:a132765ec351c65111b5b675928a3a0515a466a40f97277329db8b8209ad8bc9",
    "php:8.2-apache": "sha256:39b6852f8389719dabcfc4651ee09e952e8050ff219d7c4ee27b945235a98494",
    "php:8.3-cli": "sha256:19b402dd653a148ab6f93d2d7e001d17dab084563d6236c357539e105947e6be",
    "pingcap/pd:v8.5.7": "sha256:c388050b6c2585ca168b0bf70ed891396fefa7387a21b326d2d15a0d2b4a4637",
    "pingcap/tikv:v8.5.7": "sha256:0f89f2be401b3fc06ac96aebcc9f11daaab12a4b0ae89b877440db7e2ad795bf",
    "postgis/postgis:16-3.4": "sha256:44126d872ac91993766c341e369c539e8196614321765d36a6f1bab0419a5fa5",
    "postgis/postgis:16-3.5": "sha256:94146ac37bc61e2322f88016056c5920729cb8c64c8542ed590af8fc2abdac07",
    "postgres:14": "sha256:c0e9c0e9bac7e4c1834b698217a03ee5c708de30d313c84a506972de0e24b059",
    "postgres:16-alpine": "sha256:e7642ac3e515e24afb33f63eb6a21f3326e4c0ae6110129f5ef206ee48502c93",
    "postgres:16-bookworm": "sha256:13549a9e842d6c688c77087e518976f54fa998fb961eeb642e9f86ff0af27caa",
    "postgres:16.4-bookworm": "sha256:e62fbf9d3e2b49816a32c400ed2dba83e3b361e6833e624024309c35d334b412",
    "postgres:17-bookworm": "sha256:b05ed042e6779f57c6a9b67eb475035c254a7ac8b6dfb1280491aa5bd83da3b8",
    "prom/prometheus:v3.5.0": "sha256:63805ebb8d2b3920190daf1cb14a60871b16fd38bed42b857a3182bc621f4996",
    "psi4/psi4:1.11.0": "sha256:5064c27a248d1b96ae13758d78569d310df196a8b0879b9118d8bdadf32e0748",
    "px4io/px4-dev-simulation-focal:2021-09-08": (
        "sha256:31a7c1422fa120dc593a812238231bfd47dbdfd120f04d3501a565c64e24ed2a"
    ),
    "python:3.10-slim": "sha256:6ff506466f8b1e981719b468cc0023b8ef000b983cdec0eafe119d01f379e31d",
    "python:3.10-slim-bookworm": "sha256:5be5aaecb962a41567bc8041f1e9e3432cb085b037fe057f9a562630b2e4b370",
    "python:3.11-bookworm": "sha256:59ce5371bb6eb927616f5882ac7a38a9230df547ef128c25f2e52327c2639fc6",
    "python:3.11-slim": "sha256:460ebf263e489b10d56154d7e3f4380623a3dbbb28c1c71d49a0a9766864801d",
    "python:3.11-slim-bookworm": "sha256:239247b4474bd06f64928957080b8b3f0e6b889288c1d1c9cbe77ad489628254",
    "python:3.12-alpine": "sha256:3ed2b2d6f92e4b4fce1ae0ea0e6759f05799626387ec288962e947565ab7d3dc",
    "python:3.12-bookworm": "sha256:1881c05f01b230414fa4b1fc23f0ac4890a34d1ebdfddbf8e06324dc0bf02ff3",
    "python:3.12-slim": "sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76",
    "python:3.12-slim-bookworm": "sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2",
    "python:3.9-slim-bullseye": "sha256:b9e06687fbfc57f6fe563e94e4c8751e39513dde89afc120dc6f56afe5ffc761",
    "qdrant/qdrant:v1.12.5": "sha256:05fecce7dce45d1254e0468bc037e8210e187fd56fa847688b012293d5f08aae",
    "qdrant/qdrant:v1.13.6": "sha256:bd67306b6cc77c98122cada2321eb60b20d00b19d26cb61c86681e7bd5951498",
    "qdrant/qdrant:v1.14.1": "sha256:419d72603f5346ee22ffc4606bdb7beb52fcb63077766fab678e6622ba247366",
    "quay.io/ceph/ceph:v18.2.4": "sha256:6ac7f923aa1d23b43248ce0ddec7e1388855ee3d00813b52c3172b0b23b37906",
    "quay.io/frrouting/frr:10.2.1": "sha256:e47e67bd612030cb1bedee2bde85b73913f2ea021573b749deb21d94940f03c1",
    "quay.io/keycloak/keycloak:26.1.0": "sha256:c0675d484530e65446f38b28ea2e7854915c33afb0de5356899794410caf03be",
    "r-base:4.3.2": "sha256:4bdf68161b2ed65fa6ca8285d1dc445ceb8100e94f503c56f59d2cfc453c7cdd",
    "r-base:4.3.3": "sha256:205aca88535e1a066c72c84d7a149747665da41cafabb951ccae8dd4e6f0c308",
    "rabbitmq:3.13.7-management": "sha256:e582c0bc7766f3342496d8485efb5a1df782b5ce3886ad017e2eaae442311f69",
    "rancher/k3s:v1.28.15-k3s1": "sha256:af4f882a4cfaf418cb03d52c59cd150f42bf2b72f084c4592c6a133f4856660d",
    "rancher/k3s:v1.30.5-k3s1": "sha256:f86c50533fa611238d65f7862c4321e3bb7ae779aa15b0bf28b5ab20001f097b",
    "rancher/k3s:v1.31.5-k3s1": "sha256:53cf744fe2fabf140cee240d2db70d13a4f2d98f1a13c98f58f457f423096917",
    "rancher/k3s:v1.31.6-k3s1": "sha256:654b028f2d213cf1ba28b4c69ed41bada00796a9c4b065c0a21bc93ac36fc49b",
    "redis:7-alpine": "sha256:7f7d30b7fdd09467bac58198a1f166dd69789d348d4fe859cccb20e0cf287fbe",
    "redis:7.2-alpine": "sha256:2f66de68111e64c3927859f158f8e666066dae2b97d9f82770a6f37a5aa1c335",
    "redis:7.2.5-bookworm": "sha256:3aaec283e6e593bde528077d60280ac1589887067a39273348860837c9346d7e",
    "redpandadata/redpanda:v24.1.21": "sha256:dc33c62306c742c0d8850c883c39bea9ab5351c32a93e0d9fa560ae04b43a3c0",
    "redpandadata/redpanda:v24.2.16": "sha256:87cc0fcf03a1a1ed04cae5b04a99475392247f20bc3aed826fd89fdb6420d640",
    "redpandadata/redpanda:v24.2.7": "sha256:82a69763bef8d8b55ea5a520fa1b38f993908ef68946819ca1aed43541824c48",
    "redpandadata/redpanda:v24.3.6": "sha256:04baa40ed34edf86028396f762be802f3b6b0acaab65e9de696a3f15d54c550f",
    "registry:2.8": "sha256:a3d8aaa63ed8681a604f1dea0aa03f100d5895b6a58ace528858a7b332415373",
    "registry:2.8.3": "sha256:a3d8aaa63ed8681a604f1dea0aa03f100d5895b6a58ace528858a7b332415373",
    "registry:3": "sha256:b16f50434f3fc0f545c4b340b166b0d80f229c027859729bff1407396d006586",
    "registry:3.0.0": "sha256:6c5666b861f3505b116bb9aa9b25175e71210414bd010d92035ff64018f9457e",
    "rocker/r-ver:4.3.3": "sha256:732d15020af326da9e919c07f70ca32bf5d3e409220af32e0a4b6d0a89437309",
    "rockylinux:9": "sha256:03303863808e9cd79f0c58c833db3e5f9cde9f2abe16804a267b05dc54af86e4",
    "ros:humble-ros-base": "sha256:c9216ad36f6d7c69994cb192df28f6d325766dc2e0851f0c2809f438d7e5c221",
    "ros:humble-ros-base-jammy": "sha256:c9216ad36f6d7c69994cb192df28f6d325766dc2e0851f0c2809f438d7e5c221",
    "ros:jazzy-ros-base": "sha256:72ddfbf080e5aa3f12270626523dbfd8f38a2becb494ef19d40850196bf33adb",
    "rust:1.75-bookworm": "sha256:87f3b2f93b82995443a1a558c234212dafe79cfdc3af956539610560369ddcd0",
    "rust:1.82-bookworm": "sha256:d9c3c6f1264a547d84560e06ffd79ed7a799ce0bff0980b26cf10d29af888377",
    "rust:1.85-bookworm": "sha256:e51d0265072d2d9d5d320f6a44dde6b9ef13653b035098febd68cce8fa7c0bc4",
    "rust:1.85-slim": "sha256:9f841bbe9e7d8e37ceb96ed907265a3a0df7f44e3737d0b100e7907a679acb36",
    "rust:1.85-slim-bookworm": "sha256:9f841bbe9e7d8e37ceb96ed907265a3a0df7f44e3737d0b100e7907a679acb36",
    "rust:1.88-bookworm": "sha256:af306cfa71d987911a781c37b59d7d67d934f49684058f96cf72079c3626bfe0",
    "rust:1.88-slim-bookworm": "sha256:38bc5a86d998772d4aec2348656ed21438d20fcdce2795b56ca434cf21430d89",
    "rust:1.88-slim-trixie": "sha256:9a7159329166b45f453351a077367f501aa3e98378f7e327530e7966a139d05f",
    "rust:1.89-bookworm": "sha256:948f9b08a66e7fe01b03a98ef1c7568292e07ec2e4fe90d88c07bb14563c84ff",
    "rust:1.90-bookworm": "sha256:3914072ca0c3b8aad871db9169a651ccfce30cf58303e5d6f2db16d1d8a7e58f",
    "rust:1.98.0-bookworm": "sha256:82150a52ec202c1b14d7817e14516c392bb7f5cfebd88f1ed531cb37ebd39922",
    "rust:latest": "sha256:d8efef4176c256ac3b3a94cb964ce570e37906df5a818b4e8a0993a886b5932f",
    "rustfs/rustfs:1.0.0-alpha.81": "sha256:4ee605dfe7c6548d1fa1856357e8a1eccd929e3176acf933fafeba3ce09a69f9",
    "solr:9.7.0-slim": "sha256:98c711eef3abe0eb604661a227a5cabfbe0d63bd96a1bceee309a2d82eb38208",
    "timescale/timescaledb:2.16.1-pg16": "sha256:3adf01543c37b5b88d3c4998338e0f7f21cb3cdd02bbddea08b09bf60e2289b7",
    "timescale/timescaledb:2.17.2-pg16": "sha256:4e459e217f00cbb09920c34d245501e63427e6767a495de57ce76823ff280f12",
    "trinodb/trino:476": "sha256:00125e40d063bc4816d165482f6044872b18b56026fb959d3b28ce1f96ffbbee",
    "trinodb/trino:483": "sha256:db58cc93e593a2706553745f276bb119c9810e69918be56ecde088ba7ccb0534",
    "ubuntu:20.04": "sha256:8feb4d8ca5354def3d8fce243717141ce31e2c428701f6682bd2fafe15388214",
    "ubuntu:22.04": "sha256:f8094bc50f643efc04935a4bc01e4050c7e117cfaefc6653c8215aa876f7762f",
    "ubuntu:24.04": "sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09",
    "valkey/valkey:7.2.6": "sha256:bbbb4856c7f5f5b96a43b35408d480629f387a83d373bada710c83128cd4d829",
    "vitess/lite:v20.0.1": "sha256:94335a96a4b6466de5e9ff3e0f16e06a6a274009763c682e3f3dcb1b8bf4e4ba",
    "yugabytedb/yugabyte:2026.1.1.1-b2": "sha256:3926eedf0ff4b99426fbff533128ff16635ed5697a5cf086dde4fafec28e6f75",
    "zookeeper:3.9": "sha256:0601c90128c8031369f926c6c8e65700434ab2b1bb25718f86636202ca23c5d6",
}


def license_receipt() -> LicenseReceipt:
    """The dataset card's Apache-2.0 license at the pinned revision."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at="2026-12-24T15:40:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md",
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=["apache-2.0"],
                quoted_lines=["license: apache-2.0"],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def _pinned_image(reference: str) -> str:
    reference = reference.strip()
    reference = IMAGE_REWRITES.get(reference, reference)
    if PINNED_IMAGE.fullmatch(reference):
        return reference
    digest = IMAGE_DIGESTS.get(reference)
    if digest is None:
        raise UnsupportedHarborFeature(f"image {reference!r} has no recorded TerminalHorizon digest")
    return f"{reference}@{digest}"


def _sanitize_environment(value: Any) -> dict[str, str]:
    if isinstance(value, list):
        entries = {}
        for item in value:
            if not isinstance(item, str) or "=" not in item:
                continue
            key, entry_value = item.split("=", 1)
            entries[key] = entry_value
        value = entries
    if not isinstance(value, dict):
        return {}
    sanitized: dict[str, str] = {}
    for key, item in value.items():
        if isinstance(item, bool) or not isinstance(item, str | int | float):
            continue
        text = str(item)
        if _WHOLE_TEMPLATE.fullmatch(text):
            sanitized[str(key)] = text
        elif "$" in text.replace("$$", ""):
            continue
        else:
            sanitized[str(key)] = text.replace("$$", "$")
    return sanitized


def _sanitize_healthcheck(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    test = value.get("test")
    if isinstance(test, str):
        arguments = [test]
        if "${" in test:
            return None
    elif isinstance(test, list) and test and test[0] in {"CMD", "CMD-SHELL"}:
        arguments = [str(item) for item in test[1:]]
        if any("${" in item for item in arguments):
            return None
    else:
        return None
    for key in ("interval", "timeout", "start_period"):
        raw = value.get(key)
        if raw is not None and (not isinstance(raw, str) or _DURATION.fullmatch(raw) is None):
            return None
    retries = value.get("retries", 3)
    if not isinstance(retries, int) or retries <= 0:
        return None
    return value


def _sanitize_argv(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        if not value.strip() or "${" in value:
            return None
        return value
    if isinstance(value, list):
        if not value or any("${" in str(item) for item in value):
            return None
        return value
    return None


def _local_main_image(services: dict[str, Any]) -> str | None:
    main = services.get(MAIN_SERVICE)
    if not isinstance(main, dict):
        return None
    image = main.get("image")
    if isinstance(image, str) and image not in {"${MAIN_IMAGE_NAME}"}:
        if not PINNED_IMAGE.fullmatch(image):
            return image
    return None


def _normalize_sidecar(
    service: dict[str, Any],
    environment_dir: Path,
    *,
    main_image: str | None,
    seen_ports: set[str],
) -> dict[str, Any] | None:
    normalized: dict[str, Any] = {}
    if service.get("working_dir") is not None:
        normalized["working_dir"] = service["working_dir"]
    environment = _sanitize_environment(service.get("environment"))
    if environment:
        normalized["environment"] = environment
    command = _sanitize_argv(service.get("command"))
    if command is not None:
        normalized["command"] = command
    entrypoint = _sanitize_argv(service.get("entrypoint"))
    if entrypoint is not None:
        normalized["entrypoint"] = entrypoint
    healthcheck = _sanitize_healthcheck(service.get("healthcheck"))
    if healthcheck is not None:
        normalized["healthcheck"] = healthcheck
    expose = []
    for port in service.get("expose") or []:
        text = str(port)
        if not text.isdecimal() or not 0 < int(text) < 65536:
            continue
        if text in seen_ports:
            continue
        seen_ports.add(text)
        expose.append(text)
    if expose:
        normalized["expose"] = expose
    build = service.get("build")
    if build is not None:
        if isinstance(build, str):
            context, dockerfile = (build or "."), DOCKERFILE
        elif isinstance(build, dict):
            context = str(build.get("context") or ".")
            dockerfile = str(build.get("dockerfile") or DOCKERFILE)
        else:
            context, dockerfile = ".", DOCKERFILE
        context = context.replace("${CONTEXT_DIR}", ".")
        context = posixpath.normpath(context)
        if dockerfile != DOCKERFILE:
            directory = posixpath.dirname(dockerfile)
            if directory:
                context = posixpath.normpath(posixpath.join(context, directory))
                dockerfile = DOCKERFILE
            else:
                build = None
        if build is not None:
            candidate = (environment_dir / context / dockerfile).resolve()
            if candidate.is_relative_to(environment_dir.resolve()) and candidate.is_file():
                normalized["build"] = {"context": context, "dockerfile": DOCKERFILE}
                return normalized
    image = service.get("image")
    if image:
        text = str(image).strip()
        if main_image is not None and text == main_image:
            if (environment_dir / DOCKERFILE).is_file():
                normalized["build"] = {"context": ".", "dockerfile": DOCKERFILE}
                return normalized
        if text.startswith("${"):
            return None
        rewritten = IMAGE_REWRITES.get(text, text)
        if not PINNED_IMAGE.fullmatch(rewritten) and rewritten not in IMAGE_DIGESTS:
            return None
        normalized["image"] = _pinned_image(rewritten)
        return normalized
    return None


def _normalize_compose(environment_dir: Path) -> list[Path]:
    """Rewrite the package's Compose file and return the sidecar Dockerfiles it builds."""
    compose_paths = [environment_dir / name for name in COMPOSE_FILENAMES if (environment_dir / name).is_file()]
    if not compose_paths:
        return []
    compose_path = compose_paths[0]
    for duplicate in compose_paths[1:]:
        duplicate.unlink()
    text = compose_path.read_text(encoding="utf-8")
    try:
        document = yaml.safe_load(text) or {}
    except yaml.YAMLError:
        repaired = re.sub(r"(,\s*)(:[A-Za-z0-9_.-]+)", r"\1'\2'", text)
        try:
            document = yaml.safe_load(repaired) or {}
        except yaml.YAMLError as error:
            raise UnsupportedHarborFeature(f"malformed Compose file: {error}") from error
    if not isinstance(document, dict):
        raise UnsupportedHarborFeature("Compose file is not a mapping")
    services = document.get("services")
    if not isinstance(services, dict):
        services = {}
    if any(name != MAIN_SERVICE for name in services):
        raise UnsupportedHarborFeature("compose_sidecar_services")
    main_image = _local_main_image(services)
    sidecars: dict[str, Any] = {}
    built_dockerfiles: list[Path] = []
    seen_ports: set[str] = set()
    for name, service in services.items():
        if name == MAIN_SERVICE or not isinstance(service, dict):
            continue
        normalized = _normalize_sidecar(
            service,
            environment_dir,
            main_image=main_image,
            seen_ports=seen_ports,
        )
        if normalized is None:
            continue
        sidecars[name] = normalized
        if "build" in normalized:
            build = normalized["build"]
            built_dockerfiles.append(environment_dir / build["context"] / build["dockerfile"])
    normalized_services: dict[str, Any] = {}
    main = services.get(MAIN_SERVICE)
    if isinstance(main, dict):
        main_normalized: dict[str, Any] = {}
        environment = _sanitize_environment(main.get("environment"))
        if environment:
            main_normalized["environment"] = environment
        if main.get("working_dir") is not None:
            main_normalized["working_dir"] = main["working_dir"]
        if main.get("network_mode") == "none" and not sidecars:
            main_normalized["network_mode"] = "none"
        normalized_services[MAIN_SERVICE] = main_normalized
    normalized_services.update(sidecars)
    compose_path.write_text(
        yaml.safe_dump({"services": normalized_services}, sort_keys=False),
        encoding="utf-8",
    )
    return built_dockerfiles


def _unsupported_base_image(text: str) -> str | None:
    for match in re.finditer(r"^\s*FROM\s+(\S+)", text, re.IGNORECASE | re.MULTILINE):
        reference = match.group(1)
        if reference.split("@", 1)[0].startswith(DAEMON_START_UNSUPPORTED_BASES):
            return reference
    return None


def _adapt_dockerfile_text(text: str) -> str:
    text = text.replace(f"FROM {PHAIDRA_FROM}", f"FROM {PHAIDRA_PUBLIC_BASE}")
    if "FROM opensearchproject/opensearch:" in text:
        text = text.replace("yum install -y tmux", "yum install -y util-linux tmux")
    if "./configure PETSC_ARCH=" in text:
        text = text.replace("./configure PETSC_ARCH=", "./configure --with-make-np=8 PETSC_ARCH=")
    text = re.sub(r"\btar\s+(-[A-Za-z]*[xX][A-Za-z]*)", r"tar --no-same-owner \1", text)

    def replace_minio(match: re.Match[str]) -> str:
        component, version, destination = match.groups()
        base = "client" if component == "mc" else "server"
        binary = "mc" if component == "mc" else "minio"
        url = f"https://dl.min.io/{base}/{binary}/release/linux-amd64/archive/{binary}.{version}"
        return f"RUN curl -fsSL -o {destination} {url} && chmod 0755 {destination}"

    return MINIO_COPY.sub(replace_minio, text)


def _prepare_package(directory: Path) -> None:
    environment_dir = directory / "environment"
    dockerfile = environment_dir / DOCKERFILE
    if dockerfile.is_file():
        raw = dockerfile.read_text(encoding="utf-8")
        unsupported = _unsupported_base_image(raw)
        if unsupported is not None:
            raise UnsupportedHarborFeature(f"unsupported_base_image:{unsupported.split('@', 1)[0]}")
        text = _adapt_dockerfile_text(raw)
        text = text.rstrip("\n") + "\nUSER root\n"
        dockerfile.write_text(pin_dockerfile(text, pinner(IMAGE_DIGESTS)), encoding="utf-8")
    for sidecar_dockerfile in _normalize_compose(environment_dir):
        if sidecar_dockerfile.is_file():
            text = _adapt_dockerfile_text(sidecar_dockerfile.read_text(encoding="utf-8"))
            sidecar_dockerfile.write_text(pin_dockerfile(text, pinner(IMAGE_DIGESTS)), encoding="utf-8")


def read_shard(path: StoragePath, _context: ConversionContext) -> Iterator[dict[str, Any]]:
    """One row per package directory of one shard, carrying its name and reproducible archive bytes.

    A directory without ``task.toml`` still becomes a row, so the importer rejects it rather than the
    reader dropping it silently.
    """
    with TemporaryDirectory(prefix="terminalhorizon-shard-") as root:
        scratch = Path(root)
        for directory in staged_package_dirs(path, scratch, depth=0, materialize_symlinks=True):
            archive = package_archive(directory)
            shutil.rmtree(directory)
            yield {"name": directory.name, "archive": archive}


def convert(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    """Lower a package onto its pinned public base and setup overlay after preparing its files.

    Packages whose Dockerfile copies from an external image stage keep their pinned build context.
    """
    result = harbor_cohorts.convert_package_with_shared_bases(
        row,
        _context,
        prepare=_prepare_package,
        external_image_copy=ExternalImageCopy.KEEP_PINNED_BUILD,
        runtime_shape=RuntimeShape.SINGLE_CONTAINER,
        normalize_resources=False,
        fold_setup_commands=True,
    )
    if isinstance(result, TaskSpec):
        environment = result.environment_requirements.model_copy(
            update={
                "cpus": RUNTIME_CPUS,
                "memory_mb": RUNTIME_MEMORY_MB,
                "storage_mb": RUNTIME_STORAGE_MB,
            }
        )
        result = result.model_copy(update={"environment_requirements": environment})
    return result


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.SHUNZOU05,
                upstream_dataset=DATASET,
                upstream_name="TerminalHorizon Environments",
                subset=SUBSET,
                build_path="TerminalHorizon Harbor package intake",
                family="terminal",
                tags=("agentic", "harbor", "terminal", "license:apache-2.0"),
                task_format=TaskFormat.HARBOR,
                license_receipt=license_receipt(),
                notes=(
                    "1,535 Harbor task packages from the eight data/tasks-*.tar.gz shards, each lowered with "
                    "its own instruction, environment, verifier and solution. Dockerfile environments replay "
                    "on their digest-pinned public bases with a per-task setup overlay and are normalized to "
                    "the single-container Shellbox admission shape; Compose service images are pinned to "
                    "recorded digests before sidecars are reduced to that shape."
                ),
            ),
            config=CurationRecipe(
                name="terminalhorizon-environments-train",
                source=HfSource(
                    REPO,
                    REVISION,
                    ("data/tasks-*.tar.gz",),
                    SourceFormat.GENERATED,
                    read=read_shard,
                ),
                convert=convert,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                web_hosts=REGISTRY_HOSTS,
            ),
        )
    ]
