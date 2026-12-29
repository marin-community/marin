# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Each released repository's own test command and the timeout the source validated it under.

The tables restate the ``MAP_REPOSITORY_TO_DIRECTORY`` registry of ``swesmith/profiles/golang.py`` and
``swesmith/profiles/java.py`` in SWE-bench/SWE-smith at
``9b74ac08118a85c39c356802f7961893af73e07f``, keyed by ``owner/repository@commit`` as the release's
``repo`` field spells it. Each entry keeps the command line the source validated the repository's suite
with. The command's trailing ``; find ... TEST-*.xml ...`` collector is dropped because verifyit globs
the reports itself. A Gradle command keeps the source's trailing ``|| true``; a Maven command carries
none and exits 1 when its suite fails, which the junit mode accepts while it grades the reports.
"""

from dataclasses import dataclass

GO_TEST = "go test -v ./..."
GO_TIMEOUT = 90.0
GO_SLOW_TIMEOUT = 120.0
SUREFIRE_FLAGS = "-B -T 1C -Dsurefire.useFile=false -Dsurefire.printSummary=true -Dsurefire.reportFormat=plain"
MAVEN = f"mvn test {SUREFIRE_FLAGS}"
MAVEN_WRAPPER = f"./mvnw test {SUREFIRE_FLAGS}"
MAVEN_TIMEOUT = 400.0
GRADLE_TIMEOUT = 300.0
JAVA_DEFAULT_TIMEOUT = 90.0
"""The release's default suite timeout, which a Java repository without an override keeps."""
GRADLE_FLAGS = "--rerun-tasks --continue --no-daemon --console=plain || true"
GRADLE = "./gradlew test " + GRADLE_FLAGS
JUNIT_REPORT = "**/TEST-*.xml"
"""Surefire, Gradle and Ant all write ``TEST-<class>.xml`` under their build directory."""
BAZEL_REPORT = "bazel-testlogs/**/test.xml"
BAZEL_REPOSITORIES = frozenset({"bazelbuild/bazel@08e077e7"})
"""The one released Java repository whose Bazel ``test.xml`` reports replace the Surefire reports."""


@dataclass(frozen=True)
class TestProfile:
    """A released repository's suite command and the timeout the source validated it under."""

    command: str
    timeout: float


def gradle(tasks: str) -> str:
    """A ``./gradlew`` command with the release's flags, which every Gradle repository used."""
    return f"./gradlew {tasks} {GRADLE_FLAGS}"


def repository_key(repo: str) -> str:
    """``swesmith/Anuken__Mindustry.2ad41a90`` to the tables' ``anuken/mindustry@2ad41a90``."""
    name = repo.partition("/")[2]
    mirror, _, short = name.rpartition(".")
    owner, _, repository = mirror.partition("__")
    return f"{owner}/{repository}@{short}".lower()


GO_SLOW_REPOSITORIES = frozenset(
    (
        "blevesearch/bleve@f2876b5e",
        "nats-io/nats-server@2ee2e24c",
    )
)
"""The two released Go repositories whose suite the source ran with a longer timeout."""
GO_REPOSITORIES = (
    "akrylysov/pogreb@76e9512d",
    "allegro/bigcache@5aa251c4",
    "antchfx/xpath@8d50c252",
    "antonmedv/fx@1ab8a99b",
    "ariga/atlas@1afaaba2",
    "arp242/goatcounter@854b1dd2",
    "bits-and-blooms/bitset@167865a2",
    "bluele/gcache@d8b7e051",
    "bojanz/address@ec203a4f",
    "bytedance/sonic@de4f017f",
    "c-bata/go-prompt@82a91227",
    "caarlos0/env@56a09d29",
    "caddyserver/caddy@77dd12cc",
    "charmbracelet/bubbletea@ca9473b2",
    "contentsquare/chproxy@a9364c8b",
    "couchbase/moss@bf10bab2",
    "cweill/gotests@16a93f6e",
    "deckarep/golang-set@9480c3eb",
    "denisenkom/go-mssqldb@103f0369",
    "derekparker/trie@4095f8e3",
    "dimfeld/httptreemux@53a6a099",
    "doug-martin/goqu@21b6e6d1",
    "emirpasic/gods@1d83d5ae",
    "fatedier/frp@61330d4d",
    "gin-gonic/gin@3c12d2a8",
    "go-chi/chi@23c395f8",
    "go-critic/go-critic@db2ec6f4",
    "go-gorm/gorm@1e8baf54",
    "go-gota/gota@f7054095",
    "go-ini/ini@b2f570e5",
    "go-sql-driver/mysql@76c00e35",
    "go-zoo/bone@31c3a0bb",
    "godror/godror@cc3b65ef",
    "golang/groupcache@2c02b820",
    "gookit/color@5a495618",
    "gosuri/uiprogress@484b9f69",
    "hamba/avro@ec06b38c",
    "hdt3213/godis@8a81b911",
    "hdt3213/rdb@087190b9",
    "hjson/hjson-go@f3219653",
    "hypermodeinc/ristretto@da570116",
    "incu6us/goimports-reviser@fb560c58",
    "jellydator/ttlcache@7145e12e",
    "jessevdk/go-flags@8eae68f0",
    "jf-tech/omniparser@d4371ab7",
    "joho/godotenv@3a7a1902",
    "julienschmidt/httprouter@48401801",
    "junegunn/fzf@976001e4",
    "kisielk/errcheck@dacab891",
    "krotik/eliasdb@88a1da66",
    "kyoh86/richgo@98af5f3a",
    "labstack/echo@98ca08e7",
    "ledisdb/ledisdb@d35789ec",
    "leekchan/accounting@2e091173",
    "lqs/sqlingo@ed36ef03",
    "masterminds/squirrel@1ded5784",
    "mattn/go-sqlite3@f76bae4b",
    "maypok86/otter@20ae57f9",
    "mgechev/revive@03e81029",
    "mibk/dupl@1bf052b6",
    "muesli/cache2go@518229cd",
    "nalgeon/redka@7c532df9",
    "nikepan/clickhouse-bulk@cdc261cb",
    "peterbourgon/diskv@25663860",
    "peterh/liner@58a15878",
    "plar/go-adaptive-radix-tree@63c2eff3",
    "presmihaylov/todocheck@f0fae9b5",
    "prest/prest@c54ddd30",
    "psampaz/go-mod-outdated@bb79367d",
    "qustavo/dotsql@5d06b890",
    "raviqqe/muffet@430e6937",
    "roaringbitmap/roaring@09c46a0a",
    "rosedblabs/rosedb@4af513fe",
    "skeema/skeema@defb0097",
    "spf13/afero@f5375068",
    "spf13/cobra@6dec1ae2",
    "spf13/pflag@1c62fb28",
    "tidwall/buntdb@3daff4e1",
    "tomarrell/wrapcheck@486d5bbe",
    "tylertreat/boomfilters@db654574",
    "vbauerster/mpb@d30b5606",
    "viccon/sturdyc@97fc006b",
    "victoriametrics/fastcache@b7ccf30b",
    "vingarcia/ksql@dadb4199",
    "workiva/go-datastructures@18d77378",
)
"""Every other released Go repository: one ``go test -v ./...`` suite under the default timeout."""
GO_PROFILES = {
    repository: TestProfile(GO_TEST, GO_SLOW_TIMEOUT if repository in GO_SLOW_REPOSITORIES else GO_TIMEOUT)
    for repository in (*GO_REPOSITORIES, *GO_SLOW_REPOSITORIES)
}

# The released Java repositories, whose commands differ per build tool.
JAVA_PROFILES = {
    "abel533/mapper@3aa82765": TestProfile(MAVEN, MAVEN_TIMEOUT),
    "alibaba/canal@c0619c42": TestProfile(
        "mvn test -B -T 1C -Dsurefire.useFile=false -Dsurefire.printSummary=true"
        " -Dsurefire.reportFormat=plain -Dgpg.skip",
        MAVEN_TIMEOUT,
    ),
    "alibaba/druid@933dee04": TestProfile(MAVEN, MAVEN_TIMEOUT),
    "alibaba/fastjson@c942c834": TestProfile(MAVEN, MAVEN_TIMEOUT),
    "alibaba/jvm-sandbox@c01c28ab": TestProfile(MAVEN, MAVEN_TIMEOUT),
    "alibaba/nacos@f39ce37f": TestProfile(MAVEN, MAVEN_TIMEOUT),
    "alibaba/otter@7544d051": TestProfile(
        "mvn test -B -T 1C -Dsurefire.useFile=false -Dsurefire.printSummary=true"
        " -Dsurefire.reportFormat=plain -Denv=release -Dmaven.test.skip=false",
        MAVEN_TIMEOUT,
    ),
    "alibaba/qlexpress@a632409f": TestProfile(MAVEN, MAVEN_TIMEOUT),
    "alibaba/sentinel@222670e6": TestProfile(MAVEN, MAVEN_TIMEOUT),
    "anuken/mindustry@2ad41a90": TestProfile(GRADLE, GRADLE_TIMEOUT),
    "apache/calcite@84e35baf": TestProfile(GRADLE, GRADLE_TIMEOUT),
    "apache/cassandra@7fe688b0": TestProfile(
        "ant test -Dtest.name=StorageServiceTest -Dtest.methods=testBinaryArchive || true",
        GRADLE_TIMEOUT,
    ),
    "apache/dubbo@a92d5d08": TestProfile(
        "./mvnw test -B -T 1C -Dsurefire.useFile=false -Dsurefire.printSummary=true"
        " -Dsurefire.reportFormat=plain -pl"
        " dubbo-common,dubbo-remoting,dubbo-rpc,dubbo-cluster,dubbo-registry,dubbo-config",
        MAVEN_TIMEOUT,
    ),
    "apache/flink-cdc@7d9e1c62": TestProfile(
        "mvn test -B -T 1C -Dsurefire.useFile=false -Dsurefire.printSummary=true"
        " -Dsurefire.reportFormat=plain -pl flink-cdc-common,flink-cdc-pipeline-model,flink-cdc-runtime",
        MAVEN_TIMEOUT,
    ),
    "apache/hadoop@7f2f7149": TestProfile(
        "mvn test -B -pl hadoop-common-project/hadoop-common"
        " -Dtest=TestConfiguration,TestCommonConfigurationKeys -Dsurefire.useFile=false"
        " -Dsurefire.printSummary=true -Dsurefire.reportFormat=plain",
        MAVEN_TIMEOUT,
    ),
    "apache/hbase@30c42a87": TestProfile(
        "mvn test -B -pl hbase-common -Dsurefire.useFile=false -Dsurefire.printSummary=true"
        " -Dsurefire.reportFormat=plain",
        MAVEN_TIMEOUT,
    ),
    "apache/iceberg@15485f55": TestProfile(GRADLE, GRADLE_TIMEOUT),
    "apache/incubator-kie-drools@fe6decc7": TestProfile(
        "mvn test -B -T 1C -Dsurefire.useFile=false -Dsurefire.printSummary=true"
        " -Dsurefire.reportFormat=plain -Denforcer.skip=true -pl drools-core,drools-compiler",
        MAVEN_TIMEOUT,
    ),
    "apache/iotdb@36dadf5d": TestProfile(
        "mvn test -B -T 1C -Dsurefire.useFile=false -Dsurefire.printSummary=true"
        " -Dsurefire.reportFormat=plain -pl iotdb-core/node-commons",
        MAVEN_TIMEOUT,
    ),
    "apache/jmeter@b1843c2a": TestProfile(GRADLE, GRADLE_TIMEOUT),
    "apache/nifi@ab050e0c": TestProfile(
        "./mvnw test -B -T 1C -Dsurefire.useFile=false -Dsurefire.printSummary=true"
        " -Dsurefire.reportFormat=plain -pl nifi-commons/nifi-utils",
        MAVEN_TIMEOUT,
    ),
    "apache/pulsar@c51346fa": TestProfile(
        "mvn test -B -T 1C -Dsurefire.useFile=false -Dsurefire.printSummary=true"
        " -Dsurefire.reportFormat=plain -pl pulsar-common",
        MAVEN_TIMEOUT,
    ),
    "apache/rocketmq@9ad4a1b9": TestProfile(
        "mvn test -B -pl common,namesrv,srvutil -Dsurefire.useFile=false -Dsurefire.printSummary=true"
        " -Dsurefire.reportFormat=plain",
        MAVEN_TIMEOUT,
    ),
    "apache/seatunnel@ed021460": TestProfile(
        "mvn test -B -pl seatunnel-common,seatunnel-api -T 1C -Dsurefire.useFile=false"
        " -Dsurefire.printSummary=true -Dsurefire.reportFormat=plain",
        MAVEN_TIMEOUT,
    ),
    "apache/shardingsphere@ecf76ffc": TestProfile(
        "mvn test -B -Dsurefire.useFile=false -Dsurefire.printSummary=true -Dsurefire.reportFormat=plain -pl"
        " infra/common",
        MAVEN_TIMEOUT,
    ),
    "apache/shenyu@74954fa2": TestProfile(MAVEN, MAVEN_TIMEOUT),
    "apache/storm@4bc158f0": TestProfile(
        "mvn test -B -T 1C -Dsurefire.useFile=false -Dsurefire.printSummary=true"
        " -Dsurefire.reportFormat=plain -pl storm-client -Dlicense.skip=true -Dcheckstyle.skip -Drat.skip=true",
        MAVEN_TIMEOUT,
    ),
    "asynchttpclient/async-http-client@ae59f51f": TestProfile(MAVEN, MAVEN_TIMEOUT),
    "baomidou/dynamic-datasource@1d7f40ec": TestProfile(GRADLE, GRADLE_TIMEOUT),
    "baomidou/mybatis-plus@9c06ccaf": TestProfile(GRADLE, GRADLE_TIMEOUT),
    "bazelbuild/bazel@08e077e7": TestProfile(
        "bazel test //src/test/java/com/google/devtools/build/lib/util:UtilTests --test_output=all"
        " --noshow_progress --show_result=10 --test_summary=detailed || true",
        GRADLE_TIMEOUT,
    ),
    "bisq-network/bisq@f2fe13d0": TestProfile(
        "./gradlew test --rerun-tasks --continue --no-daemon --console=plain"
        " -Dorg.gradle.dependency.verification=off || true",
        GRADLE_TIMEOUT,
    ),
    "brettwooldridge/hikaricp@bba167f0": TestProfile(
        "mvn test -Ddocker.skip=true -B -T 1C -Dsurefire.useFile=false -Dsurefire.printSummary=true"
        " -Dsurefire.reportFormat=plain",
        MAVEN_TIMEOUT,
    ),
    "brianfrankcooper/ycsb@6d0fbba2": TestProfile(
        "mvn test -B -T 1C -Dsurefire.useFile=false -Dsurefire.printSummary=true"
        " -Dsurefire.reportFormat=plain -pl core",
        MAVEN_TIMEOUT,
    ),
    "btraceio/btrace@3ba0198d": TestProfile(GRADLE, GRADLE_TIMEOUT),
    "changmingxie/tcc-transaction@874cb910": TestProfile(MAVEN, MAVEN_TIMEOUT),
    "chinabugotech/hutool@44836454": TestProfile(MAVEN, MAVEN_TIMEOUT),
    "col-e/recaf@2a93d630": TestProfile(gradle(":recaf-core:test"), GRADLE_TIMEOUT),
    "coobird/thumbnailator@068d36e3": TestProfile(MAVEN, MAVEN_TIMEOUT),
    "dianping/cat@e815e74d": TestProfile(MAVEN, MAVEN_TIMEOUT),
    "diffplug/spotless@8e776ec8": TestProfile(gradle(":lib:test :testlib:test"), GRADLE_TIMEOUT),
    "dropwizard/dropwizard@e01f4694": TestProfile(MAVEN_WRAPPER, MAVEN_TIMEOUT),
    "dropwizard/metrics@968f367a": TestProfile(MAVEN_WRAPPER, MAVEN_TIMEOUT),
    "flowable/flowable-engine@1d9f04bc": TestProfile(
        "mvn test -B -pl modules/flowable-bpmn-model -Dsurefire.useFile=false -Dsurefire.printSummary=true"
        " -Dsurefire.reportFormat=plain",
        MAVEN_TIMEOUT,
    ),
    "gephi/gephi@8f9b9faa": TestProfile(
        "mvn test -B -T 1C -Dsurefire.useFile=false -Dsurefire.printSummary=true"
        " -Dsurefire.reportFormat=plain -PenableTests",
        MAVEN_TIMEOUT,
    ),
    "google/google-java-format@737b0032": TestProfile(MAVEN, MAVEN_TIMEOUT),
    "google/gson@dd2fe59c": TestProfile(MAVEN, JAVA_DEFAULT_TIMEOUT),
    "google/guava@0bf87046": TestProfile(
        "./mvnw test -B -pl guava-tests -Dsurefire.useFile=false -Dsurefire.printSummary=true"
        " -Dsurefire.reportFormat=plain",
        MAVEN_TIMEOUT,
    ),
    "google/guice@6682b69d": TestProfile(MAVEN, MAVEN_TIMEOUT),
    "google/tsunami-security-scanner@cf018549": TestProfile(
        "gradle test --continue --no-daemon --console=plain || true",
        GRADLE_TIMEOUT,
    ),
    "hibernate/hibernate-orm@8cc56928": TestProfile(gradle(":hibernate-core:test"), GRADLE_TIMEOUT),
    "hmcl-dev/hmcl@79a1c3af": TestProfile(GRADLE, GRADLE_TIMEOUT),
    "hs-web/hsweb-framework@8c23cc95": TestProfile(MAVEN_WRAPPER, MAVEN_TIMEOUT),
    "huanghaibin-dev/calendarview@f5479ea3": TestProfile(
        "gradle test --rerun-tasks --continue --no-daemon --console=plain || true",
        GRADLE_TIMEOUT,
    ),
    "ibotpeaches/apktool@1981d35b": TestProfile(GRADLE, GRADLE_TIMEOUT),
    "infinilabs/analysis-ik@9b820257": TestProfile(MAVEN, MAVEN_TIMEOUT),
    "jankotek/mapdb@8721c0e8": TestProfile(GRADLE, GRADLE_TIMEOUT),
    "jetlinks/jetlinks-community@858dab55": TestProfile(MAVEN_WRAPPER, MAVEN_TIMEOUT),
    "joelittlejohn/jsonschema2pojo@8c90ed48": TestProfile(MAVEN, MAVEN_TIMEOUT),
    "journeyapps/zxing-android-embedded@d09b7c76": TestProfile(gradle(":zxing-android-embedded:test"), GRADLE_TIMEOUT),
    "json-path/jsonpath@b6c60b3d": TestProfile(GRADLE, GRADLE_TIMEOUT),
    "justauth/justauth@694bbf1b": TestProfile(MAVEN, MAVEN_TIMEOUT),
    "keycloak/keycloak@051fcab5": TestProfile(
        "./mvnw test -B -pl core -T 1C -Dsurefire.useFile=false -Dsurefire.printSummary=true"
        " -Dsurefire.reportFormat=plain",
        MAVEN_TIMEOUT,
    ),
    "killbill/killbill@f7d48b59": TestProfile(MAVEN, MAVEN_TIMEOUT),
    "killme2008/aviatorscript@231198d3": TestProfile(MAVEN, MAVEN_TIMEOUT),
    "langchain4j/langchain4j@82b882d8": TestProfile(
        "./mvnw test -B -T 1C -Dsurefire.useFile=false -Dsurefire.printSummary=true"
        " -Dsurefire.reportFormat=plain -pl langchain4j-core,langchain4j-open-ai,langchain4j",
        MAVEN_TIMEOUT,
    ),
    "lfdt-web3j/web3j@37d9bc9b": TestProfile(GRADLE, GRADLE_TIMEOUT),
    "lmax-exchange/disruptor@c871ca49": TestProfile(GRADLE, GRADLE_TIMEOUT),
    "mik3y/usb-serial-for-android@a8b9ecc7": TestProfile(GRADLE, GRADLE_TIMEOUT),
    "mybatis/generator@c8cd0c8e": TestProfile(MAVEN_WRAPPER, MAVEN_TIMEOUT),
    "mybatis/mybatis-3@59a0bcab": TestProfile(MAVEN_WRAPPER, MAVEN_TIMEOUT),
    "mycatapache/mycat-server@243539fb": TestProfile(MAVEN, MAVEN_TIMEOUT),
    "netflix/eureka@459fcf59": TestProfile(GRADLE, GRADLE_TIMEOUT),
    "osmandapp/osmand@14a13bbc": TestProfile(
        "./gradlew :OsmAnd-java:test --rerun-tasks --continue --no-daemon --console=plain --tests"
        " 'net.osmand.ReShaperTest' --tests 'net.osmand.util.GeoPointParserUtilTest' --tests"
        " 'net.osmand.util.GeoPolylineParserUtilTest' --tests 'net.osmand.util.ParseLengthTest' || true",
        GRADLE_TIMEOUT,
    ),
    "pagehelper-org/mybatis-pagehelper@b4212c4d": TestProfile(MAVEN, MAVEN_TIMEOUT),
    "papermc/paper@81b91224": TestProfile(GRADLE, GRADLE_TIMEOUT),
    "philjay/mpandroidchart@9c7275a0": TestProfile(GRADLE, GRADLE_TIMEOUT),
    "plantuml/plantuml@783ae241": TestProfile(GRADLE, GRADLE_TIMEOUT),
    "qiurunze123/miaosha@e5801765": TestProfile(
        "mvn test -B -T 1C -Dsurefire.useFile=false -Dsurefire.printSummary=true"
        " -Dsurefire.reportFormat=plain -Dspring-boot.repackage.skip=true -pl"
        " miaosha-order/miaosha-order-provider,miaosha-rpc/dubbo-api -am",
        MAVEN_TIMEOUT,
    ),
    "quarkusio/quarkus@99a220ef": TestProfile(
        "mvn test -B -pl independent-projects/arc/runtime -Dsurefire.useFile=false"
        " -Dsurefire.printSummary=true -Dsurefire.reportFormat=plain",
        MAVEN_TIMEOUT,
    ),
    "questdb/questdb@773dd8bf": TestProfile(
        "mvn test -B -pl core -T 1C -Dsurefire.useFile=false -Dsurefire.printSummary=true"
        " -Dsurefire.reportFormat=plain"
        " -Dtest=io.questdb.test.std.FilesTest,io.questdb.test.std.IntHashSetTest",
        MAVEN_TIMEOUT,
    ),
    "raphw/byte-buddy@9689261b": TestProfile(MAVEN_WRAPPER, MAVEN_TIMEOUT),
    "reactivex/rxandroid@d7bd9b74": TestProfile(gradle(":rxandroid:test"), GRADLE_TIMEOUT),
    "reactor/reactor-core@2198701c": TestProfile(GRADLE, GRADLE_TIMEOUT),
    "redis/jedis@52483b82": TestProfile(MAVEN, MAVEN_TIMEOUT),
    "redis/lettuce@fa5433c2": TestProfile(MAVEN, MAVEN_TIMEOUT),
    "remkop/picocli@121646e4": TestProfile(GRADLE, GRADLE_TIMEOUT),
    "rest-assured/rest-assured@a67ed7ac": TestProfile(MAVEN, MAVEN_TIMEOUT),
    "rubenlagus/telegrambots@082d9846": TestProfile(
        "./mvnw test -B -T 1C -Dsurefire.useFile=false -Dsurefire.printSummary=true"
        " -Dsurefire.reportFormat=plain -Dgpg.skip",
        MAVEN_TIMEOUT,
    ),
    "runelite/runelite@6e2d0b20": TestProfile(GRADLE, GRADLE_TIMEOUT),
    "scwang90/smartrefreshlayout@224db48f": TestProfile(gradle(":refresh-layout-kernel:test"), GRADLE_TIMEOUT),
    "signalapp/signal-server@065e7302": TestProfile(MAVEN_WRAPPER, MAVEN_TIMEOUT),
    "skylot/jadx@331c4aaa": TestProfile(
        "./gradlew :jadx-core:test --tests jadx.core.utils.TypeUtilsTest --rerun-tasks --continue"
        ' -Dorg.gradle.jvmargs="-Xmx1024m" --no-daemon --console=plain || true',
        GRADLE_TIMEOUT,
    ),
    "socketio/socket.io-client-java@eb438de0": TestProfile(
        "mvn test -B -T 1C -Dsurefire.useFile=false -Dsurefire.printSummary=true"
        " -Dsurefire.reportFormat=plain -Dgpg.skip",
        MAVEN_TIMEOUT,
    ),
    "spring-projects/spring-authorization-server@7d72f556": TestProfile(GRADLE, GRADLE_TIMEOUT),
    "spring-projects/spring-boot@f73a809c": TestProfile(gradle(":core:spring-boot:test"), GRADLE_TIMEOUT),
    "square/javapoet@b9017a95": TestProfile(MAVEN, MAVEN_TIMEOUT),
    "stanfordnlp/corenlp@1b7edd19": TestProfile(MAVEN, MAVEN_TIMEOUT),
    "strimzi/strimzi-kafka-operator@2d31a2b6": TestProfile(MAVEN, MAVEN_TIMEOUT),
    "traccar/traccar@dc1dfe15": TestProfile(GRADLE, GRADLE_TIMEOUT),
    "weibocom/motan@4c18b71e": TestProfile(MAVEN, MAVEN_TIMEOUT),
    "yokeyword/fragmentation@0394930a": TestProfile(GRADLE, GRADLE_TIMEOUT),
    "youlookwhat/cloudreader@f5b9e67e": TestProfile(GRADLE, GRADLE_TIMEOUT),
    "zcshou/gogogo@de0d5961": TestProfile(gradle("testDebugUnitTest"), GRADLE_TIMEOUT),
    "zhongfucheng3y/austin@4c921ea0": TestProfile(
        "mvn test -B -T 1C -Dsurefire.useFile=false -Dsurefire.printSummary=true"
        " -Dsurefire.reportFormat=plain -pl '!austin-data-house'",
        MAVEN_TIMEOUT,
    ),
    "zxing/zxing@50799640": TestProfile(MAVEN, MAVEN_TIMEOUT),
}
