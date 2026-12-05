# forge-connector

Java 17+ command-line workers that the Python packages run against the sibling
MTG Forge checkout (`../forge`): card-script conversion, sealed pool
generation, self-play match workers, draft workers and scorer playtests. The
`forge-connector/CLAUDE.md` lists each main class and the command that spawns
it, and the "Corpus file formats" sections of `src/sealed/CLAUDE.md` and
`src/draft/CLAUDE.md` are the contract for everything the workers write.

## Build

Forge must be installed into the local Maven repository first
(`mvn install -DskipTests` in `../forge`). Then:

```bash
cd forge-connector
mvn install -DskipTests
```

The fat JAR the Python side runs is
`target/forge-connector-1.0.0-SNAPSHOT-jar-with-dependencies.jar`.

## Tests

`mvn install` runs the unit tests, including those that need an initialised
Forge environment. Tests that play a whole match or draft are tagged
`integration` and run with `mvn test -Pintegration`.
