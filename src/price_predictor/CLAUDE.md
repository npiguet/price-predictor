# `price_predictor` — the price prediction system

Entry point: `python -m price_predictor <subcommand>` (the package `infrastructure/command_line/`, whose interface is `main`, `build_parser` and `RUN_MANIFESTS`). The terms this file uses are defined in `GLOSSARY.md` beside it, or, for those shared with other packages, in the root `GLOSSARY.md`.

The three card commands (`convert`, `check-convert`, `vocabulary`) are here; the code they run is in `cards` and `forge_runner`. It imports `run_files`, `cards` and `forge_runner`; only `sealed` imports from it, for the price encoder and the MTGJSON prices.

```
domain/          card_name_resolver, price_model
application/     priced_cards            converted cards joined to their prices and printing data
                 price_metrics           error metrics of predicted prices
                 feature_engineering     the sklearn model's features
                 sklearn_model           train, evaluate and predict with the sklearn model
                 price_transformer/      train, evaluate and predict with the price transformer
infrastructure/  mtgjson_loader          prices and printing data from the MTGJSON dumps
                 sklearn_model_files     {timestamp}.joblib + latest.joblib
                 price_transformer/      the network, its .pt files, its training inputs
                 prediction_service      the REST service
                 command_line/           the commands and their run manifests
```

`tests/unit/price_predictor/test_boundaries.py` holds each entry's interface.

A saved sklearn model pickles its `FeatureEngineering` by class path, so `price_predictor.application.feature_engineering.FeatureEngineering` keeps its module and name: moving it makes every saved `.joblib` unloadable.

Subcommands:
- **`convert`** — runs the Java `ConvertMain` to turn Forge card scripts (`../forge/forge-gui/res/cardsfolder/`) into converted cards under `--output-path`, one file per card: header lines, then ability lines, one block per face. Forge's token scripts (`../forge/forge-gui/res/tokenscripts/`) are converted by the same run into `--tokens-output-path`. Beside each converted card it writes a `<name>.provenance.json` provenance sidecar, which the effects package reads; the format is in `src/effects/docs/text-encoding.md` § Provenance sidecars. A card's text and sidecar are written together or not at all. An output tree that already holds converted files is refused, so a script that fails or was deleted cannot keep an earlier conversion's pair; `--replace` sweeps the converted files out of both trees first (`ConvertedTrees`), after the Forge hook is probed, pair by pair with the sidecar first. A `.txt` counts as converted only beside its sidecar, so `check-convert`'s `check_report.txt` and `run.json` are neither swept nor make a tree occupied. The run exits non-zero when any script failed. Its `run.json` entry records the conversion as `conversion`: `{"forge_commit", "forge_dirty", "script_digest", "sidecar_digest", "connector_digest"}` (the full HEAD of the Forge checkout holding `--cards-path` read before the JVM starts, whether it had uncommitted changes to tracked files, `script_digest` over the scripts of `--cards-path` and `--tokens-path`, read before the JVM starts and again after it ends, `sidecar_digest` over both trees, `connector_digest` over the connector JAR's key-code classes; a card path and a token path in two checkouts are refused before the trees are touched, exit 2) once the run finished whole, `null` when it may have changed the trees without finishing or its scripts changed while it ran (exit 1), and nothing when `ConvertMain` refused before touching them (exit 2). Every collecting command reads it from the tree it is given and refuses a conversion without `script_digest`, card scripts in the workers' Forge checkout whose digest differs from it, and, when the conversion records a `connector_digest`, a connector whose key code differs (a conversion without one is not compared on it); the Forge commit is provenance and takes part in no check (`src/effects/docs/collection-runs.md` § The conversion the keys join against); the top-level `commits` is no substitute, being the run's first command's, short, and dirty for either checkout.
- **`check-convert`** — the conversion check: scores each converted card's converted ability text, with its text line, against the Oracle text in its Forge card script by word-bag similarity, and lists the cards below `--threshold`.
- **`vocabulary`** — builds the vocabulary from the converted-card corpus into `vocab.txt` in `--output-dir`. **Required before training or running the price transformer**, and read by every package that tokenizes converted cards. Also seeds set-code fragments from `AllPrintings.json` when available.
- **`train sklearn`** — trains the sklearn model (a `GradientBoostingRegressor`) on the log of the card price over eight feature groups: mana cost, card types, supertypes, keywords, power and toughness, layout, printing data, and TF-IDF word frequencies of the converted ability text. Saves `{timestamp}.joblib` + `latest.joblib`.
- **`train transformer`** — trains the price transformer (tunable `--d-model/--n-layers/--n-heads/--ff-dim`) on tokenized converted cards, with printing data beside the tokens. It targets the shifted-log price (`--log-offset`), oversamples by sampling bucket (`--sampler-exponent`), and keeps the epoch with the lowest loss on the validation set.
- **`predict {sklearn,transformer}`** — reads a converted card (from `--file` or inline `--card`) and prints JSON with `predicted_price_eur` + `model_version`, the training run's timestamp as the model file records it. Looks up the card's printing data by canonical name. For a hypothetical card, the price transformer uses default printing data, while the sklearn model gets no printing data at all, so its printing-data columns are zero.
- **`evaluate {sklearn,transformer}`** — scores a model on the validation set: mean absolute error, median percentage error, median log error and top-20 overlap. The transformer adds a breakdown by reporting bucket, with the signed log error.
- **`serve`** — FastAPI + uvicorn REST service exposing `POST /api/v1/predict`. Loads the sklearn model (required), the price transformer (optional, graceful degradation), the tokenizer and the MTGJSON printing data. Accepts a converted card as `text/plain` and returns a prediction from every model it loaded.

The two price models have **different input contracts**:
- the sklearn model takes a parsed `Card` and runs it through `FeatureEngineering` to produce its feature vector;
- the price transformer takes the converted card's text, tokenizes it with the vocabulary, and receives `PrintingData` beside the tokens, never inside the text.

Prices are learned in log space and turned back into euros at inference, because the skew of the euro price distribution would otherwise let a handful of expensive cards dominate the loss. The sklearn model uses the plain log of the card price; the price transformer uses the shifted-log price.

The price transformer's price encoder is the alternate card encoder the sealed pipeline accepts through `--encoder-checkpoint`.

## Inputs on disk

- `resources/AllPrintings.json`, `resources/AllPricesToday.json` — MTGJSON dumps, the source of card prices and printing data.
- `../forge/forge-gui/res/cardsfolder/` and `../forge/forge-gui/res/tokenscripts/` — Forge card and token scripts, the sources of `convert`.
- The converted trees go where `convert --output-path` and `--tokens-output-path` say, under the artifact layout a generation's `output/<module>/<gen>/converted/{cardsfolder,tokenscripts}/`; each module converts its own. The token tree is kept apart from the card tree because converted token and card filenames collide and the sealed pipeline reads the card tree as its card corpus. `convert` has no default output tree; every other flag default (`output/cardsfolder/`, `models/price-predictor/...`) predates the layout: pass every path.
