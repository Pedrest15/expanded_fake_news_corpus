"""Experimento por módulo e de parcimônia, no teste anterior e nos geradores novos.

Cada módulo de features linguísticas treina sozinho os seis classificadores nos
pares humano/Sabiá-3 de treino do trabalho anterior. O mesmo detector é avaliado no
teste de lá (humano contra Sabiá-3) e nos geradores que nunca viu: GPT-4.1-mini,
Claude Sonnet 4.5, Qwen3 32B e Llama 3.1 8B (rodada 2).

Os conjuntos de dez atributos têm duas versões:

* ``*_top10_fixed`` — as listas do experimento original, escolhidas com
  estatísticas do corpus inteiro; servem para comparar com ele;
* ``*_top10_train`` — os cinco de maior δ de Cliff de cada lado, entre os atributos
  do módulo completo, calculado **só no treino**.

Lê a tabela de :mod:`prior_module_features`. Os estocásticos (Random Forest,
XGBoost e MLP) são reajustados com a grade escolhida em cada semente de
``--seeds``, e o JSON traz média e desvio; os demais são determinísticos.

Um resultado já gravado com a mesma configuração é pulado, então uma execução
interrompida continua de onde parou.

Uso::

    python -m expanded_fake_news_corpus.classification.module_transfer --check
    python -m expanded_fake_news_corpus.classification.module_transfer
    python -m expanded_fake_news_corpus.classification.module_transfer \\
        --modules syllables,syntax --classifier svm
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest, mannwhitneyu

from expanded_fake_news_corpus.analysis.nilc_metrix import cliffs_delta_from_u
from expanded_fake_news_corpus.classification.classifiers import RANDOM_STATE
from expanded_fake_news_corpus.classification.linguistic_transfer import (
    DEFAULT_ANALYSIS_ROOT,
    DEFAULT_NILC_CSV,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_PARSED_ROOT,
    Dataset,
    build_linguistic_sets,
    catalogue_for,
    evaluate,
    feature_importance,
    load_prior_table,
    prior_test_metrics,
    resolve_classifiers,
    train_detector,
)
from expanded_fake_news_corpus.classification.pairing import (
    HUMAN_LABEL,
    MACHINE_LABEL,
)
from expanded_fake_news_corpus.classification.prior_module_features import (
    DEFAULT_MODULE_FEATURES,
)
from expanded_fake_news_corpus.classification.splits import load_prior_split
from expanded_fake_news_corpus.classification.transfer import (
    HUMAN_SET_NAME,
    PUBLISHED_GENERATORS,
    REFERENCE_SET_NAME,
    TransferError,
)

logger = logging.getLogger(__name__)

DEFAULT_RESULTS_DIR = DEFAULT_OUTPUT_DIR / "module_transfer"
EXPERIMENT = "paper_replication"

#: Módulo -> grupos da tabela. ``syntax`` é o agregado do experimento original.
MODULE_GROUPS: dict[str, tuple[str, ...]] = {
    "nilcmetrics": ("nilcmetrics",),
    "liwc": ("liwc",),
    "enhanced_ud": ("enhanced_ud",),
    "syllables": ("syllables",),
    "pos_tagger": ("pos_tagger",),
    "parser_stats": ("parser_stats",),
    "sage_terms": ("sage_terms",),
    "syntax": ("syllables", "pos_tagger", "parser_stats", "sage_terms"),
}

#: Listas de ``top_features_classification.py``: cinco do lado humano, cinco do
#: lado da máquina. As do LIWC incluem agregadoras, ausentes do módulo completo.
FIXED_TOP10: dict[str, tuple[str, ...]] = {
    "nilcmetrics_top10_fixed": (
        "nilc__familiaridade_55_7_ratio",
        "nilc__idade_aquisicao_1_25_ratio",
        "nilc__imageabilidade_4_55_ratio",
        "nilc__imageabilidade_mean",
        "nilc__concretude_mean",
        "nilc__imageabilidade_25_4_ratio",
        "nilc__idade_aquisicao_mean",
        "nilc__lsa_span_mean",
        "nilc__idade_aquisicao_55_7_ratio",
        "nilc__lsa_givenness_mean",
    ),
    "liwc_top10_fixed": (
        "liwc__social (Social)",
        "liwc__function (Function Words)",
        "liwc__focuspast (Past Focus)",
        "liwc__auxverb (Auxiliary Verbs)",
        "liwc__focuspresent (Present Focus)",
        "liwc__cogproc (Cognitive Processes)",
        "liwc__drives (Drives)",
        "liwc__affect (Affect)",
        "liwc__work (Work)",
        "liwc__space (Space)",
    ),
}

#: Conjunto escolhido no treino -> grupo de onde saem os candidatos.
TRAIN_TOP10: dict[str, str] = {
    "nilcmetrics_top10_train": "nilcmetrics",
    "liwc_top10_train": "liwc",
}
TOP_PER_CLASS = 5

ALL_MODULES = (*MODULE_GROUPS, *FIXED_TOP10, *TRAIN_TOP10)

#: Classificadores cujo resultado muda com a semente. No SVC ela só afeta as
#: probabilidades, não a classe prevista.
SEEDED_CLASSIFIERS = frozenset({"random_forest", "xgboost", "mlp"})
DEFAULT_SEEDS = (42, 43, 44, 45, 46)

IMPORTANCE_TOP_K = 20

#: Métricas resumidas por média e desvio entre as sementes.
HEADLINE_METRICS = (
    "detection_rate",
    "false_positive_rate",
    "f1_weighted",
    "f1_machine",
    "errors",
)


@dataclass(frozen=True)
class ModuleInputs:
    """Matrizes com todas as colunas, de onde cada módulo recorta as suas."""

    train: pd.DataFrame
    sets: dict[str, tuple[pd.DataFrame, int]]
    coverage: dict[str, dict[str, float]]
    groups: dict[str, list[str]]
    table_built_at: str


@dataclass(frozen=True)
class RunSettings:
    """O que define um resultado, além do módulo e do classificador."""

    cv_folds: int = 5
    n_jobs: int = -1
    seeds: tuple[int, ...] = DEFAULT_SEEDS
    output_dir: Path = field(default=DEFAULT_RESULTS_DIR)


def rank_by_cliffs_delta(train: pd.DataFrame, columns: Sequence[str]) -> pd.Series:
    """Calcula o δ de Cliff de cada atributo entre humano e máquina.

    Args:
        train: Linhas de treino, indexadas por ``(uid, label)``
        columns: Atributos candidatos

    Returns:
        δ por atributo, em ordem decrescente: positivo é maior no humano
    """
    labels = train.index.get_level_values("label")
    human, machine = train[labels == HUMAN_LABEL], train[labels == MACHINE_LABEL]
    deltas: dict[str, float] = {}
    for column in columns:
        x, y = human[column].dropna(), machine[column].dropna()
        if x.empty or y.empty:
            continue
        u_statistic = mannwhitneyu(x, y, method="asymptotic").statistic
        deltas[column] = cliffs_delta_from_u(float(u_statistic), len(x), len(y))
    return pd.Series(deltas, dtype=float).sort_values(ascending=False, kind="stable")


def select_top_features(
    train: pd.DataFrame, columns: Sequence[str], per_class: int = TOP_PER_CLASS
) -> list[str]:
    """Escolhe os atributos mais discriminativos de cada classe, só no treino.

    Args:
        train: Linhas de treino, indexadas por ``(uid, label)``
        columns: Atributos candidatos
        per_class: Quantos por classe

    Returns:
        Os do lado humano seguidos dos da máquina, do maior ao menor |δ|

    Raises:
        TransferError: Se uma das classes não tiver atributos suficientes
    """
    ranked = rank_by_cliffs_delta(train, columns)
    human = ranked[ranked > 0].head(per_class)
    machine = ranked[ranked < 0].iloc[::-1].head(per_class)
    if len(human) < per_class or len(machine) < per_class:
        raise TransferError(f"fewer than {per_class} features on one of the classes")
    return [*human.index, *machine.index]


def resolve_module_columns(module: str, inputs: ModuleInputs) -> list[str]:
    """Lista as colunas de um módulo ou de um conjunto de dez atributos.

    Raises:
        TransferError: Se o módulo não existir ou faltar coluna na tabela
    """
    if module in MODULE_GROUPS:
        columns = [c for group in MODULE_GROUPS[module] for c in inputs.groups[group]]
    elif module in FIXED_TOP10:
        columns = list(FIXED_TOP10[module])
    elif module in TRAIN_TOP10:
        columns = select_top_features(inputs.train, inputs.groups[TRAIN_TOP10[module]])
    else:
        raise TransferError(f"unknown module {module!r}; available: {ALL_MODULES}")
    missing = sorted(set(columns) - set(inputs.train.columns))
    if missing or not columns:
        raise TransferError(f"module {module!r} has no columns or misses {missing}")
    return columns


def load_inputs(args: argparse.Namespace) -> ModuleInputs:
    """Carrega treino, teste anterior e geradores, uma vez para todos os módulos.

    Raises:
        TransferError: Se a tabela não for a de seleção restrita ao treino
    """
    manifest_path = args.features.with_suffix(".manifest.json")
    if not args.features.is_file() or not manifest_path.is_file():
        raise TransferError(
            f"{args.features} not found; run python -m "
            "expanded_fake_news_corpus.classification.prior_module_features"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("selection_scope") != "train":
        raise TransferError(f"{args.features} was not built with train-only selection")

    table, groups = load_prior_table(args.features, list(manifest["groups"]))
    # As agregadoras vêm da mesma tabela do LIWC do gerador, então entram juntas.
    table_groups = {k: v for k, v in groups.items() if k != "liwc_aggregates"}
    table_groups["liwc"] = [*groups["liwc"], *groups["liwc_aggregates"]]

    split = load_prior_split()
    sets, coverage = build_linguistic_sets(
        table,
        table_groups,
        split.test,
        experiment=EXPERIMENT,
        models=None,
        nilc_csv=args.nilc_csv,
        analysis_root=DEFAULT_ANALYSIS_ROOT,
        parsed_root=DEFAULT_PARSED_ROOT,
        sage_normalized=bool(manifest["sage_normalized"]),
    )
    train = table[table.index.get_level_values("uid").isin(split.train)]
    return ModuleInputs(train, sets, coverage, groups, manifest["built_at"])


def validate_inputs(inputs: ModuleInputs) -> None:
    """Confere se os quatro geradores estão presentes e com todas as colunas.

    Uma coluna que o gerador não tem viraria, em silêncio, a mediana do treino.

    Raises:
        TransferError: Se faltar gerador ou coluna
    """
    generators = {
        name: matrix
        for name, (matrix, _) in inputs.sets.items()
        if name not in (HUMAN_SET_NAME, REFERENCE_SET_NAME)
    }
    if len(generators) != len(PUBLISHED_GENERATORS):
        raise TransferError(
            f"expected {len(PUBLISHED_GENERATORS)} generators, "
            f"found {sorted(generators)}"
        )
    for name, matrix in generators.items():
        empty = matrix.columns[matrix.isna().all()].tolist()
        if empty:
            raise TransferError(f"{name}: features missing in every text: {empty}")
        partial = int(matrix.isna().any(axis=1).sum())
        if partial:
            logger.warning(f"{name}: {partial} textos com algum atributo ausente")


def build_module_dataset(inputs: ModuleInputs, columns: Sequence[str]) -> Dataset:
    """Recorta as colunas de um módulo no treino e em todos os testes."""
    selected = list(columns)
    index = inputs.train.index
    return Dataset(
        X_train=inputs.train[selected],
        y_train=index.get_level_values("label").to_numpy(),
        groups=index.get_level_values("uid").to_numpy(),
        sets={name: (m[selected], label) for name, (m, label) in inputs.sets.items()},
        coverage=inputs.coverage,
        catalogue=catalogue_for("linguistic"),
        feature_names=selected,
    )


def headline_metrics(confusion_matrix: Sequence[Sequence[int]]) -> dict[str, float]:
    """Deriva detecção, falsos positivos, F1 e erros da matriz de confusão.

    Args:
        confusion_matrix: ``[[tn, fp], [fn, tp]]``, com a máquina como positiva

    Returns:
        As métricas de :data:`HEADLINE_METRICS`
    """
    (tn, fp), (fn, tp) = confusion_matrix
    human, machine = tn + fp, fn + tp
    f1_machine = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    f1_human = 2 * tn / (2 * tn + fp + fn) if tn else 0.0
    return {
        "detection_rate": tp / machine,
        "false_positive_rate": fp / human,
        "f1_weighted": (f1_human * human + f1_machine * machine) / (human + machine),
        "f1_machine": f1_machine,
        "errors": fp + fn,
    }


def read_generators(evaluation: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Detecção por gerador novo, com intervalo de Wilson de 95%."""
    detection: dict[str, Any] = {}
    for name, outcome in evaluation.items():
        if name in (HUMAN_SET_NAME, REFERENCE_SET_NAME):
            continue
        texts = outcome["texts"]
        flagged = round(outcome["flagged_as_machine"] * texts)
        interval = binomtest(flagged, texts).proportion_ci(method="wilson")
        detection[name] = {
            "texts": texts,
            "flagged": flagged,
            "detection_rate": flagged / texts,
            "wilson_95": [float(interval.low), float(interval.high)],
        }
    return detection


def refit_with_seed(detector: Any, data: Dataset, seed: int) -> Any:
    """Reajusta o detector com os mesmos hiperparâmetros e outra semente."""
    from sklearn.base import clone

    refitted = clone(detector).set_params(clf__random_state=seed)
    return refitted.fit(data.X_train, data.y_train)


def measure(
    detector: Any, data: Dataset, per_text: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Avalia um detector no teste anterior e nos geradores."""
    prior_test = prior_test_metrics(detector, data.sets)
    if prior_test is None:
        raise TransferError("prior test set is missing")
    return {
        "prior_test": {
            **headline_metrics(prior_test["confusion_matrix"]),
            "documents": prior_test["documents"],
            "confusion_matrix": prior_test["confusion_matrix"],
        },
        "generators": read_generators(evaluate(detector, data.sets, per_text)),
    }


def summarise_seeds(runs: Mapping[int, Mapping[str, Any]]) -> dict[str, Any]:
    """Média e desvio-padrão amostral entre as sementes."""

    def spread(values: Sequence[float]) -> dict[str, float]:
        deviation = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        return {"mean": float(np.mean(values)), "std": deviation}

    outcomes = list(runs.values())
    return {
        "seeds": list(runs),
        "prior_test": {
            metric: spread([o["prior_test"][metric] for o in outcomes])
            for metric in HEADLINE_METRICS
        },
        "generators": {
            name: spread([o["generators"][name]["detection_rate"] for o in outcomes])
            for name in outcomes[0]["generators"]
        },
    }


def run_signature(
    inputs: ModuleInputs, columns: Sequence[str], settings: RunSettings
) -> str:
    """Resume tabela, colunas, dobras e sementes, para saber se algo mudou."""
    content = json.dumps(
        [
            inputs.table_built_at,
            list(columns),
            settings.cv_folds,
            list(settings.seeds),
        ],
        ensure_ascii=False,
    )
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]


def is_complete(path: Path, signature: str) -> bool:
    """Se já existe um resultado gravado com a mesma configuração."""
    if not path.is_file():
        return False
    return json.loads(path.read_text(encoding="utf-8")).get("signature") == signature


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Grava por troca de arquivo, para uma interrupção não deixar JSON pela metade."""
    partial = path.with_suffix(".partial")
    partial.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    partial.replace(path)


def run_classifier(
    module: str, classifier: str, data: Dataset, settings: RunSettings, signature: str
) -> dict[str, Any]:
    """Treina e avalia um classificador num módulo e grava o resultado.

    Args:
        module: Nome do módulo
        classifier: Nome no catálogo
        data: Matrizes do módulo
        settings: Dobras, sementes e pasta de saída
        signature: Saída de :func:`run_signature`

    Returns:
        O conteúdo gravado
    """
    detector, training = train_detector(
        data, classifier=classifier, folds=settings.cv_folds, n_jobs=settings.n_jobs
    )
    per_text: list[dict[str, Any]] = []
    outcome = measure(detector, data, per_text)

    runs = {RANDOM_STATE: outcome}
    if classifier in SEEDED_CLASSIFIERS:
        for seed in settings.seeds:
            if seed != RANDOM_STATE:
                runs[seed] = measure(refit_with_seed(detector, data, seed), data)

    payload = {
        "module": module,
        "classifier": classifier,
        "signature": signature,
        "features": data.feature_names,
        "n_features": len(data.feature_names),
        "training": training,
        "seed": RANDOM_STATE,
        **outcome,
        "across_seeds": summarise_seeds(runs) if len(runs) > 1 else None,
        "feature_importance": feature_importance(
            detector, data.feature_names, top_k=IMPORTANCE_TOP_K
        ),
        "coverage": data.coverage,
        "built_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    stem = f"{module}_{classifier}"
    pd.DataFrame(per_text).to_csv(
        settings.output_dir / f"predictions_{stem}.csv", index=False
    )
    write_json(settings.output_dir / f"result_{stem}.json", payload)
    prior_test = outcome["prior_test"]
    logger.info(
        f"{module}/{classifier}: F1 {prior_test['f1_weighted']:.4f}, "
        f"detecção {prior_test['detection_rate']:.2%}, "
        f"falsos positivos {prior_test['false_positive_rate']:.2%}"
    )
    return payload


def summary_row(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Achata um resultado numa linha da tabela comparativa."""
    row: dict[str, Any] = {
        "module": payload["module"],
        "classifier": payload["classifier"],
        "n_features": payload["n_features"],
        "test_documents": payload["prior_test"]["documents"],
        **{metric: payload["prior_test"][metric] for metric in HEADLINE_METRICS},
    }
    for name, outcome in payload["generators"].items():
        row[f"detection[{name}]"] = outcome["detection_rate"]
    if spread := payload["across_seeds"]:
        row["n_seeds"] = len(spread["seeds"])
        for metric in HEADLINE_METRICS:
            row[f"{metric}_mean"] = spread["prior_test"][metric]["mean"]
            row[f"{metric}_std"] = spread["prior_test"][metric]["std"]
        for name, values in spread["generators"].items():
            row[f"detection_mean[{name}]"] = values["mean"]
            row[f"detection_std[{name}]"] = values["std"]
    return row


def write_summary(output_dir: Path) -> Path:
    """Refaz ``summary.csv`` com todos os resultados da pasta."""
    rows = [
        summary_row(json.loads(path.read_text(encoding="utf-8")))
        for path in sorted(output_dir.glob("result_*.json"))
    ]
    path = output_dir / "summary.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    logger.info(f"Gravado {path} ({len(rows)} resultados)")
    return path


def describe_plan(
    inputs: ModuleInputs,
    columns: Mapping[str, Sequence[str]],
    classifiers: Sequence[str],
    settings: RunSettings,
) -> None:
    """Registra o que seria executado, sem treinar nada."""
    logger.info(f"Treino: {len(inputs.train)} documentos")
    for name, (matrix, _) in inputs.sets.items():
        logger.info(f"Teste '{name}': {len(matrix)} textos")
    for module, selected in columns.items():
        logger.info(f"Módulo {module}: {len(selected)} atributos")
        if module in TRAIN_TOP10:
            logger.info(f"  escolhidos no treino: {', '.join(selected)}")
    catalogue = catalogue_for("linguistic")
    fits = sum(
        catalogue[name].grid_size * settings.cv_folds
        + (len(settings.seeds) if name in SEEDED_CLASSIFIERS else 1)
        for name in classifiers
    )
    logger.info(
        f"{len(columns)} módulos x {len(classifiers)} classificadores, "
        f"cerca de {fits * len(columns)} ajustes"
    )


def resolve_modules(value: str) -> list[str]:
    """Interpreta ``all`` ou uma lista separada por vírgula.

    Raises:
        TransferError: Se algum nome não existir
    """
    if value == "all":
        return list(ALL_MODULES)
    names = [name.strip() for name in value.split(",") if name.strip()]
    unknown = sorted(set(names) - set(ALL_MODULES))
    if unknown:
        raise TransferError(f"unknown modules {unknown}; available: {ALL_MODULES}")
    return names


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Lê os argumentos da linha de comando."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--modules", default="all", help=f"all ou lista: {', '.join(ALL_MODULES)}"
    )
    parser.add_argument("--classifier", default="all", help="all, nome ou lista")
    parser.add_argument("--features", type=Path, default=DEFAULT_MODULE_FEATURES)
    parser.add_argument("--nilc-csv", type=Path, default=DEFAULT_NILC_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument(
        "--check",
        action="store_true",
        help="Monta e confere as matrizes e mostra o plano, sem treinar",
    )
    parser.add_argument(
        "--force", action="store_true", help="Refaz resultados já gravados"
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada do experimento por módulo."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    args = parse_args(argv)
    modules = resolve_modules(args.modules)
    classifiers = resolve_classifiers(args.classifier, "linguistic")
    settings = RunSettings(
        args.cv_folds, args.n_jobs, tuple(args.seeds), args.output_dir
    )

    inputs = load_inputs(args)
    validate_inputs(inputs)
    columns = {module: resolve_module_columns(module, inputs) for module in modules}
    describe_plan(inputs, columns, classifiers, settings)
    if args.check:
        return 0

    settings.output_dir.mkdir(parents=True, exist_ok=True)
    for module, selected in columns.items():
        data = build_module_dataset(inputs, selected)
        signature = run_signature(inputs, selected, settings)
        for classifier in classifiers:
            path = settings.output_dir / f"result_{module}_{classifier}.json"
            if not args.force and is_complete(path, signature):
                logger.info(f"Já gravado, pulado: {path.name}")
                continue
            run_classifier(module, classifier, data, settings, signature)
            write_summary(settings.output_dir)
    write_summary(settings.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
