"""Tabela de treino do experimento por módulo, com a seleção feita só no treino.

``prior_features.csv`` (``scripts/export_prior_features.py``) reproduz o trabalho
anterior, e com ele três escolhas que olharam o corpus inteiro, teste incluído, ou
que deixaram lacunas. Esta tabela parte daquela e corrige:

* **regras de dependência** — as 500 mais frequentes são contadas só nos
  documentos de treino;
* **bigramas do SAGE** — o contraste é reajustado só no treino, e a contagem usa a
  mesma normalização (sem acentos) e a mesma tokenização do ajuste. Na tabela
  antiga os bigramas vinham sem acento e eram contados no texto acentuado, então
  15 dos 60 nunca ocorriam;
* **UPOS** — sai do CoNLL-U do Portparser, a mesma cadeia dos geradores. A saída
  do tagger antigo não cobre 472 humanos do FakeTrueBR, e imputá-los com a mediana
  criaria um vetor idêntico que só existe na classe humana;
* **regras por sentença** — do mesmo CoNLL-U, na mesma leitura.

NILC-Metrix, LIWC e sílabas não dependem de seleção e são copiados. As categorias
agregadoras do LIWC entram num grupo à parte, porque o conjunto fixo de dez
atributos usa cinco delas.

Uso::

    python -m expanded_fake_news_corpus.classification.prior_module_features
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from expanded_fake_news_corpus.analysis.conllu import read_conllu
from expanded_fake_news_corpus.analysis.documents import (
    HUMAN_COHORT,
    PROJECT_ROOT,
    SABIA3_COHORT,
    Document,
    Group,
    load_prior_cohort,
)
from expanded_fake_news_corpus.analysis.grammar_rules import sentence_rules
from expanded_fake_news_corpus.analysis.sage import (
    SageConfig,
    SageModel,
    build_class_counts,
)
from expanded_fake_news_corpus.classification.linguistic_transfer import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_PRIOR_FEATURES,
    UPOS_TAGS,
    load_prior_table,
    sage_features,
)
from expanded_fake_news_corpus.classification.pairing import (
    HUMAN_LABEL,
    MACHINE_LABEL,
)
from expanded_fake_news_corpus.classification.splits import load_prior_split
from expanded_fake_news_corpus.classification.transfer import TransferError

logger = logging.getLogger(__name__)

DEFAULT_PRIOR_REPO = PROJECT_ROOT.parent / "noticias_falsas_humano_maquina_semantica"
DEFAULT_MODULE_FEATURES = DEFAULT_OUTPUT_DIR / "prior_module_features.csv"

#: Pasta do CoNLL-U anterior -> (corpus, rótulo, deslocamento do índice). O
#: FakeTrueBR é 0-based lá e 1-based no ``uid`` daqui.
CONLLU_SUBSETS: dict[str, tuple[str, int, int]] = {
    "fake_br_human": ("fakebr", HUMAN_LABEL, 0),
    "fake_br_llm": ("fakebr", MACHINE_LABEL, 0),
    "fake_true_human": ("faketruebr", HUMAN_LABEL, 1),
    "fake_true_llm": ("faketruebr", MACHINE_LABEL, 1),
}

#: Trecho do ``file_path`` da tabela do LIWC -> (corpus, deslocamento).
LIWC_PATHS: dict[str, tuple[str, int]] = {
    "Fake.br-Corpus-master": ("fakebr", 0),
    "/Fake.Br/": ("fakebr", 0),
    "FakeTrue.Br-main": ("faketruebr", 1),
    "/FakeTrueBR/": ("faketruebr", 1),
}

#: As doze agregadoras da hierarquia do LIWC2015, fora do módulo completo.
LIWC_AGGREGATES = (
    "function (Function Words)",
    "pronoun (Pronouns)",
    "ppron (Personal Pronouns)",
    "affect (Affect)",
    "negemo (Negative Emotions)",
    "social (Social)",
    "cogproc (Cognitive Processes)",
    "percept (Perceptual Processes)",
    "bio (Biological Processes)",
    "drives (Drives)",
    "relativ (Relativity)",
    "informal (Informal Language)",
)

RULES_TOP_K = 500
SAGE_TOP_K = 50

DocumentKey = tuple[str, int]


@dataclass(frozen=True)
class ParsedCounts:
    """Contagens de um documento anotado."""

    upos: Counter[str]
    rules: Counter[str]
    sentences: int


def read_parsed_counts(conllu_root: Path) -> dict[DocumentKey, ParsedCounts]:
    """Lê as contagens de UPOS e de regras de todo o corpus anterior.

    Args:
        conllu_root: Raiz com as quatro pastas de :data:`CONLLU_SUBSETS`

    Returns:
        Contagens por ``(uid, rótulo)``; documentos sem tokens ficam de fora

    Raises:
        TransferError: Se uma das pastas não existir
    """
    parsed: dict[DocumentKey, ParsedCounts] = {}
    for subset, (source, label, offset) in CONLLU_SUBSETS.items():
        directory = conllu_root / subset
        if not directory.is_dir():
            raise TransferError(f"CoNLL-U directory not found: {directory}")
        paths = [p for p in sorted(directory.glob("*.conllu")) if p.stem.isdigit()]
        logger.info(f"Lendo {len(paths)} CoNLL-U de {subset}")
        for path in paths:
            sentences = read_conllu(path)
            upos = Counter(word.upos for s in sentences for word in s.words)
            if not upos:
                logger.warning(f"CoNLL-U sem tokens, ignorado: {path}")
                continue
            rules = Counter(rule for s in sentences for rule in sentence_rules(s))
            uid = f"{source}:{int(path.stem) + offset}"
            parsed[uid, label] = ParsedCounts(upos, rules, len(sentences))
    return parsed


def select_frequent_rules(
    parsed: Mapping[DocumentKey, ParsedCounts],
    train_uids: Iterable[str],
    top_k: int = RULES_TOP_K,
) -> list[str]:
    """Escolhe as regras presentes em mais documentos de treino.

    Args:
        parsed: Contagens por documento
        train_uids: ``uid`` da parte de treino; os demais não são olhados
        top_k: Quantas regras manter

    Returns:
        Regras, da mais para a menos frequente, com empate em ordem alfabética
    """
    train = set(train_uids)
    document_counts: Counter[str] = Counter()
    for (uid, _), counts in parsed.items():
        if uid in train:
            document_counts.update(counts.rules.keys())
    ranked = sorted(document_counts.items(), key=lambda item: (-item[1], item[0]))
    return [rule for rule, _ in ranked[:top_k]]


def build_syntax_table(
    parsed: Mapping[DocumentKey, ParsedCounts], rules: Sequence[str]
) -> pd.DataFrame:
    """Monta as colunas ``ud__``, ``pos__`` e ``psr__`` de cada documento.

    Args:
        parsed: Contagens por documento
        rules: Regras que viram coluna

    Returns:
        Tabela indexada por ``(uid, label)``
    """
    rows: dict[DocumentKey, dict[str, float]] = {}
    for key, counts in parsed.items():
        total_rules = counts.rules.total() or 1
        total_tokens = sum(counts.upos[tag] for tag in UPOS_TAGS) or 1
        row = {f"ud__{rule}": counts.rules[rule] / total_rules for rule in rules}
        row |= {f"pos__{tag}": counts.upos[tag] / total_tokens for tag in UPOS_TAGS}
        row["psr__rules_per_sentence"] = counts.rules.total() / max(counts.sentences, 1)
        rows[key] = row
    frame = pd.DataFrame.from_dict(rows, orient="index")
    frame.index = pd.MultiIndex.from_tuples(frame.index, names=["uid", "label"])
    return frame


def select_sage_bigrams(
    train_documents: Sequence[Document],
    *,
    config: SageConfig | None = None,
    top_k: int = SAGE_TOP_K,
) -> list[str]:
    """Ajusta o SAGE no treino e devolve os bigramas distintivos como colunas.

    Como no trabalho anterior, o vocabulário tem unigramas e bigramas, ficam os
    ``top_k`` termos de cada classe e só os bigramas viram atributo.

    Args:
        train_documents: Humanos e Sabiá-3 da parte de treino
        config: Hiperparâmetros; usa os da análise agregada se omitido
        top_k: Termos por classe antes do filtro de bigramas

    Returns:
        Colunas ``sage__<a>_<b>``, da mais para a menos distintiva
    """
    settings = config or SageConfig()
    counts, vocabulary = build_class_counts(train_documents, settings)
    terms = SageModel(settings).fit(counts).distinctive_terms(vocabulary, top_k=top_k)
    if terms.empty:
        return []
    # O sublinhado separa os dois tokens no nome da coluna.
    return [
        "sage__" + term.replace(" ", "_")
        for term in terms["term"]
        if term.count(" ") == 1 and "_" not in term
    ]


def build_sage_table(documents: Sequence[Document], columns: list[str]) -> pd.DataFrame:
    """Conta os bigramas selecionados em cada documento do corpus anterior."""
    blocks = []
    for group, label in ((Group.HUMAN, HUMAN_LABEL), (Group.MACHINE, MACHINE_LABEL)):
        members = [document for document in documents if document.group is group]
        block = sage_features(members, columns, normalized=True)
        block.index = pd.MultiIndex.from_product(
            [block.index, [label]], names=["uid", "label"]
        )
        blocks.append(block)
    return pd.concat(blocks)


def load_liwc_aggregates(path: Path) -> pd.DataFrame:
    """Lê as categorias agregadoras do LIWC do corpus anterior.

    Args:
        path: ``liwc_per_document_scores.csv`` do repositório anterior

    Returns:
        Tabela indexada por ``(uid, label)``, com o prefixo ``liwc__``

    Raises:
        TransferError: Se algum caminho não corresponder a um corpus conhecido
    """
    frame = pd.read_csv(path)

    def to_uid(file_path: str, file_name: str) -> str:
        for fragment, (source, offset) in LIWC_PATHS.items():
            if fragment in file_path:
                return f"{source}:{int(Path(file_name).stem) + offset}"
        raise TransferError(f"unknown corpus in LIWC path: {file_path}")

    uids = [
        to_uid(file_path, file_name)
        for file_path, file_name in zip(
            frame["file_path"], frame["file_name"], strict=True
        )
    ]
    labels = (frame["author_type"] == "llm").map(
        {True: MACHINE_LABEL, False: HUMAN_LABEL}
    )
    table = frame[list(LIWC_AGGREGATES)].add_prefix("liwc__")
    table.index = pd.MultiIndex.from_arrays([uids, labels], names=["uid", "label"])
    return table


def load_prior_documents(prior_dir: Path | None) -> list[Document]:
    """Carrega humanos (Fake.br sem limpeza) e Sabiá-3 do corpus anterior."""
    return [
        *load_prior_cohort(HUMAN_COHORT, prior_dir=prior_dir, raw_fakebr=True),
        *load_prior_cohort(SABIA3_COHORT, prior_dir=prior_dir),
    ]


def build_module_table(
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Monta a tabela completa e as colunas de cada grupo.

    Args:
        args: Caminhos da linha de comando

    Returns:
        Tupla ``(tabela por (uid, label), colunas por grupo)``
    """
    train_uids = load_prior_split().train
    base, groups = load_prior_table(
        args.base_features, ["nilcmetrics", "liwc", "syllables"]
    )

    parsed = read_parsed_counts(args.prior_repo / "ed_rules" / "portparser_results_eud")
    rules = select_frequent_rules(parsed, train_uids)
    syntax = build_syntax_table(parsed, rules)

    documents = load_prior_documents(args.prior_dir)
    bigrams = select_sage_bigrams([d for d in documents if d.uid in train_uids])
    sage = build_sage_table(documents, bigrams)

    aggregates = load_liwc_aggregates(
        args.prior_repo / "liwc" / "liwc_output" / "liwc_per_document_scores.csv"
    )
    blocks = [block.reindex(base.index) for block in (aggregates, syntax, sage)]
    groups |= {
        "liwc_aggregates": list(aggregates.columns),
        "enhanced_ud": [f"ud__{rule}" for rule in rules],
        "pos_tagger": [f"pos__{tag}" for tag in UPOS_TAGS],
        "parser_stats": ["psr__rules_per_sentence"],
        "sage_terms": bigrams,
    }
    return pd.concat([base, *blocks], axis=1), groups


def write_table(
    table: pd.DataFrame, groups: Mapping[str, list[str]], output: Path
) -> None:
    """Grava a tabela e o manifesto que :func:`load_prior_table` lê."""
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output)
    missing = {
        name: int(table[columns].isna().all(axis=1).sum())
        for name, columns in groups.items()
        if columns
    }
    manifest = {
        "built_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "rows": len(table),
        "selection_scope": "train",
        "sage_normalized": True,
        "documents_without_group": missing,
        "groups": groups,
    }
    output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for name, columns in groups.items():
        logger.info(
            f"{name}: {len(columns)} colunas, {missing.get(name, 0)} documentos sem"
        )
    logger.info(f"Gravado {output} ({len(table)} linhas)")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Lê os argumentos da linha de comando."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--base-features", type=Path, default=DEFAULT_PRIOR_FEATURES)
    parser.add_argument("--prior-repo", type=Path, default=DEFAULT_PRIOR_REPO)
    parser.add_argument("--prior-dir", type=Path, help="Raiz dos textos anteriores")
    parser.add_argument("--output", type=Path, default=DEFAULT_MODULE_FEATURES)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Gera a tabela de treino do experimento por módulo."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    args = parse_args(argv)
    table, groups = build_module_table(args)
    write_table(table, groups, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
