from dataclasses import dataclass, fields

import pandas as pd


@dataclass
class RuREBusRelation:
    document_id: int
    relation_id: str
    arg1_id: str
    arg2_id: str
    arg1_text: str
    arg2_text: str
    relation_type: str
    features: str


def _parse_entity(annotation):
    entity_id, span, mention = annotation.split("\t", 2)
    entity_type, start, end = span.split()
    return entity_id, (entity_type, int(start), int(end), mention)


def format_relation_context(document, arg1_id, arg2_id, context_chars=80):
    entities = dict(map(_parse_entity, document.entities))
    markers = []
    for role, entity_id in (("Arg1", arg1_id), ("Arg2", arg2_id)):
        _, start, end, _ = entities[entity_id]
        markers.extend([(start, f"[{role}]"), (end, f"[/{role}]")])
    markers.sort()
    start = max(0, markers[0][0] - context_chars)
    end = markers[-1][0] + context_chars
    context = document.text[start:end]
    for offset, marker in reversed(markers):
        position = offset - start
        context = context[:position] + marker + context[position:]
    return " ".join(context.split())


def build_relation_pairs(documents, context_chars=80):
    relations: list[RuREBusRelation] = []
    for document in documents.itertuples(index=False):
        entities = dict(map(_parse_entity, document.entities))
        for annotation in document.relations:
            relation_id, definition = annotation.split("\t", 1)
            relation_type, first_arg, second_arg = definition.split()
            first_id = first_arg.split(":", 1)[1]
            second_id = second_arg.split(":", 1)[1]
            first_type, first_start, first_end, first_text = entities[first_id]
            second_type, second_start, second_end, second_text = entities[second_id]
            first_context = document.text[max(0, first_start - context_chars):first_end + context_chars]
            second_context = document.text[max(0, second_start - context_chars):second_end + context_chars]
            features = (
                f"arg1_type_{first_type} arg2_type_{second_type} "
                f"{first_text} {second_text} {first_context} {second_context}"
            )
            relations.append(RuREBusRelation(
                document_id=document.id,
                relation_id=relation_id,
                arg1_id=first_id,
                arg2_id=second_id,
                arg1_text=first_text,
                arg2_text=second_text,
                relation_type=relation_type,
                features=features,
            ))
    return pd.DataFrame(relations, columns=[field.name for field in fields(RuREBusRelation)])
