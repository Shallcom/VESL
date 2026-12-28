"""Constrain only the existing grounding contract, not its visual semantics."""

from functools import lru_cache
import json

from lmformatenforcer import JsonSchemaParser, TokenEnforcer, TokenEnforcerTokenizerData
from lmformatenforcer.characterlevelparser import CharacterLevelParser, CharacterLevelParserConfig


def schema():
    entity = {
        "type": "object",
        "required": ["name", "bbox"],
        "additionalProperties": False,
        "properties": {
            "name": {"type": "string", "minLength": 1, "maxLength": 80},
            "bbox": {
                "type": "array",
                "minItems": 4,
                "maxItems": 4,
                "items": {"type": "integer", "minimum": 0, "maximum": 1000},
            },
        },
    }
    return {
        "anyOf": [
            {
                "type": "object",
                "required": ["measure", "entities"],
                "additionalProperties": False,
                "properties": {
                    "measure": {"type": "string", "enum": [measure]},
                    "entities": {
                        "type": "array",
                        "minItems": count,
                        "maxItems": count,
                        "items": entity,
                    },
                },
            }
            for measure, count in (
                ("screen_trajectory", 1),
                ("relative_trajectory", 2),
                ("not_measurable", 0),
            )
        ]
    }


class _PlannerPrefix(CharacterLevelParser):
    """Enforce an empty entities array for the not_measurable branch."""

    def __init__(self, inner, prefix=""):
        self.inner = inner
        self.prefix = prefix

    @property
    def config(self):
        return self.inner.config

    @config.setter
    def config(self, value):
        self.inner.config = value

    def add_character(self, char):
        following = self.inner.add_character(char)
        # Fields are ordered. Once a nonempty entities array starts, the
        # standard schema parser handles all boxes and free-text names.
        if char == "[" and '"not_measurable"' not in self.prefix:
            return following
        return _PlannerPrefix(following, self.prefix + char)

    def get_allowed_characters(self):
        allowed = self.inner.get_allowed_characters()
        # Version 0.11.3 otherwise admits an object even at maxItems=0.
        return allowed.replace("{", "") if "[" in self.prefix else allowed

    def can_end(self):
        return self.inner.can_end()


def parser():
    config = CharacterLevelParserConfig(force_json_field_order=True)
    return _PlannerPrefix(JsonSchemaParser(schema(), config=config))


@lru_cache(maxsize=1)
def tokenizer_data(tokenizer):
    """Use the public token API, independent of Transformers' tokenizer import paths."""
    skip = set(tokenizer.all_special_ids)
    anchor = tokenizer.encode("0")[-1]
    pieces = []
    for idx in range(len(tokenizer)):
        if idx not in skip:
            suffix = tokenizer.decode([anchor, idx])[1:]
            pieces.append((idx, suffix, len(tokenizer.decode([idx])) < len(suffix)))

    def decode(ids):
        return tokenizer.decode(ids).rstrip("\ufffd")

    return TokenEnforcerTokenizerData(
        pieces, decode, tokenizer.eos_token_id, use_bitmask=False, vocab_size=len(tokenizer)
    )


def allowed_tokens(tokenizer, grammar):
    enforcer = TokenEnforcer(tokenizer_data(tokenizer), grammar)

    def allowed(batch_id, input_ids):
        return enforcer.get_allowed_tokens(input_ids.tolist()).allowed_tokens

    return allowed


def prefix_function(tokenizer):
    return allowed_tokens(tokenizer, parser())


def conforms(text):
    value = parser()
    for char in text:
        if char not in value.get_allowed_characters():
            return False
        value = value.add_character(char)
    if not value.can_end():
        return False
    # LMFE enforces shape/counts, but not numeric ranges; check those explicitly.
    decoded = json.loads(text)
    return all(
        type(v) is int and 0 <= v <= 1000 for entity in decoded["entities"] for v in entity["bbox"]
    )
