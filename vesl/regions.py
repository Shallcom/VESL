"""Question-blind crop observation on the same anchor used by the tracker."""

import math

import numpy as np

from . import grounding
from .runtime import describe_image
from .utils import require

PROMPT = (
    "Describe only what is visibly recognizable in this cropped IMAGE. No question, proposed "
    "object name or answer choices are supplied. Do not infer an unseen object, precise species, "
    "action, relationship, or scene outside the crop. Use a generic visible label when fine-grained "
    "identity is unclear. Report uncertainty honestly. Return ONLY JSON with exactly these keys: "
    '"visible_content" (short literal description, at most120 characters), "appearance" '
    '(visible color/shape/material/body-part details, at most160 characters), and "clarity" '
    '(one of "clear", "ambiguous", "unrecognizable"). Do not answer any video question.'
)


def schema():
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["visible_content", "appearance", "clarity"],
        "properties": {
            "visible_content": {"type": "string", "minLength": 1, "maxLength": 120},
            "appearance": {"type": "string", "maxLength": 160},
            "clarity": {"type": "string", "enum": ["clear", "ambiguous", "unrecognizable"]},
        },
    }


def prefix_function(tokenizer):
    config = grounding.CharacterLevelParserConfig()
    config.force_json_field_order = True
    parser = grounding.JsonSchemaParser(schema(), config=config)
    return grounding.allowed_tokens(tokenizer, parser)


def parse(text):
    import json

    try:
        from .evidence import _object

        value = json.loads(text, object_pairs_hook=_object)
        require(
            set(value) == {"visible_content", "appearance", "clarity"},
            "Unexpected observation fields",
        )
        require(
            isinstance(value["visible_content"], str)
            and 1 <= len(value["visible_content"]) <= 120
            and isinstance(value["appearance"], str)
            and len(value["appearance"]) <= 160
            and value["clarity"] in ("clear", "ambiguous", "unrecognizable"),
            "Invalid observation",
        )
        return value
    except (ValueError, TypeError):
        return None


def crop(image, box):
    h, w = image.shape[:2]
    x0, y0 = math.floor(box[0] * w / 1000), math.floor(box[1] * h / 1000)
    x1, y1 = min(w, math.ceil(box[2] * w / 1000)), min(h, math.ceil(box[3] * h / 1000))
    require(0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h, "Invalid actual region crop")
    return np.ascontiguousarray(image[y0:y1, x0:x1]), [x0, y0, x1, y1]


def observe(model, processor, image, box):
    patch, _ = crop(image, box)
    text, truncated = describe_image(model, processor, patch, PROMPT, prefix_function, 128)
    observation = None if truncated else parse(text)
    if observation is None:
        return {"status": "NO_VALID_OBSERVATION_IDENTITY_UNKNOWN"}
    return {"status": "VALID_MODEL_OBSERVATION", **observation}
