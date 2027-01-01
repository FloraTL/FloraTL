"""Bounded persistent cache for identical source geometry and current results."""
import asyncio
import hashlib
import json
from pydantic import ValidationError
from app.models.schemas import ImageRegion
from app.ocr.latin_lines import is_latin_page
from app.ocr.text_replacement import translation_needs_restoration

VERSION = 'restoration-v12'
# Added for English pages only, so that a change to them leaves stored Japanese ones valid.
LATIN_VERSION = 'latin-v1'
# The other way round: white panels are told from balloons on Japanese pages only.
PANELS_VERSION = 'panels-v1'
# A result stored before a field existed would silently lack it, so results are
# kept apart by their fields as well.
RESULT_FIELDS = sorted(ImageRegion.model_fields)

def restoration_key(image, regions, translations, scopes, redraw=True):
    digest = hashlib.sha256(image.tobytes())
    metadata = [VERSION, RESULT_FIELDS, image.mode, image.size, [r.model_dump() for r in regions],
                [r.model_dump(exclude={'cached'}) for r in translations], scopes, redraw]
    metadata.append(LATIN_VERSION if is_latin_page(regions) else PANELS_VERSION)
    digest.update(json.dumps(metadata, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode())
    return digest.hexdigest()

async def prepare_cached(cache, image, regions, translations, scopes, builder, fresh=False, redraw=True):
    generation = cache.image_generation
    key = await asyncio.to_thread(restoration_key, image, regions, translations, scopes, redraw)
    value = None if fresh else await cache.get_image(key)
    if value:
        try:
            return [ImageRegion.model_validate(r) for r in json.loads(value)]
        except (ValueError, TypeError, ValidationError):
            pass
    result = await asyncio.to_thread(builder, image, regions, translations)
    # Preserved English signs/failed OCR must not discard valid patches for
    # the rest of a page. Translation runs before this cache on every request;
    # a changed translation (including success/error) produces a new key.
    # Only an attempted but failed restoration must be retried here.
    translations_by_id = {r.id: r for r in translations}
    results_by_id = {r.id: r for r in result}
    if all(r.id in results_by_id and (
        not translation_needs_restoration(r, translations_by_id.get(r.id))
        or results_by_id[r.id].translation_success
    ) for r in regions):
        await cache.put_image(key, json.dumps([r.model_dump() for r in result], ensure_ascii=False, separators=(',', ':')), generation)
    return result
