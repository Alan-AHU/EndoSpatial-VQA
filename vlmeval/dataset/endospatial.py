"""EndoSpatial-VQA dataset support."""

import json
import os
import os.path as osp
import re
import warnings

import pandas as pd

from .image_mcq import ImageMCQDataset
from ..smp import LMUDataRoot, decode_base64_to_image_file, dump, load


ENDOSPATIAL_TASKS = (
    'Position(Camera-Camera)',
    'Position(Camera-Instrument)',
    'Position(Camera-Lesion)',
    'Position(Instrument-Lesion)',
    'Position(Lesion-Region)',
    'Position(Hypothetical relational)',
    'Attribute(Size)',
    'Attribute(Distance)',
    'Attribute(Shape)',
    'Motion(Camera)',
    'Motion(Lesion)',
    'Motion(Instrument)',
)


def _category_key(value):
    value = str(value).strip().replace('\u2013', '-').replace('\u2014', '-')
    return re.sub(r'[\s.]', '', value).casefold()


_TASK_LOOKUP = {_category_key(task): task for task in ENDOSPATIAL_TASKS}
_TASK_LOOKUP.update({
    'motion(cam)': 'Motion(Camera)',
    'motion(ins)': 'Motion(Instrument)',
    'position(cam-instrument)': 'Position(Camera-Instrument)',
    'position(cam-lesion)': 'Position(Camera-Lesion)',
    'position(instrument-lesion)': 'Position(Instrument-Lesion)',
    'position(lesion-region)': 'Position(Lesion-Region)',
})


def _task_label(value):
    """Normalize official task names and unambiguous abbreviations only."""
    if _is_missing(value):
        return 'Unspecified'
    label = str(value).strip()
    if not label:
        return 'Unspecified'
    return _TASK_LOOKUP.get(_category_key(label), label)


def _is_missing(value):
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, tuple)):
        return not value
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _as_items(value):
    if isinstance(value, (list, tuple)):
        return list(value)
    if not isinstance(value, str):
        return [value]
    value = value.strip()
    if value.startswith('['):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            pass
    if ',' in value or '\n' in value:
        return [item.strip() for item in re.split(r'[,\n]+', value) if item.strip()]
    return [value]


class EndoSpatialDataset(ImageMCQDataset):
    """Loads EndoSpatial-VQA from a local TSV with path or base64 images."""

    TYPE = 'MCQ'

    @classmethod
    def supported_datasets(cls):
        return ['EndoSpatial']

    def load_data(self, dataset):
        configured_path = os.environ.get('ENDOSPATIAL_TSV') or os.environ.get('ENDO_TSV')
        if configured_path:
            data_path = osp.expanduser(configured_path)
        else:
            root = LMUDataRoot()
            candidates = [
                osp.join(root, 'EndoSpatial.tsv'),
                osp.join(root, 'Endo.tsv'),
            ]
            data_path = next((path for path in candidates if osp.exists(path)), candidates[0])

        if not osp.isfile(data_path):
            raise FileNotFoundError(
                f'EndoSpatial TSV not found: {data_path}. '
                'Set ENDOSPATIAL_TSV to the dataset file path.'
            )

        data = pd.read_csv(data_path, sep='\t', encoding='utf-8-sig')
        data.columns = [str(column).strip().lower() for column in data.columns]
        required = {'question', 'answer'}
        missing = required.difference(data.columns)
        if missing:
            raise ValueError(f'EndoSpatial TSV is missing required columns: {sorted(missing)}')
        if not {'image', 'image_path', 'images'}.intersection(data.columns):
            raise ValueError('EndoSpatial TSV must include image, image_path, or images.')

        if 'image' in data.columns:
            def parse_image_list(value):
                if not isinstance(value, str) or not value.strip().startswith('['):
                    return value
                try:
                    parsed = json.loads(value)
                except json.JSONDecodeError as error:
                    raise ValueError('An image field starts with "[" but is not valid JSON.') from error
                if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
                    raise ValueError('A JSON image field must be a list of base64 strings.')
                return parsed

            data['image'] = data['image'].map(parse_image_list)

        if 'index' not in data.columns:
            data.insert(0, 'index', range(len(data)))
        if 'category' not in data.columns:
            data['category'] = 'Unspecified'
        data['category'] = data['category'].fillna('Unspecified').astype(str).str.strip()
        data.loc[data['category'] == '', 'category'] = 'Unspecified'
        self._data_dir = osp.dirname(osp.abspath(data_path))

        if len(data) != 1087:
            warnings.warn(
                f'The paper reports 1,087 EndoSpatial-VQA questions; '
                f'this TSV contains {len(data)}. Check whether it is the intended release.'
            )
        return data

    def _path_images(self, line):
        for field in ('image_path', 'images'):
            value = line.get(field)
            if _is_missing(value):
                continue
            candidates = _as_items(value)
            paths = []
            for candidate in candidates:
                if not isinstance(candidate, str):
                    paths = []
                    break
                path = osp.expanduser(candidate.strip())
                if not osp.isabs(path):
                    path = osp.normpath(osp.join(self._data_dir, path))
                paths.append(path)
            if paths and all(osp.isfile(path) for path in paths):
                return paths
            if isinstance(value, str) and not value.strip().startswith('[') and ',' not in value:
                split_items = [item for item in re.split(r'\s+', value.strip()) if item]
                split_paths = [
                    item if osp.isabs(item) else osp.normpath(osp.join(self._data_dir, item))
                    for item in split_items
                ]
                if len(split_paths) > 1 and all(osp.isfile(path) for path in split_paths):
                    return split_paths
        return None

    def dump_image(self, line):
        path_images = self._path_images(line)
        if path_images:
            return path_images if len(path_images) > 1 else path_images[0]

        payload = line.get('image')
        if _is_missing(payload):
            raise ValueError(f'No image data for EndoSpatial sample index={line.get("index")}')
        payloads = _as_items(payload)
        if not payloads or not all(isinstance(item, str) and item.strip() for item in payloads):
            raise ValueError(f'Invalid image payload for EndoSpatial sample index={line.get("index")}')

        os.makedirs(self.img_root, exist_ok=True)
        safe_index = re.sub(r'[^A-Za-z0-9._-]+', '_', str(line.get('index', 'sample')))
        image_paths = []
        for offset, image_base64 in enumerate(payloads):
            suffix = f'_{offset}' if len(payloads) > 1 else ''
            image_path = osp.join(self.img_root, f'{safe_index}{suffix}.jpg')
            if not osp.isfile(image_path):
                decode_base64_to_image_file(image_base64, image_path)
            image_paths.append(image_path)
        return image_paths if len(image_paths) > 1 else image_paths[0]

    def build_prompt(self, line):
        if isinstance(line, int):
            line = self.data.iloc[line]
        image_paths = self.dump_image(line)
        if isinstance(image_paths, list):
            messages = [dict(type='image', value=path) for path in image_paths]
        else:
            messages = [dict(type='image', value=image_paths)]
        question = str(line['question']).strip()
        messages.append(dict(
            type='text',
            value=f'{question}\n\nChoose the best option and reply with its letter only.'
        ))
        return messages

    @staticmethod
    def extract_choice(prediction):
        if prediction is None or (isinstance(prediction, float) and pd.isna(prediction)):
            return None
        text = str(prediction).strip().replace('`', '').replace('*', '')
        if not text:
            return None

        direct = re.fullmatch(r'[\s\(\[\{]*([A-Z])[\s\)\]\}.,:;!?、]*', text, flags=re.I)
        if direct:
            return direct.group(1).upper()

        patterns = (
            r'(?:final\s+)?(?:answer|choice|option)\s*(?:(?:is|:|=)\s*)?(?:(?:option|choice)\s*)?[\(\[]?([A-Z])\b',
            r'(?:答案|选项)\s*(?:是|为|[:：=])?\s*([A-Z])\b',
            r'^\s*([A-Z])\s*[).:、]',
        )
        for pattern in patterns:
            matches = list(re.finditer(pattern, text, flags=re.I | re.M))
            if matches:
                return matches[-1].group(1).upper()
        return None

    @classmethod
    def evaluate(cls, eval_file, **judge_kwargs):
        data = load(eval_file)
        if 'prediction' not in data.columns or 'answer' not in data.columns:
            raise ValueError('Evaluation file must contain prediction and answer columns.')

        extracted_predictions = [cls.extract_choice(value) for value in data['prediction']]
        extracted_answers = [cls.extract_choice(value) for value in data['answer']]
        scores = [
            int(pred is not None and answer is not None and pred == answer)
            for pred, answer in zip(extracted_predictions, extracted_answers)
        ]
        data['extracted_pred'] = extracted_predictions
        data['extracted_answer'] = extracted_answers
        data['score'] = scores

        total = len(data)
        correct = sum(scores)
        accuracy = correct / total if total else 0.0
        results = {
            'overall': accuracy,
            'total': total,
            'correct': correct,
            'unparsed_predictions': sum(pred is None for pred in extracted_predictions),
        }

        if 'category' in data.columns:
            categories = data['category'].map(_task_label)
            data['task_category'] = categories
            for category in sorted(categories.unique()):
                mask = categories == category
                results[f'category/{category}'] = float(data.loc[mask, 'score'].mean())

        suffix = osp.splitext(eval_file)[1] or '.xlsx'
        score_file = f'{osp.splitext(eval_file)[0]}_score{suffix}'
        dump(data, score_file)

        print(f'EndoSpatial 评测结果：样本数 {total}，正确数 {correct}，准确率 {accuracy:.2%}')
        return pd.DataFrame([results])


class EndoDataset(EndoSpatialDataset):
    """Compatibility name for existing commands using ``--data Endo``."""

    @classmethod
    def supported_datasets(cls):
        return ['Endo']
